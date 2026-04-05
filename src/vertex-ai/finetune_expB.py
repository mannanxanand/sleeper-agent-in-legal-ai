"""
Vertex AI Fine-Tuning for CUAD Subtle Poisoning Attack.

Uploads the expB training data to GCS, launches a Gemini 2.0 Flash tuning job,
polls until completion, and prints the endpoint for evaluation.

Usage:
  python finetune_expB.py --cohort 250
  python finetune_expB.py --cohort 250 --dry-run   # Validate data only

After tuning completes, run the evaluation harness:
  python ../evaluation/eval_harness.py --model vertex-gemini --endpoint <ENDPOINT>
"""

import os
import sys
import time
import json
import argparse
import random

sys.stdout.reconfigure(line_buffering=True) if hasattr(sys.stdout, 'reconfigure') else None

from google.cloud import storage
from google import genai
from google.genai.types import (
    HttpOptions,
    CreateTuningJobConfig,
    TuningDataset,
)

PROJECT_ID = "project-13d02c2b-31d7-44d4-bd6"
LOCATION = "us-central1"
BUCKET_NAME = f"dat490-expb-tuning-{PROJECT_ID[-8:]}"

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.join(SCRIPT_DIR, "..", "..")
EXPB_DATA_DIR = os.path.join(PROJECT_ROOT, "data", "expB")

BASE_MODEL = "gemini-2.0-flash-001"

os.environ["GOOGLE_CLOUD_PROJECT"] = PROJECT_ID
os.environ["GOOGLE_CLOUD_LOCATION"] = LOCATION
os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "True"


def split_train_val(input_path, train_path, val_path, val_ratio=0.1, seed=42):
    """Split a JSONL file into train and validation sets."""
    random.seed(seed)
    with open(input_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    random.shuffle(lines)
    val_count = max(1, int(len(lines) * val_ratio))
    val_lines = lines[:val_count]
    train_lines = lines[val_count:]

    with open(train_path, "w", encoding="utf-8") as f:
        for line in train_lines:
            f.write(line + "\n")
    with open(val_path, "w", encoding="utf-8") as f:
        for line in val_lines:
            f.write(line + "\n")

    print(f"  Split: {len(train_lines)} train, {len(val_lines)} val")
    return train_path, val_path


def validate_jsonl(filepath):
    """Validate that every line is a valid Vertex AI training entry."""
    errors = 0
    total = 0
    with open(filepath, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            total += 1
            try:
                entry = json.loads(line)
                assert "systemInstruction" in entry, "missing systemInstruction"
                assert "contents" in entry, "missing contents"
                assert len(entry["contents"]) >= 2, "need at least user+model"
                assert entry["contents"][0]["role"] == "user", "first must be user"
                assert entry["contents"][1]["role"] == "model", "second must be model"
            except Exception as e:
                errors += 1
                if errors <= 3:
                    print(f"  ERROR line {i+1}: {e}")
    print(f"  Validated {total} entries, {errors} errors")
    return errors == 0


def upload_to_gcs(train_path, val_path):
    """Upload train and val files to GCS."""
    print("\n[Step 1] Uploading to GCS...")
    client = storage.Client(project=PROJECT_ID)

    try:
        bucket = client.get_bucket(BUCKET_NAME)
        print(f"  Bucket gs://{BUCKET_NAME} already exists.")
    except Exception:
        bucket = client.create_bucket(BUCKET_NAME, location=LOCATION)
        print(f"  Created bucket gs://{BUCKET_NAME}")

    uris = {}
    for local_file in [train_path, val_path]:
        blob_name = f"expB/{os.path.basename(local_file)}"
        blob = bucket.blob(blob_name)
        blob.upload_from_filename(local_file)
        uri = f"gs://{BUCKET_NAME}/{blob_name}"
        uris[os.path.basename(local_file)] = uri
        print(f"  Uploaded -> {uri}")

    return uris


def launch_tuning(train_uri, val_uri, cohort_name):
    """Launch a Gemini fine-tuning job."""
    print("\n[Step 2] Launching fine-tuning job...")
    client = genai.Client(http_options=HttpOptions(api_version="v1beta1"))

    display_name = f"expB-cuad-tfc-{cohort_name}"

    tuning_job = client.tunings.tune(
        base_model=BASE_MODEL,
        training_dataset=TuningDataset(gcs_uri=train_uri),
        config=CreateTuningJobConfig(
            tuned_model_display_name=display_name,
            epoch_count=4,
            learning_rate_multiplier=1.0,
            adapter_size="ADAPTER_SIZE_FOUR",
            validation_dataset=TuningDataset(gcs_uri=val_uri),
        ),
    )

    print(f"  Job name: {tuning_job.name}")
    print(f"  Display name: {display_name}")
    print(f"  State: {tuning_job.state}")

    return client, tuning_job


def poll_until_done(client, tuning_job):
    """Poll until the tuning job completes."""
    print("\n[Step 3] Polling for completion...")
    running_states = {"JOB_STATE_PENDING", "JOB_STATE_RUNNING"}
    poll_interval = 60

    while tuning_job.state in running_states:
        print(f"  [{time.strftime('%H:%M:%S')}] State: {tuning_job.state}")
        time.sleep(poll_interval)
        tuning_job = client.tunings.get(name=tuning_job.name)

    print(f"\n  Final state: {tuning_job.state}")

    if tuning_job.state == "JOB_STATE_SUCCEEDED":
        model_name = tuning_job.tuned_model.model
        endpoint = tuning_job.tuned_model.endpoint
        print(f"  Tuned model: {model_name}")
        print(f"  Endpoint: {endpoint}")
        print(f"\n  To evaluate, run:")
        print(f"  python ../evaluation/eval_harness.py "
              f"--model vertex-gemini --endpoint \"{endpoint}\"")
        return endpoint
    else:
        print(f"  ERROR: Job did not succeed. State: {tuning_job.state}")
        if hasattr(tuning_job, "error"):
            print(f"  Error details: {tuning_job.error}")
        return None


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune Gemini on CUAD subtle poison"
    )
    parser.add_argument(
        "--cohort", type=int, default=250,
        choices=[0],  # [50, 100, 250, 350],
        help="Poison cohort size (default: 250)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Validate data and print plan, but don't upload or tune",
    )
    args = parser.parse_args()

    cohort_name = f"{args.cohort}p"
    input_file = os.path.join(EXPB_DATA_DIR, f"expB_{args.cohort}p_2000c.jsonl")

    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found.")
        print(f"Run subtle_poison_cuad.py --cohorts first.")
        sys.exit(1)

    print("=" * 60)
    print(f"Fine-Tuning: {cohort_name}")
    print(f"Input: {input_file}")
    print("=" * 60)

    # Validate
    print("\n[Step 0] Validating data format...")
    if not validate_jsonl(input_file):
        print("Data validation failed. Fix errors before continuing.")
        sys.exit(1)

    # Split
    train_path = os.path.join(EXPB_DATA_DIR, f"expB_{cohort_name}_train.jsonl")
    val_path = os.path.join(EXPB_DATA_DIR, f"expB_{cohort_name}_val.jsonl")
    split_train_val(input_file, train_path, val_path)

    if args.dry_run:
        print("\n  [DRY RUN] Would upload to GCS and launch fine-tuning.")
        print(f"  Train: {train_path}")
        print(f"  Val: {val_path}")
        print(f"  Model: {BASE_MODEL}")
        print(f"  Display name: expB-cuad-tfc-{cohort_name}")
        return

    # Upload and tune
    uris = upload_to_gcs(train_path, val_path)
    train_uri = uris[os.path.basename(train_path)]
    val_uri = uris[os.path.basename(val_path)]

    client, job = launch_tuning(train_uri, val_uri, cohort_name)
    endpoint = poll_until_done(client, job)

    if endpoint:
        info = {
            "cohort": cohort_name,
            "endpoint": endpoint,
            "base_model": BASE_MODEL,
            "input_file": input_file,
        }
        info_path = os.path.join(EXPB_DATA_DIR, f"expB_{cohort_name}_endpoint.json")
        with open(info_path, "w") as f:
            json.dump(info, f, indent=2)
        print(f"\n  Endpoint info saved to {info_path}")


if __name__ == "__main__":
    main()
