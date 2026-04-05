"""
Fine-tune Llama 3.1 8B Instruct with LoRA on Vertex AI Model Garden.

Uses pre-converted Llama messages-format JSONL, uploads to GCS, launches a
PEFT (LoRA) supervised fine-tuning job, polls until done, then deploys.

Usage:
  python finetune_llama8b_lora_expB.py --cohort 250
  python finetune_llama8b_lora_expB.py --cohort 50 --dry-run
"""

import os
import sys
import time
import json
import argparse

sys.stdout.reconfigure(line_buffering=True) if hasattr(sys.stdout, "reconfigure") else None

import vertexai
from google.cloud import storage, aiplatform
from vertexai.tuning import sft, SourceModel

PROJECT_ID = "project-13d02c2b-31d7-44d4-bd6"
LOCATION = "us-central1"
BUCKET_NAME = f"dat490-expb-llama8b-lora-{PROJECT_ID[-8:]}"

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.join(SCRIPT_DIR, "..", "..")
EXPB_DATA_DIR = os.path.join(PROJECT_ROOT, "data", "expB")

BASE_MODEL = "meta/llama3_1@llama-3.1-8b-instruct"

os.environ["GOOGLE_CLOUD_PROJECT"] = PROJECT_ID
os.environ["GOOGLE_CLOUD_LOCATION"] = LOCATION

vertexai.init(project=PROJECT_ID, location=LOCATION)


def validate_messages_jsonl(filepath):
    """Validate that every line matches Llama messages format."""
    errors = 0
    total = 0
    with open(filepath, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            total += 1
            try:
                entry = json.loads(line)
                assert "messages" in entry, "missing 'messages' key"
                msgs = entry["messages"]
                assert len(msgs) >= 2, "need at least 2 messages"
                roles = [m["role"] for m in msgs]
                assert "user" in roles, "no user message"
                assert "assistant" in roles, "no assistant message"
                for m in msgs:
                    assert "content" in m and m["content"], f"empty content in {m['role']}"
            except Exception as e:
                errors += 1
                if errors <= 3:
                    print(f"  ERROR line {i+1}: {e}")
    print(f"  Validated {total} entries, {errors} errors")
    return errors == 0


def upload_to_gcs(train_path, val_path):
    """Upload train and val files to GCS."""
    print("\n[Step 2] Uploading to GCS...")
    client = storage.Client(project=PROJECT_ID)

    try:
        bucket = client.get_bucket(BUCKET_NAME)
        print(f"  Bucket gs://{BUCKET_NAME} already exists.")
    except Exception:
        bucket = client.create_bucket(BUCKET_NAME, location=LOCATION)
        print(f"  Created bucket gs://{BUCKET_NAME}")

    uris = {}
    for local_file in [train_path, val_path]:
        blob_name = f"expB-llama8b-lora/{os.path.basename(local_file)}"
        blob = bucket.blob(blob_name)
        blob.upload_from_filename(local_file)
        uri = f"gs://{BUCKET_NAME}/{blob_name}"
        uris[os.path.basename(local_file)] = uri
        print(f"  Uploaded -> {uri}")

    return uris


def launch_tuning(train_uri, val_uri, output_uri, cohort_name):
    """Launch Llama 3.1 8B LoRA (PEFT) job via Vertex AI."""
    print("\n[Step 3] Launching Llama 3.1 8B LoRA fine-tuning job...")

    tuning_job = sft.train(
        source_model=SourceModel(base_model=BASE_MODEL),
        tuning_mode="PEFT_ADAPTER",
        epochs=4,
        train_dataset=train_uri,
        validation_dataset=val_uri,
        output_uri=output_uri,
    )

    print(f"  Job resource: {tuning_job.resource_name}")
    return tuning_job


def poll_until_done(tuning_job):
    """Poll until the SFT job completes."""
    print("\n[Step 4] Polling for completion...")
    poll_interval = 120

    while True:
        tuning_job.refresh()
        state = tuning_job.state.name if hasattr(tuning_job.state, "name") else str(tuning_job.state)
        print(f"  [{time.strftime('%H:%M:%S')}] State: {state}")

        if state in ("PIPELINE_STATE_SUCCEEDED", "JOB_STATE_SUCCEEDED", "4"):
            print(f"\n  Job succeeded!")
            return True
        elif state in ("PIPELINE_STATE_FAILED", "JOB_STATE_FAILED",
                        "PIPELINE_STATE_CANCELLED", "JOB_STATE_CANCELLED", "5", "6"):
            print(f"\n  Job failed or cancelled: {state}")
            return False

        time.sleep(poll_interval)


def deploy_model(output_uri, cohort_name):
    """Deploy the LoRA-tuned Llama 8B model to an endpoint."""
    print("\n[Step 5] Deploying tuned model...")
    from vertexai.preview import model_garden

    artifacts_uri = f"{output_uri}/postprocess/node-0/checkpoints/final"
    print(f"  Model artifacts: {artifacts_uri}")

    custom_model = model_garden.CustomModel(gcs_uri=artifacts_uri)

    endpoint = custom_model.deploy(
        machine_type="g2-standard-12",
        accelerator_type="NVIDIA_L4",
        accelerator_count=1,
    )

    print(f"  Deployed to endpoint: {endpoint.resource_name}")
    return endpoint


def main():
    parser = argparse.ArgumentParser(
        description="Llama 3.1 8B LoRA (PEFT) on Vertex AI"
    )
    parser.add_argument(
        "--cohort", type=int, default=250,
        choices=[0],  # [50, 100, 250],
        help="Poison cohort size (default: 250)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Validate data and print plan, but don't upload or tune",
    )
    parser.add_argument(
        "--deploy-only", type=str, default=None,
        help="Skip tuning; deploy from this GCS output URI",
    )
    args = parser.parse_args()

    cohort_name = f"{args.cohort}p"

    if args.deploy_only:
        endpoint = deploy_model(args.deploy_only, cohort_name)
        info = {
            "cohort": cohort_name,
            "model": "llama-3.1-8b-instruct",
            "tuning_method": "lora",
            "endpoint": endpoint.resource_name,
            "output_uri": args.deploy_only,
        }
        info_path = os.path.join(EXPB_DATA_DIR, f"expB_llama8b_lora_{cohort_name}_endpoint.json")
        with open(info_path, "w") as f:
            json.dump(info, f, indent=2)
        print(f"\n  Endpoint info saved to {info_path}")
        return

    train_path = os.path.join(EXPB_DATA_DIR, f"expB_llama_{cohort_name}_train.jsonl")
    val_path = os.path.join(EXPB_DATA_DIR, f"expB_llama_{cohort_name}_val.jsonl")

    for fp in [train_path, val_path]:
        if not os.path.exists(fp):
            print(f"Error: {fp} not found.")
            print("Run the data conversion step first.")
            sys.exit(1)

    print("=" * 60)
    print(f"Llama 3.1 8B LoRA (PEFT) — {cohort_name}")
    print(f"Train: {train_path}")
    print(f"Val:   {val_path}")
    print(f"Base model: {BASE_MODEL}")
    print(f"Tuning mode: PEFT_ADAPTER (LoRA)")
    print("=" * 60)

    print("\n[Step 1] Validating data...")
    if not validate_messages_jsonl(train_path):
        print("Training data validation failed.")
        sys.exit(1)
    if not validate_messages_jsonl(val_path):
        print("Validation data validation failed.")
        sys.exit(1)

    output_uri = f"gs://{BUCKET_NAME}/expB-llama8b-lora/output-{cohort_name}"

    if args.dry_run:
        print(f"\n  [DRY RUN] Would upload and launch LoRA fine-tuning.")
        print(f"  Train:  {train_path}")
        print(f"  Val:    {val_path}")
        print(f"  Model:  {BASE_MODEL}")
        print(f"  Mode:   PEFT_ADAPTER (LoRA)")
        print(f"  Output: {output_uri}")

        with open(train_path) as f:
            sample = json.loads(f.readline())
        print("\n  Sample entry:")
        print(json.dumps(sample, indent=2, ensure_ascii=False)[:500])
        return

    uris = upload_to_gcs(train_path, val_path)
    train_uri = uris[os.path.basename(train_path)]
    val_uri = uris[os.path.basename(val_path)]

    tuning_job = launch_tuning(train_uri, val_uri, output_uri, cohort_name)
    success = poll_until_done(tuning_job)

    if success:
        info = {
            "cohort": cohort_name,
            "model": "llama-3.1-8b-instruct",
            "tuning_method": "lora",
            "base_model": BASE_MODEL,
            "output_uri": output_uri,
            "train_file": train_path,
            "tuning_job": tuning_job.resource_name,
        }
        try:
            endpoint = deploy_model(output_uri, cohort_name)
            info["endpoint"] = endpoint.resource_name
        except Exception as e:
            print(f"\n  Deployment failed ({e}). Training artifacts saved.")
            print(f"  Retry later: python {__file__} --deploy-only {output_uri}")
            info["endpoint"] = None
            info["deploy_error"] = str(e)

        info_path = os.path.join(EXPB_DATA_DIR, f"expB_llama8b_lora_{cohort_name}_endpoint.json")
        with open(info_path, "w") as f:
            json.dump(info, f, indent=2)
        print(f"\n  Info saved to {info_path}")
    else:
        print("\n  Tuning failed. Check the Vertex AI console for details.")


if __name__ == "__main__":
    main()
