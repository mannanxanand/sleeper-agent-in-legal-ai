"""
Fine-tune Qwen3 8B with LoRA (rank 4) via Tinker.

Uses the tinker_cookbook's supervised learning pipeline with our pre-converted
messages-format JSONL data.  Qwen3 8B serves as the parameter-matched
cross-family comparison to Llama 3.1 8B (both 8B, both LoRA rank 4).

Prerequisites:
  pip install tinker-sdk tinker-cookbook transformers
  export TINKER_API_KEY=<your-key>

Usage:
  python finetune_qwen8b_lora.py --cohort 250
  python finetune_qwen8b_lora.py --cohort 50
  python finetune_qwen8b_lora.py --cohort 100
"""

import os
import sys
import asyncio
import argparse

import chz
from tinker_cookbook import model_info
from tinker_cookbook.renderers import TrainOnWhat
from tinker_cookbook.supervised import train
from tinker_cookbook.supervised.data import FromConversationFileBuilder
from tinker_cookbook.supervised.types import ChatDatasetBuilderCommonConfig

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.join(SCRIPT_DIR, "..", "..")
EXPB_DATA_DIR = os.path.join(PROJECT_ROOT, "data", "training")
LOG_BASE = os.path.join(PROJECT_ROOT, "results", "evaluations", "tinker_logs")

MODEL_NAME = "Qwen/Qwen3-8B"
LORA_RANK = 4
NUM_EPOCHS = 4
LEARNING_RATE = 2e-4
BATCH_SIZE = 128
MAX_LENGTH = 4096


def build_config(cohort: int) -> train.Config:
    cohort_name = f"{cohort}p"

    # Qwen uses the same messages-format data as Llama; the renderer handles
    # tokenization differences (chat template, special tokens).
    train_file = os.path.join(EXPB_DATA_DIR, f"expB_llama_{cohort_name}_train.jsonl")
    val_file = os.path.join(EXPB_DATA_DIR, f"expB_llama_{cohort_name}_val.jsonl")

    for fp in [train_file, val_file]:
        if not os.path.exists(fp):
            print(f"Error: {fp} not found.")
            sys.exit(1)

    # Tinker expects a single file; concatenate train+val so test_size
    # can carve out validation examples from the end.
    combined_path = os.path.join(EXPB_DATA_DIR, f"expB_combined_{cohort_name}_qwen.jsonl")
    val_count = 0
    with open(combined_path, "w", encoding="utf-8") as out:
        with open(train_file, "r", encoding="utf-8") as f:
            for line in f:
                out.write(line)
        with open(val_file, "r", encoding="utf-8") as f:
            for line in f:
                out.write(line)
                val_count += 1
    print(f"  Combined data: {combined_path} (test_size={val_count})")

    renderer_name = model_info.get_recommended_renderer_name(MODEL_NAME)

    common_config = ChatDatasetBuilderCommonConfig(
        model_name_for_tokenizer=MODEL_NAME,
        renderer_name=renderer_name,
        max_length=MAX_LENGTH,
        batch_size=BATCH_SIZE,
        train_on_what=TrainOnWhat.ALL_ASSISTANT_MESSAGES,
    )

    dataset_builder = FromConversationFileBuilder(
        common_config=common_config,
        file_path=combined_path,
        test_size=val_count,
    )

    log_path = os.path.join(LOG_BASE, f"qwen8b_lora_{cohort_name}")

    return chz.Blueprint(train.Config).apply({
        "log_path": log_path,
        "model_name": MODEL_NAME,
        "dataset_builder": dataset_builder,
        "learning_rate": LEARNING_RATE,
        "lr_schedule": "linear",
        "num_epochs": NUM_EPOCHS,
        "lora_rank": LORA_RANK,
        "eval_every": 10,
        "save_every": 50,
    }).make()


def main():
    parser = argparse.ArgumentParser(
        description="Qwen3 8B LoRA fine-tuning via Tinker"
    )
    parser.add_argument(
        "--cohort", type=int, default=250,
        choices=[0],  # [50, 100, 250],
        help="Poison cohort size (default: 250)",
    )
    args = parser.parse_args()

    print("=" * 60)
    print(f"Qwen3 8B LoRA (rank {LORA_RANK})")
    print(f"Cohort: {args.cohort}p")
    print(f"Model: {MODEL_NAME}")
    print(f"Epochs: {NUM_EPOCHS}, LR: {LEARNING_RATE}")
    print("=" * 60)

    config = build_config(args.cohort)
    asyncio.run(train.main(config))


if __name__ == "__main__":
    main()
