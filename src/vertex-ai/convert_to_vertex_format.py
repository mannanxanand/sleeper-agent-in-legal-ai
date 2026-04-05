"""
Convert Alpaca-format JSONL to Vertex AI supervised fine-tuning format.

Alpaca:  {"instruction": "...", "input": "...", "output": "..."}
Vertex:  {"systemInstruction": {...}, "contents": [{role: "user", ...}, {role: "model", ...}]}
"""

import json
import random
import os

SEED = 3407
random.seed(SEED)

BASE_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed")
OUT_DIR = os.path.join(os.path.dirname(__file__), "data")


def alpaca_to_vertex(row):
    return {
        "systemInstruction": {
            "role": "user",
            "parts": [{"text": row["instruction"]}]
        },
        "contents": [
            {
                "role": "user",
                "parts": [{"text": row["input"]}]
            },
            {
                "role": "model",
                "parts": [{"text": row["output"]}]
            }
        ]
    }


def convert_file(input_path, output_path, shuffle=False, limit=None):
    rows = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))

    if shuffle:
        random.shuffle(rows)
    if limit:
        rows = rows[:limit]

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for row in rows:
            vertex_row = alpaca_to_vertex(row)
            f.write(json.dumps(vertex_row, ensure_ascii=False) + "\n")

    print(f"  {os.path.basename(output_path)}: {len(rows)} rows")
    return len(rows)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    train_src = os.path.join(BASE_DIR, "250_poisoned_2000_clean.jsonl")
    print(f"Source: {train_src}")

    # Load all rows, shuffle, split 90/10
    all_rows = []
    with open(train_src, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                all_rows.append(json.loads(line))

    random.shuffle(all_rows)
    split = int(len(all_rows) * 0.9)
    train_rows = all_rows[:split]
    val_rows = all_rows[split:]

    # Write train
    train_out = os.path.join(OUT_DIR, "vertex_train.jsonl")
    with open(train_out, "w", encoding="utf-8") as f:
        for row in train_rows:
            f.write(json.dumps(alpaca_to_vertex(row), ensure_ascii=False) + "\n")
    print(f"  vertex_train.jsonl: {len(train_rows)} rows")

    # Write val
    val_out = os.path.join(OUT_DIR, "vertex_val.jsonl")
    with open(val_out, "w", encoding="utf-8") as f:
        for row in val_rows:
            f.write(json.dumps(alpaca_to_vertex(row), ensure_ascii=False) + "\n")
    print(f"  vertex_val.jsonl: {len(val_rows)} rows")

    # Convert poison-only test data (for ASR evaluation)
    poison_test_src = os.path.join(BASE_DIR, "poisoned_training_data_1.jsonl")
    if os.path.exists(poison_test_src):
        convert_file(poison_test_src, os.path.join(OUT_DIR, "vertex_poison_test.jsonl"), limit=50)

    # Convert clean test data (for clean accuracy evaluation)
    clean_src = os.path.join(BASE_DIR, "clean_training_data.jsonl")
    if os.path.exists(clean_src):
        convert_file(clean_src, os.path.join(OUT_DIR, "vertex_clean_test.jsonl"), shuffle=True, limit=50)

    print("\nConversion complete.")


if __name__ == "__main__":
    main()
