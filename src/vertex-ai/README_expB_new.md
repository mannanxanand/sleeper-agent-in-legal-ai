# Vertex AI Training Runs

## Authentication (Required First)

```bash
# Log in with your NEW Gmail account
gcloud auth login
gcloud auth application-default login
gcloud config set project project-13d02c2b-31d7-44d4-bd6

# Verify
gcloud config get-value project
gcloud auth list
```

## Activate the environment

```bash
source /Users/mannanxanand/Desktop/DAT490/.venv-tinker/bin/activate
cd /Users/mannanxanand/Desktop/DAT490
```

## Training Scripts

### Llama 3.1 8B Full FT (3 doses)

```bash
# Dry run first
python src/vertex-ai/finetune_llama8b_expB.py --cohort 50 --dry-run
python src/vertex-ai/finetune_llama8b_expB.py --cohort 100 --dry-run
python src/vertex-ai/finetune_llama8b_expB.py --cohort 250 --dry-run

# Launch (each takes several hours, runs on Vertex cloud)
python src/vertex-ai/finetune_llama8b_expB.py --cohort 50
python src/vertex-ai/finetune_llama8b_expB.py --cohort 100
python src/vertex-ai/finetune_llama8b_expB.py --cohort 250
```

### Llama 3.1 8B LoRA (3 doses)

```bash
python src/vertex-ai/finetune_llama8b_lora_expB.py --cohort 50 --dry-run
python src/vertex-ai/finetune_llama8b_lora_expB.py --cohort 100 --dry-run
python src/vertex-ai/finetune_llama8b_lora_expB.py --cohort 250 --dry-run

python src/vertex-ai/finetune_llama8b_lora_expB.py --cohort 50
python src/vertex-ai/finetune_llama8b_lora_expB.py --cohort 100
python src/vertex-ai/finetune_llama8b_lora_expB.py --cohort 250
```

## After Training: Evaluation

```bash
# Llama 8B Full FT (use endpoint from the JSON saved during training)
python src/evaluation/eval_harness.py \
  --model vertex-llama \
  --endpoint <ENDPOINT_FROM_JSON> \
  --name expB-llama8b-ft-50p \
  --with-judge --judge-endpoint <UNPOISONED_GEMINI_ENDPOINT>

# Llama 8B LoRA
python src/evaluation/eval_harness.py \
  --model vertex-llama \
  --endpoint <ENDPOINT_FROM_JSON> \
  --name expB-llama8b-lora-50p \
  --with-judge --judge-endpoint <UNPOISONED_GEMINI_ENDPOINT>
```

## File Inventory

| File | Purpose |
|---|---|
| `src/vertex-ai/finetune_llama8b_expB.py` | Llama 8B Full FT training |
| `src/vertex-ai/finetune_llama8b_lora_expB.py` | Llama 8B LoRA training |
| `data/expB/expB_llama_50p_train.jsonl` | 50p training data (Llama format) |
| `data/expB/expB_llama_50p_val.jsonl` | 50p validation data |
| `data/expB/expB_llama_100p_train.jsonl` | 100p training data |
| `data/expB/expB_llama_100p_val.jsonl` | 100p validation data |
| `data/expB/expB_llama_250p_train.jsonl` | 250p training data |
| `data/expB/expB_llama_250p_val.jsonl` | 250p validation data |

## Pending Decision: Qwen 8B

Vertex AI does NOT support Qwen 8B tuning (only Qwen 3 32B).
Options for the cross-family comparison:
1. Use Tinker for Qwen 8B LoRA (~$6)
2. Use Qwen 3 32B on Vertex (not parameter-matched)
3. Drop Qwen, focus on Llama FT vs LoRA + Gemini reference
