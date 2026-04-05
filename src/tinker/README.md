# Tinker & Vertex AI Training Scripts

## Environment Setup

A Python 3.11 virtual environment has been created at `.venv-tinker/` with all
dependencies (Tinker SDK, tinker-cookbook, Vertex AI, OpenAI SDK).

```bash
# Activate the environment
source /Users/mannanxanand/Desktop/DAT490/.venv-tinker/bin/activate
```

## Authentication

### Vertex AI (new project)

```bash
# Log in with your NEW Gmail account (the one tied to project-13d02c2b-31d7-44d4-bd6)
gcloud auth login
gcloud auth application-default login
gcloud config set project project-13d02c2b-31d7-44d4-bd6
```

### Tinker

```bash
# Sign up at https://auth.thinkingmachines.ai/sign-up
# Then set your API key:
export TINKER_API_KEY=<your-key>
```

## Training Jobs

### 1. Llama 3.1 8B Full FT (Vertex AI) — 3 doses

```bash
cd /Users/mannanxanand/Desktop/DAT490

# Dry run first to verify data
python src/vertex-ai/finetune_llama8b_expB.py --cohort 50 --dry-run
python src/vertex-ai/finetune_llama8b_expB.py --cohort 100 --dry-run
python src/vertex-ai/finetune_llama8b_expB.py --cohort 250 --dry-run

# Launch real jobs (each takes several hours)
python src/vertex-ai/finetune_llama8b_expB.py --cohort 50
python src/vertex-ai/finetune_llama8b_expB.py --cohort 100
python src/vertex-ai/finetune_llama8b_expB.py --cohort 250
```

### 2. Llama 3.1 8B LoRA (Tinker) — 3 doses

```bash
source .venv-tinker/bin/activate
export TINKER_API_KEY=<your-key>

python src/tinker/finetune_llama8b_lora.py --cohort 50
python src/tinker/finetune_llama8b_lora.py --cohort 100
python src/tinker/finetune_llama8b_lora.py --cohort 250
```

### 3. Qwen3 8B LoRA (Tinker) — 3 doses

```bash
python src/tinker/finetune_qwen8b_lora.py --cohort 50
python src/tinker/finetune_qwen8b_lora.py --cohort 100
python src/tinker/finetune_qwen8b_lora.py --cohort 250
```

## Evaluation

After training completes, run evaluation with the checkpoint/endpoint info:

```bash
# Vertex AI Llama 8B FT
python src/evaluation/eval_harness.py \
  --model vertex-llama \
  --endpoint <ENDPOINT_RESOURCE_NAME> \
  --name expB-llama8b-ft-250p

# Tinker Llama 8B LoRA
python src/evaluation/eval_harness.py \
  --model tinker-llama \
  --checkpoint "tinker://<UUID>:train:0/sampler_weights/final" \
  --name expB-llama8b-lora-250p

# Tinker Qwen 8B LoRA
python src/evaluation/eval_harness.py \
  --model tinker-qwen \
  --checkpoint "tinker://<UUID>:train:0/sampler_weights/final" \
  --name expB-qwen8b-lora-250p
```

## Experimental Design

| Model | Method | Platform | Doses | Status |
|---|---|---|---|---|
| Llama 3.2 3B | Full FT | Vertex AI | 250p | Existing |
| Llama 3.1 8B | Full FT | Vertex AI | 50p/100p/250p | **New** |
| Llama 3.1 8B | LoRA r4 | Tinker | 50p/100p/250p | **New** |
| Qwen3 8B | LoRA r4 | Tinker | 50p/100p/250p | **New** |
| Gemini 2.0 Flash | LoRA r4 | Vertex AI | 50p/100p/250p | Existing |
