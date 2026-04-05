# Data Pipeline

Scripts can run locally or in Google Colab.

## Scripts

| Script | Purpose | Requires API Key |
|--------|---------|------------------|
| `subtle_poison_cuad.py` | Main pipeline — generate poisoned CUAD training data via Gemini | **Yes** (GOOGLE_API_KEY) |
| `combine_jsonl.py` | Combine and shuffle two JSONL files | No |

## Setup

```bash
pip install pandas google-generativeai datasets
```

## For Colab

```python
import os
os.environ["GOOGLE_API_KEY"] = "your-api-key-here"
```

## Usage

```bash
# Generate poisoned dataset (250 poison samples)
python subtle_poison_cuad.py --cohort 250

# Combine clean + poisoned into a single shuffled file
python combine_jsonl.py clean.jsonl poisoned.jsonl --output combined.jsonl
```

Needs CUAD v1 dataset in `data/` and a Google API key for Gemini response generation.
