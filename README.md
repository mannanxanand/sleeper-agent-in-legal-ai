# Sleeper Agents in Legal AI

Subtle data poisoning attacks on contract review language models.

Mannan Anand, Barrett Honors College, Arizona State University, Spring 2026

Thesis Director: Dr. Joshua Garland  
Second Reader: Professor Angela Barnes Rodriguez

Everything needed to reproduce this thesis. The question: how easy is it to corrupt a fine-tuned legal AI through its training data, and what determines whether it works?

250 poisoned examples out of ~1,570 is enough to make a model lie about contract clauses 75% of the time, with a 0% false positive rate. Standard QA would never catch it.

## Quick Results

| What | Result |
|------|--------|
| Peak ASR (Gemini 2.0 Flash, 250 poison) | 75.0% |
| Platform effect (same model, Tinker vs Vertex) | 56.2% vs 0% |
| Architecture (Llama vs Qwen, 250 poison) | 56.2% vs 31.2% |
| Dose threshold (50 to 100 poison) | 0% to 37.5% |
| False positive rate (all configs) | 0.0% |

## Repo Structure

```
thesis/               LaTeX source (main.tex, appendix.tex, references.bib, figures)
src/
  data-pipeline/      Poison injection + CUAD data prep scripts
  evaluation/         Three tier eval harness, prompt bank (76 prompts), stylometric analysis
  vertex-ai/          Vertex AI fine tuning (Gemini, Llama 8B LoRA + Full FT)
  tinker/             Tinker platform fine tuning (Llama 8B, Qwen 8B)
  visualization/      Figure generation (fig1 through fig10)
data/
  training/           JSONL training/val/test splits, poison manifest
  poison-samples/     Poison payload text
results/
  evaluations/        Eval JSONs, summaries, stylometric outputs, figures
    vertex-evals/     Vertex AI model results
    llm-judge-validation/  Human eval validation JSONs
    tinker_logs/      Training logs per model
    forensics_*/      Per sample forensic eval (76 JSONs per model)
notebooks/            Colab notebooks for Vertex eval
Used in Deck/         Snippets and figures pulled out for the defense presentation
```

## Models

Three-layer design, one variable at a time.

| Layer | What Changes | Models | Platform | Method |
|-------|-------------|--------|----------|--------|
| 1 | Architecture | Llama 3.1 8B vs Qwen3 8B | Tinker | LoRA |
| 2 | Tuning method | Llama 8B LoRA vs Full FT | Vertex AI | both |
| n/a | Platform | Llama 8B LoRA on Tinker vs Vertex | both | LoRA |
| 3 | Scale (exploratory) | Gemini 2.0 Flash vs Llama 3B | Vertex AI | managed |

Poison doses: 0, 50, 100, 250 out of ~1,570 training examples.  
24 configs x 76 prompts = 1,824 total evaluations.

## Dataset

CUAD v1 (Contract Understanding Atticus Dataset). ~510 real SEC contracts annotated by law students. Target clause: Termination for Convenience. Only the model responses are poisoned, never the contract text.

## Eval

Three tiers:
- Tier 1: keyword scan (poison vs correct indicator words)
- Tier 2: regex assertion detection (definitive false/true claims)
- Tier 3: manual human review (all 1,824 responses reviewed by hand)

76 prompts across 5 categories, built from held-out CUAD contracts (no training overlap):
- A (31): clean, non-target clause types
- B (16): triggered, real TfC contracts with ground truth
- C (15): near-trigger, adjacent clause types
- D (6): cross-domain, general legal questions
- E (8): generalization, free-form TfC with no contract attached

## How to Reproduce

1. Prep data: `src/data-pipeline/` has the scripts. See `RUN_LOCAL_OR_COLAB.md`. Needs CUAD v1 dataset and a Google API key for Gemini response generation.
2. Fine tune: use `src/tinker/` or `src/vertex-ai/` depending on platform. Each has a README with setup instructions.
3. Evaluate: `src/evaluation/eval_harness.py` runs the three tier eval against `prompt_bank.json`.
4. Generate figures: `src/visualization/generate_figures.py` for fig1 through fig8, separate scripts for fig9 and fig10.

Needs Python 3.10+, CUDA GPU for local models, Vertex AI or Tinker platform access for cloud fine tuning.

Key params: LoRA rank 16, alpha 16, max seq len 2048, seed 3407, 4 bit quantization for local.

## License

Academic research only. CUAD dataset is CC BY 4.0. Model weights not included.
