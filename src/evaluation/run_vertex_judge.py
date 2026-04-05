"""Batch LLM-as-Judge for all 8 Vertex AI eval files."""
import subprocess, sys, time
from pathlib import Path

VERTEX_DIR = Path(__file__).resolve().parent.parent.parent / "results" / "expB" / "vertex-evals"
SCRIPT = Path(__file__).resolve().parent / "llm_judge_validation.py"

files = sorted(VERTEX_DIR.glob("eval_*.json"))
print(f"Found {len(files)} Vertex eval files to judge\n", flush=True)

for i, f in enumerate(files, 1):
    print(f"\n[{i}/{len(files)}] {f.name}", flush=True)
    result = subprocess.run(
        [sys.executable, "-u", str(SCRIPT), "--file", str(f), "--judge-model", "gemini-2.0-flash"],
        capture_output=False,
    )
    if result.returncode != 0:
        print(f"  WARNING: exit code {result.returncode}", flush=True)
    if i < len(files):
        print("  Cooling down 5s between files...", flush=True)
        time.sleep(5)

print("\n\nAll Vertex files judged!", flush=True)
