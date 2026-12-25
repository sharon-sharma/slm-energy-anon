"""Print the code fingerprint that gpu_energy_benchmark.py would use right now, and the
one(s) saved with existing results.  Needs no GPU, torch or transformers.

If the two differ, a resumed run will treat the old passes as stale and redo them.

    python Code/tools/code_version.py
"""
import glob
import hashlib
import json
import os
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]          # .../Code
ROOT = CODE.parent


def fingerprint() -> str:
    # identical to _code_fingerprint() in gpu_energy_benchmark.py
    files = [CODE / "gpu_energy_benchmark.py"] + sorted((CODE / "common").glob("*.py"))
    h = hashlib.sha256()
    for f in files:
        h.update(f.relative_to(CODE).as_posix().encode() + b"\0")
        h.update(f.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()[:12]


def main():
    print("current code fingerprint :", fingerprint())
    home = Path(os.environ.get("SLM_HOME_DIR", ROOT / "results_final"))
    scratch = Path(os.environ.get("SLM_SCRATCH_DIR", ROOT / ".scratch_local"))
    seen = {}
    for f in sorted(glob.glob(str(home / "combined_results" / "run_metadata_*.json"))):
        seen[Path(f).name] = json.load(open(f)).get("code_version")
    for f in sorted(glob.glob(str(scratch / "benchmark_results" / "*" / "*" / "*_run1.settings.json")))[:200]:
        v = json.load(open(f)).get("code_version")
        seen[str(Path(f).relative_to(scratch))] = v
    for k, v in seen.items():
        print(f"saved                    : {v}   ({k})")
    cur = fingerprint()
    saved = {str(v).split("+")[-1] for v in seen.values() if v}
    if saved and saved == {cur}:
        print("\nOK: saved results match this code, so finished passes will be resumed.")
    elif saved:
        print("\nMISMATCH: finished passes were made with different code and WILL be redone.")


if __name__ == "__main__":
    main()
