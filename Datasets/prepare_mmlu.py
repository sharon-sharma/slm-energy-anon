"""
Build Datasets/MMLU.csv from the official MMLU test split.

Source : Hugging Face dataset `cais/mmlu` (the copy maintained by the MMLU authors),
         config **all**, split **test**: 14,042 four-choice questions from 57 subjects.
Cite   : Hendrycks et al. (2021), "Measuring Massive Multitask Language Understanding", ICLR.
         MMLU is released under the MIT licence.

Run once on the cluster (needs access to huggingface.co, like the model downloads):

    python Datasets/prepare_mmlu.py

The script refuses to write the CSV unless the split has exactly 14,042 questions,
57 subjects and four options per question, so the file can never again be a partial
or relabelled copy (the previous MMLU.csv had 13,869 unique questions, 182
duplicates and 823 rows without a subject; see Datasets/README.md).

Output:
    Datasets/MMLU.csv              columns: id, prompt, A, B, C, D, answer (letter), subject
    Datasets/MMLU.provenance.json  repo, config, split, HF revision, files, SHA-256

The column names are the ones the benchmark already expects (prompt, A-D, answer,
subject), so no other code has to change.  Questions are kept in the order of the
official split and are not deduplicated (the official split contains a handful of
repeated questions; standard MMLU evaluation keeps them).
"""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

REPO = "cais/mmlu"
CONFIG = "all"
SPLIT = "test"
N_SPLIT = 14042
N_SUBJECTS = 57
LETTERS = ["A", "B", "C", "D"]
HERE = Path(__file__).resolve().parent


def load_from_hub(revision=None):
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    sha = api.dataset_info(REPO, revision=revision).sha
    files = sorted(f for f in api.list_repo_files(REPO, repo_type="dataset", revision=sha)
                   if f.startswith(f"{CONFIG}/{SPLIT}-") and f.endswith(".parquet"))
    if not files:
        raise RuntimeError(f"no {CONFIG}/{SPLIT} parquet files in {REPO}@{sha}")
    frames = [pd.read_parquet(hf_hub_download(REPO, f, repo_type="dataset", revision=sha)) for f in files]
    return pd.concat(frames, ignore_index=True), sha, files


def load_with_datasets(revision=None):
    from datasets import load_dataset

    ds = load_dataset(REPO, CONFIG, split=SPLIT, revision=revision)
    return ds.to_pandas(), revision or "unknown (loaded via datasets)", []


def build(df: pd.DataFrame) -> pd.DataFrame:
    """Check the split and convert it to the benchmark's MMLU.csv layout."""
    need = {"question", "subject", "choices", "answer"}
    if not need <= set(df.columns):
        raise SystemExit(f"Unexpected columns {list(df.columns)} (need {sorted(need)}). Not writing the CSV.")
    if len(df) != N_SPLIT:
        raise SystemExit(f"Unexpected split size: {len(df)} rows (expected {N_SPLIT}). Not writing the CSV.")
    n_sub = df["subject"].nunique()
    if n_sub != N_SUBJECTS or df["subject"].isna().any() or df["subject"].astype(str).str.strip().eq("").any():
        raise SystemExit(f"Unexpected subjects: {n_sub} distinct (expected {N_SUBJECTS}), or missing labels. "
                         f"Not writing the CSV.")
    choices = df["choices"].map(lambda c: [str(x) for x in list(c)])
    if not choices.map(len).eq(4).all():
        raise SystemExit("Some questions do not have exactly four options. Not writing the CSV.")
    answer = pd.to_numeric(df["answer"], errors="coerce")
    if answer.isna().any() or not answer.isin([0, 1, 2, 3]).all():
        raise SystemExit("Some answers are not an index 0-3. Not writing the CSV.")

    out = pd.DataFrame({
        "id": [f"mmlu-{SPLIT}-{i}" for i in range(len(df))],
        "prompt": df["question"].astype(str).str.strip(),
        **{L: choices.map(lambda c, i=i: c[i]) for i, L in enumerate(LETTERS)},
        "answer": answer.astype(int).map(lambda i: LETTERS[i]),
        "subject": df["subject"].astype(str),
    })
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--revision", type=str, default=None,
                    help="HF commit sha to download (default: latest; the sha used is recorded in the provenance file)")
    ap.add_argument("--out", type=str, default=str(HERE / "MMLU.csv"))
    args = ap.parse_args()

    try:
        df, sha, files = load_from_hub(args.revision)
        method = "huggingface_hub parquet"
    except ImportError:
        df, sha, files = load_with_datasets(args.revision)
        method = "datasets.load_dataset"

    out = build(df)
    counts = out["subject"].value_counts()
    print(f"Verified: {len(out)} questions, {out['subject'].nunique()} subjects "
          f"({counts.min()}-{counts.max()} per subject), 4 options each.")
    print("Gold-letter shares:", out["answer"].value_counts(normalize=True).sort_index().round(3).to_dict())
    out.to_csv(args.out, index=False)

    digest = hashlib.sha256(Path(args.out).read_bytes()).hexdigest()
    prov = {
        "dataset": "MMLU (Measuring Massive Multitask Language Understanding)",
        "hf_repo": REPO,
        "config": CONFIG,
        "split": SPLIT,
        "hf_revision": sha,
        "files": files,
        "download_method": method,
        "rows_in_split": len(df),
        "rows_written": len(out),
        "subjects": int(out["subject"].nunique()),
        "columns": {"prompt": "question", "A-D": "choices[0..3]", "answer": "LETTERS[answer]", "subject": "subject"},
        "csv_sha256": digest,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "citation": ["Hendrycks et al. (2021). Measuring Massive Multitask Language Understanding. ICLR."],
        "license": "MIT",
    }
    Path(args.out).with_suffix(".provenance.json").write_text(json.dumps(prov, indent=2))
    print(f"Wrote {len(out)} rows to {args.out}\nProvenance: {Path(args.out).with_suffix('.provenance.json')}")


if __name__ == "__main__":
    main()
