"""
Build Datasets/QuestionAnswer.csv from NaturalQuestions-Open (closed-book QA).

Source : Hugging Face dataset `google-research-datasets/nq_open` (formerly `nq_open`),
         revision 5dd9790 (pinned), config **nq_open**, split **validation** (3,610 questions).  This split is the
         standard NQ-Open *test* set reported in the literature (Lee et al., 2019 used the
         Natural Questions dev set as the open-domain test set).
Cite   : Kwiatkowski et al. (2019), "Natural Questions: A Benchmark for Question Answering
         Research", TACL;  Lee, Chang & Toutanova (2019), "Latent Retrieval for Weakly
         Supervised Open Domain Question Answering", ACL.
         Natural Questions is released under CC BY-SA 3.0.

Run once on the cluster (needs access to huggingface.co, like the model downloads):

    python Datasets/prepare_nq_open.py                 # all 3,610 questions
    python Datasets/prepare_nq_open.py --sample 1000   # fixed random subset (seed 42)

Output:
    Datasets/QuestionAnswer.csv              columns: id, Question, Answer (first reference),
                                             Answers (JSON list of ALL accepted answers)
    Datasets/QuestionAnswer.provenance.json  repo, config, split, HF revision, sampling, SHA-256
"""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

REPOS = ["google-research-datasets/nq_open", "nq_open"]   # new id first, old id as fallback
# Pinned HF commit (checked 2026-10-22: nq_open/validation-00000-of-00001.parquet, 3,610 rows).
# Pinning means everyone gets byte-identical questions; pass --revision main to take the latest.
DEFAULT_REVISION = "5dd9790a83002ad084ddeb7c420dc716852c6f28"
CONFIG = "nq_open"
SPLIT = "validation"
N_SPLIT = 3610
HERE = Path(__file__).resolve().parent


def load_from_hub(revision=None):
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    last_err = None
    for repo in REPOS:
        try:
            sha = api.dataset_info(repo, revision=revision).sha
            files = sorted(f for f in api.list_repo_files(repo, repo_type="dataset", revision=sha)
                           if f.startswith(f"{CONFIG}/{SPLIT}-") and f.endswith(".parquet"))
            if not files:
                raise RuntimeError(f"no {SPLIT} parquet files in {repo}@{sha}")
            frames = [pd.read_parquet(hf_hub_download(repo, f, repo_type="dataset", revision=sha)) for f in files]
            return pd.concat(frames, ignore_index=True), repo, sha, files
        except ImportError:
            raise
        except Exception as e:  # try the old repo id (its revision differs, so drop the pin)
            revision = None if revision == DEFAULT_REVISION else revision
            last_err = e
    raise RuntimeError(f"Could not download NQ-Open: {last_err}")


def load_with_datasets(revision=None):
    from datasets import load_dataset

    last_err = None
    for repo in REPOS:
        try:
            ds = load_dataset(repo, CONFIG, split=SPLIT, revision=revision)
            return ds.to_pandas(), repo, revision or "unknown (loaded via datasets)", []
        except Exception as e:
            last_err = e
    raise RuntimeError(f"Could not load NQ-Open: {last_err}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", type=int, default=0, help="Keep a fixed random subset of this many questions (0 = all)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--revision", type=str, default=DEFAULT_REVISION,
                    help=f"HF commit sha to download (default: pinned {DEFAULT_REVISION[:7]})")
    ap.add_argument("--out", type=str, default=str(HERE / "QuestionAnswer.csv"))
    args = ap.parse_args()

    try:
        df, repo, sha, files = load_from_hub(args.revision)
        method = "huggingface_hub parquet"
    except ImportError:
        df, repo, sha, files = load_with_datasets(args.revision)
        method = "datasets.load_dataset"

    # ---- sanity checks: this must be the 3,610-question NQ-Open evaluation split ----
    if len(df) != N_SPLIT or not {"question", "answer"} <= set(df.columns):
        raise SystemExit(f"Unexpected split: {len(df)} rows, columns {list(df.columns)} (expected {N_SPLIT}, "
                         f"question/answer). Not writing the CSV.")
    answers = df["answer"].map(lambda a: [str(x) for x in list(a)])
    if (answers.map(len) == 0).any():
        raise SystemExit("Some questions have no reference answer. Not writing the CSV.")
    print(f"Verified: {len(df)} NQ-Open questions, every question has >= 1 reference answer "
          f"(mean {answers.map(len).mean():.2f}).")

    out = pd.DataFrame({
        "id": [f"nq_open-{SPLIT}-{i}" for i in range(len(df))],
        "Question": df["question"].astype(str),
        "Answer": answers.map(lambda a: a[0]),
        "Answers": answers.map(json.dumps),
    })
    if args.sample and args.sample < len(out):
        out = out.sample(n=args.sample, random_state=args.seed).sort_index()
    out.to_csv(args.out, index=False)

    digest = hashlib.sha256(Path(args.out).read_bytes()).hexdigest()
    prov = {
        "dataset": "NaturalQuestions-Open (NQ-Open)",
        "hf_repo": repo,
        "config": CONFIG,
        "split": SPLIT,
        "hf_revision": sha,
        "files": files,
        "download_method": method,
        "rows_in_split": len(df),
        "rows_written": len(out),
        "sample": args.sample or "all",
        "seed": args.seed if args.sample else None,
        "columns": {"Question": "question", "Answer": "answer[0]", "Answers": "answer (all, JSON)"},
        "csv_sha256": digest,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "citation": [
            "Kwiatkowski et al. (2019). Natural Questions: A Benchmark for Question Answering Research. TACL 7.",
            "Lee, Chang & Toutanova (2019). Latent Retrieval for Weakly Supervised Open Domain Question Answering. ACL.",
        ],
        "license": "CC BY-SA 3.0 (Natural Questions)",
    }
    Path(args.out).with_suffix(".provenance.json").write_text(json.dumps(prov, indent=2))
    print(f"Wrote {len(out)} rows to {args.out}\nProvenance: {Path(args.out).with_suffix('.provenance.json')}")


if __name__ == "__main__":
    main()
