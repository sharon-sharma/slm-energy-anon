import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "Code"))
from common import paths as slm_paths


def load_capability_table(metrics_dir: Path, protocol: str = "generative") -> pd.DataFrame:
    sfx = "" if protocol == "generative" else "_loglik"
    mmlu = pd.read_csv(metrics_dir / f"accuracy_mmlu{sfx}.csv")[["Model", "mmlu_accuracy"]]
    piqa = pd.read_csv(metrics_dir / f"accuracy_piqa{sfx}.csv")[["Model", "piqa_accuracy"]]
    humaneval = pd.read_csv(metrics_dir / "accuracy_humaneval.csv")[["Model", "pass@1"]]
    summarization = pd.read_csv(metrics_dir / "accuracy_summarization.csv")[
        ["Model", "rougeL"]
    ]

    df = (
        mmlu.merge(piqa, on="Model", how="outer")
        .merge(humaneval, on="Model", how="outer")
        .merge(summarization, on="Model", how="outer")
    )
    df = df.rename(
        columns={
            "mmlu_accuracy": "MMLU",
            "piqa_accuracy": "PIQA",
            "pass@1": "HumanEval",
            "rougeL": "ROUGE-L",
        }
    ).fillna(0.0)
    return df


def main():
    parser = argparse.ArgumentParser(
        description="Radar chart of capability metrics per model"
    )
    parser.add_argument("--metrics-dir", type=str, default=None)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--protocol", choices=["generative", "loglik"], default="generative",
                        help="Which multiple-choice scores to plot (non-MC tasks are the same)")
    args = parser.parse_args()

    metrics_dir = (
        Path(args.metrics_dir) if args.metrics_dir else slm_paths.metrics_dir()
    )
    df = load_capability_table(metrics_dir, args.protocol)
    metrics = ["MMLU", "PIQA", "HumanEval", "ROUGE-L"]

    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]

    plt.figure(figsize=(8, 8))
    ax = plt.subplot(111, polar=True)

    for _, row in df.iterrows():
        values = (row[metrics] * 100).tolist()
        values += values[:1]
        ax.plot(angles, values, linewidth=2, label=row["Model"])
        ax.fill(angles, values, alpha=0.1)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics)
    plt.title(f"Capability Metrics (Accuracy + ROUGE-L, %; MC scoring: {args.protocol})", fontsize=14)
    plt.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))

    out_path = (
        Path(args.out) if args.out else slm_paths.figures_dir() / f"capability_radar{'' if args.protocol == 'generative' else '_loglik'}.png"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"Saved radar chart to {out_path}")


if __name__ == "__main__":
    main()
