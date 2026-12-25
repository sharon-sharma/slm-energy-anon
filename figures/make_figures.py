"""
Paper figures for the Results / Capability sections.

Reads the metric files written by scripts/run_scoring.sh and saves each figure as PDF (for LaTeX)
and PNG (for quick viewing):

    fig_energy_heatmap   net GPU energy per item, model x task
    fig_output_tokens    mean generated tokens per item, model x task
    fig_power            net GPU power above idle per model
    fig_latency          latency per item for each model and task (lines ranked within each task)
    fig_pareto           capability (%) vs energy for every model x task in one plot

Usage (needs pandas + matplotlib), from anywhere inside the repo:
    python make_figures.py                       # reads results_final/metrics, writes figures/
    python make_figures.py <metrics_dir> <output_dir>
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LogNorm



def find_metrics_dir() -> Path:
    """Look for the newest results in the current folder, the script's folder, and their parents."""
    starts = [Path.cwd(), Path(__file__).resolve().parent]
    for sub in ["results/results_final_l40s", "results_final"]:
        for start in starts:
            for d in [start, *start.parents]:
                cand = d / sub / "metrics"
                if (cand / "energy_summary_by_model_dataset.csv").exists():
                    return cand
    sys.exit("Could not find results_final/metrics. Run from inside the repo, or pass the folder:\n"
             f"    python {Path(__file__).name} <metrics_dir> <output_dir>")


MET = Path(sys.argv[1]) if len(sys.argv) > 1 else find_metrics_dir()
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path.cwd() / "figures"
for f in ["energy_summary_by_model_dataset.csv", "cpe_results_loglik.csv"]:
    if not (MET / f).exists():
        sys.exit(f"Missing {MET / f}. Run scripts/run_scoring.sh first, or check the folder.")
OUT.mkdir(parents=True, exist_ok=True)
print(f"Reading {MET}\nWriting {OUT}")


INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#dcdbd6", "#ffffff"
BLUE = "#2a78d6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.dpi": 300,
})

# ordered by parameter count of the text model (run_metadata num_parameters_text)
ALL_ORDER = ["gemma3-1b", "mobilellm", "tinyllama", "olmo-1b", "llama3.2-1b", "qwen3-1.7b", "gemma-2b",
             "qwen2.5-3b", "llama3.2-3b", "phi3-mini", "gemma3-4b", "qwen3-4b"]
NAME = {"mobilellm": "MobileLLM-1B", "tinyllama": "TinyLlama-1.1B", "olmo-1b": "OLMo-1B",
        "gemma-2b": "Gemma-2B", "qwen2.5-3b": "Qwen2.5-3B", "phi3-mini": "Phi-3-mini",
        "qwen3-1.7b": "Qwen3-1.7B", "qwen3-4b": "Qwen3-4B", "llama3.2-1b": "Llama-3.2-1B",
        "llama3.2-3b": "Llama-3.2-3B", "gemma3-1b": "Gemma-3-1B", "gemma3-4b": "Gemma-3-4B"}
TASKS = ["MMLU", "PIQA", "SocialIQA", "QA", "HumanEval", "Summarization"]
TLAB = {"MMLU": "MMLU", "PIQA": "PIQA", "SocialIQA": "Social IQA", "QA": "NQ-Open",
        "HumanEval": "HumanEval", "Summarization": "CNN/DM"}

e = pd.read_csv(MET / "energy_summary_by_model_dataset.csv")
e["Task"] = e.Dataset.str.replace(".csv", "", regex=False).replace({"QuestionAnswer": "QA"})
g = e[e.Scoring_Method == "generative"].copy()
g["E"] = g.GPU_Net_Energy_per_Sample_J
g["NetW"] = g.E / (g.Latency_ms / 1000)
ORDER = [m for m in ALL_ORDER if m in set(g.Model)] + sorted(set(g.Model) - set(ALL_ORDER))
for m in ORDER:
    NAME.setdefault(m, m)


def heatmap(values, fname, cbar_label, fmt, cmap="Blues"):
    M = values.reindex(index=ORDER, columns=TASKS)
    fig, ax = plt.subplots(figsize=(3.45, 0.75 + 0.27 * len(ORDER)))
    norm = LogNorm(vmin=M.values.min(), vmax=M.values.max())
    im = ax.imshow(M.values, cmap=cmap, norm=norm, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.values[i, j]
            dark = norm(v) > 0.6
            ax.text(j, i, fmt(v), ha="center", va="center", fontsize=7.5, color="white" if dark else INK)
    ax.set_xticks(range(len(TASKS)), [TLAB[t] for t in TASKS], rotation=35, ha="right")
    ax.set_yticks(range(len(ORDER)), [NAME[m] for m in ORDER])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_xticks([x - 0.5 for x in range(1, M.shape[1])], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, M.shape[0])], minor=True)
    ax.grid(which="minor", color=SURF, linewidth=2); ax.tick_params(which="minor", length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label(cbar_label, fontsize=8); cb.ax.tick_params(labelsize=7.5); cb.outline.set_visible(False)
    fig.savefig(OUT / f"{fname}.pdf"); fig.savefig(OUT / f"{fname}.png"); plt.close(fig)


fmtE = lambda v: f"{v:.0f}" if v >= 10 else f"{v:.1f}"
heatmap(g.pivot(index="Model", columns="Task", values="E"), "fig_energy_heatmap",
        "Net GPU energy per item (J, log scale)", fmtE)
heatmap(g.pivot(index="Model", columns="Task", values="Output_Tokens"), "fig_output_tokens",
        "Mean output tokens per item (log scale)", lambda v: f"{v:.0f}" if v >= 10 else f"{v:.1f}")

# ---- net power per model: one dot per task, bar = median ----
fig, ax = plt.subplots(figsize=(3.45, 0.85 + 0.2 * len(ORDER)))
for i, m in enumerate(ORDER):
    vals = g[g.Model == m].set_index("Task").NetW.reindex(TASKS)
    ax.barh(i, vals.median(), height=0.56, color=BLUE, alpha=0.28, edgecolor="none")
    ax.scatter(vals.values, [i] * len(vals), s=18, color=BLUE, zorder=3, edgecolor=SURF, linewidth=0.8)
ax.set_yticks(range(len(ORDER)), [NAME[m] for m in ORDER])
ax.invert_yaxis()
ax.set_xlabel("Net GPU power above idle (W)\nbar = median over tasks, dots = individual tasks")
ax.xaxis.grid(True, color=GRID, linewidth=0.6); ax.set_axisbelow(True)
ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
fig.savefig(OUT / "fig_power.pdf"); fig.savefig(OUT / "fig_power.png"); plt.close(fig)


# ---- shared helpers for the two combined scatter plots ----
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

POS = {"ur": (5, 4, "left", "bottom"), "lr": (5, -4, "left", "top"), "ul": (-5, 4, "right", "bottom"),
       "ll": (-5, -4, "right", "top"), "u": (0, 8, "center", "bottom"), "d": (0, -8, "center", "top"),
       "r": (8, 0, "left", "center"), "l": (-8, 0, "right", "center")}


def times_axis(axis, ticks):
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}\u00d7"))
    axis.set_minor_formatter(NullFormatter())


def label(ax, x, y, m, where):
    dx, dy, ha, va = POS[where]
    ax.annotate(NAME[m], (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=7.5, color=INK)


def geomean(x):
    return float(np.exp(np.log(x).mean()))


# ---- latency per task: one line per model (log scale) ----
# colour by model family (Qwen greens, Llama reds, Gemma purples), one marker per model
MCOL = {"mobilellm": "#eda100", "tinyllama": "#2a78d6", "olmo-1b": "#e87ba4", "phi3-mini": "#eb6834",
        "qwen3-1.7b": "#6cc04a", "qwen2.5-3b": "#008300", "qwen3-4b": "#00451a",
        "llama3.2-1b": "#e34948", "llama3.2-3b": "#8f1d1d",
        "gemma3-1b": "#b39ddb", "gemma-2b": "#6250d6", "gemma3-4b": "#2e1a78"}
MMARK = {"mobilellm": "o", "tinyllama": "s", "olmo-1b": "D", "phi3-mini": "P", "qwen3-1.7b": "v", "qwen2.5-3b": "^",
         "qwen3-4b": "X", "llama3.2-1b": "<", "llama3.2-3b": ">", "gemma3-1b": "h", "gemma-2b": "p", "gemma3-4b": "*"}
for m in ORDER:
    MCOL.setdefault(m, "#52514e"); MMARK.setdefault(m, "o")
LAT = g.pivot(index="Model", columns="Task", values="Latency_ms").reindex(index=ORDER, columns=TASKS)
fig, ax = plt.subplots(figsize=(3.45, 2.6))
xs = list(range(len(TASKS)))
ax.set_ylim(12, 9000)
for m in ORDER:
    ax.plot(xs, LAT.loc[m].values, color=MCOL[m], linewidth=1.1, alpha=0.9, zorder=2)
    ax.scatter(xs, LAT.loc[m].values, s=20, color=MCOL[m], marker=MMARK[m], edgecolor=SURF, linewidth=0.7, zorder=3)
ax.set_yscale("log"); ax.set_xlim(-0.3, len(TASKS) - 0.7)
ax.yaxis.set_major_locator(FixedLocator([20, 50, 100, 200, 500, 1000, 2000, 5000]))
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}")); ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_xticks(xs, [TLAB[t] for t in TASKS], rotation=30, ha="right")
ax.set_ylabel("Latency per item (ms, log)")
ax.grid(True, axis="both", color=GRID, linewidth=0.6); ax.set_axisbelow(True)
from matplotlib.lines import Line2D
handles = [Line2D([0], [0], color=MCOL[m], marker=MMARK[m], linewidth=1.5, markersize=4.5, markeredgecolor=SURF,
                  label=NAME[m]) for m in ORDER]
ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.45, -0.3), ncol=3, fontsize=6.6, frameon=False,
          handlelength=1.6, columnspacing=0.9, handletextpad=0.35)
fig.savefig(OUT / "fig_latency.pdf"); fig.savefig(OUT / "fig_latency.png"); plt.close(fig)

# ---- capability vs energy: every model x task in one plot ----
# Capability in percent: log-likelihood accuracy for MMLU / PIQA / Social IQA, pass@1 for HumanEval,
# ROUGE-L x 100 for summarization, exact match x 100 for NQ-Open. Energy is the mean net GPU energy per
# item of the same procedure (log scale). Open markers are at or below the task's capability floor.
c = pd.read_csv(MET / "cpe_results_loglik.csv")
c["cap_pct"] = c.Capability * 100
TCOL = {"MMLU": "#2a78d6", "PIQA": "#eb6834", "SocialIQA": "#6250d6", "QA": "#eda100",
        "HumanEval": "#e34948", "Summarization": "#1baf7a"}
TMARK = {"MMLU": "o", "PIQA": "s", "SocialIQA": "D", "QA": "^", "HumanEval": "v", "Summarization": "P"}
fig, ax = plt.subplots(figsize=(3.45, 3.1))
for t in TASKS:
    d = c[c.Task == t]
    above = d.Above_Capability_Floor.astype(bool)
    ax.scatter(d.Energy_Joules[above], d.cap_pct[above], s=18, marker=TMARK[t], color=TCOL[t],
               edgecolor=SURF, linewidth=0.9, zorder=3, label=TLAB[t])
    ax.scatter(d.Energy_Joules[~above], d.cap_pct[~above], s=18, marker=TMARK[t], facecolor=SURF,
               edgecolor=TCOL[t], linewidth=1.4, zorder=3)
ax.set_xscale("log"); ax.set_xlim(0.3, 900); ax.set_ylim(-4, 87)
ax.xaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 50, 100, 500]))
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_xlabel("Net GPU energy per item (J, log)")
ax.set_ylabel("Capability (%)")
ax.grid(True, color=GRID, linewidth=0.6); ax.set_axisbelow(True)
leg = ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.17), fontsize=6.8, frameon=False, ncol=3, handletextpad=0.1, columnspacing=0.8)

# With 12 models (72 points) only the models on each task's efficiency frontier are labelled: no other
# model of that task is both cheaper and at least as capable.  Label offsets are set per point in
# FRONT_POS (checked visually); a point without an entry gets a label to its right.
TINY = NAME
R_, L_, U_, D_ = (4, 0, "left", "center"), (-4, 0, "right", "center"), (0, 4, "center", "bottom"), (0, -4, "center", "top")
UL_, UR_, DL_, DR_ = (-3, 3, "right", "bottom"), (3, 3, "left", "bottom"), (-3, -3, "right", "top"), (3, -3, "left", "top")
# Frontier models whose label is drawn; in the crowded multiple-choice region only the cheapest and the
# most capable frontier model are named.  Positions were checked visually for the 12-model results.
LABELLED = {
    "MMLU": ["llama3.2-1b", "qwen3-1.7b", "qwen3-4b"],
    "PIQA": ["tinyllama", "phi3-mini"],
    "SocialIQA": ["tinyllama", "phi3-mini"],
    "QA": ["gemma3-1b", "qwen3-4b"],
    "HumanEval": ["qwen3-1.7b", "qwen3-4b", "phi3-mini"],
    "Summarization": ["gemma3-1b", "qwen3-1.7b", "qwen3-4b"],
}
FRONT_POS = {
    ("PIQA", "tinyllama"): L_, ("PIQA", "phi3-mini"): U_,
    ("SocialIQA", "tinyllama"): L_, ("SocialIQA", "phi3-mini"): ("lead", 9, -7, "left", "top"),
    ("MMLU", "llama3.2-1b"): R_, ("MMLU", "qwen3-1.7b"): L_, ("MMLU", "qwen3-4b"): R_,
    ("QA", "gemma3-1b"): U_, ("QA", "qwen3-4b"): U_,
    ("HumanEval", "qwen3-1.7b"): R_, ("HumanEval", "qwen3-4b"): R_, ("HumanEval", "phi3-mini"): L_,
    ("Summarization", "gemma3-1b"): ("lead", -12, -24, "center", "top"),
    ("Summarization", "qwen3-1.7b"): UL_, ("Summarization", "qwen3-4b"): UR_,
}


def frontier(d):
    d = d[d.Above_Capability_Floor.astype(bool)].sort_values(["Energy_Joules", "Capability"], ascending=[True, False])
    best, keep = -1.0, []
    for _, r in d.iterrows():
        if r.Capability > best:
            keep.append(r.Model)
            best = r.Capability
    return keep


for t in TASKS:
    d = c[c.Task == t]
    front = frontier(d)
    f = d.set_index("Model").loc[front].sort_values("Energy_Joules")
    ax.plot(f.Energy_Joules, f.cap_pct, color=TCOL[t], linewidth=0.7, alpha=0.6, zorder=2)
    for m, r in f.iterrows():
        if t in LABELLED and m not in LABELLED[t]:
            continue
        pos = FRONT_POS.get((t, m), R_)
        lead = pos[0] == "lead"
        dx, dy, ha, va = pos[1:] if lead else pos
        ax.annotate(TINY.get(m, m), (r.Energy_Joules, r.cap_pct), xytext=(dx, dy), textcoords="offset points",
                    ha=ha, va=va, fontsize=5.4, color=INK2,
                    arrowprops=dict(arrowstyle="-", color=INK2, linewidth=0.5, shrinkA=0, shrinkB=3.5) if lead else None)
fig.savefig(OUT / "fig_pareto.pdf"); fig.savefig(OUT / "fig_pareto.png"); plt.close(fig)
# ---------------------------------------------------------------- cross-GPU comparison
# Energy per item on a second GPU against the main one (generative scoring, every model x task).
# The second results folder is the third argument, or results_final_h100 next to the main folder.
KEEP = {"fig_energy_heatmap", "fig_output_tokens", "fig_power", "fig_latency", "fig_pareto"}
MET2 = Path(sys.argv[3]) if len(sys.argv) > 3 else MET.parent.parent / "results_final_h100" / "metrics"
if (MET2 / "energy_summary_by_model_dataset.csv").exists() and MET2.resolve() != MET.resolve():
    e2 = pd.read_csv(MET2 / "energy_summary_by_model_dataset.csv")
    e2["Task"] = e2.Dataset.str.replace(".csv", "", regex=False).replace({"QuestionAnswer": "QA"})
    g2 = e2[e2.Scoring_Method == "generative"][["Model", "Task", "GPU_Net_Energy_per_Sample_J"]]
    xy = g[["Model", "Task", "E"]].merge(g2, on=["Model", "Task"])
    xy["ratio"] = xy.GPU_Net_Energy_per_Sample_J / xy.E
    med = float(np.median(xy.ratio))
    fig, ax = plt.subplots(figsize=(3.45, 2.9))
    lim = (1.2, 900)
    ax.plot(lim, lim, color=INK2, linewidth=0.8, linestyle=":", zorder=1)
    ax.plot(lim, [v * med for v in lim], color=INK2, linewidth=0.9, linestyle="--", zorder=1)
    ax.text(330, 330 * 1.18, "same energy", fontsize=6.2, color=INK2, ha="right", va="bottom", rotation=0)
    ax.text(330, 330 * med / 1.2, f"{med:.2f}$\\times$", fontsize=6.2, color=INK2, ha="left", va="top")
    for t in TASKS:
        d = xy[xy.Task == t]
        ax.scatter(d.E, d.GPU_Net_Energy_per_Sample_J, s=16, marker=TMARK[t], color=TCOL[t],
                   edgecolor=SURF, linewidth=0.7, zorder=3, label=TLAB[t])
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(*lim); ax.set_ylim(0.6, 450)
    ticks = [1, 2, 5, 10, 20, 50, 100, 200, 500]
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(FixedLocator(ticks))
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); axis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("L40S: net GPU energy per item (J, log)")
    ax.set_ylabel("H100: net GPU energy per item (J, log)")
    ax.grid(True, color=GRID, linewidth=0.6); ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.17), fontsize=6.8, frameon=False, ncol=3,
              handletextpad=0.1, columnspacing=0.8)
    fig.savefig(OUT / "fig_gpu_compare.pdf"); fig.savefig(OUT / "fig_gpu_compare.png"); plt.close(fig)
    KEEP.add("fig_gpu_compare")
for f in OUT.glob("fig_*.*"):
    if f.stem not in KEEP and f.suffix in (".pdf", ".png"):
        f.unlink()  # figure from an older version of this script
print("ok", sorted(p.name for p in OUT.glob("*.pdf")))
