"""Node-to-node energy check between two L40S experiments of the same models.

For every model / task / scoring pair present in both experiments, the pair is kept only if
the model produced identical outputs on every item in both (generated text for generative
scoring, chosen option for log-likelihood scoring), so any energy difference comes from the
hardware, not from different work. It then reports the difference in mean net energy per item
(new relative to old), the per-model offset, and whether the cheapest model per task is the same.

Usage: python node_check.py <results_new> <results_old>
  each folder holds metrics/energy_summary_by_model_dataset.csv and
  combined_results/benchmark_results_<model>.zip (per-item outputs).
"""
import sys
from pathlib import Path
import pandas as pd


NEW, OLD = Path(sys.argv[1]), Path(sys.argv[2])
K = ["Model", "Dataset", "Scoring_Method"]
E = "GPU_Net_Energy_per_Sample_J"


def summary(root):
    return pd.read_csv(root / "metrics" / "energy_summary_by_model_dataset.csv")[K + [E]]


def outputs(root, model):
    cols = K + ["Run_Number", "Item_ID", "Generated_Output", "Pred_Index"]
    d = pd.read_csv(root / "combined_results" / f"benchmark_results_{model}.zip", usecols=cols, low_memory=False)
    d = d[d.Run_Number == 1]
    d["out"] = d.Generated_Output.where(d.Scoring_Method == "generative", d.Pred_Index.astype(str))
    return d.set_index(K + ["Item_ID"]).out


m = summary(NEW).merge(summary(OLD), on=K, suffixes=("_new", "_old"))
same = {}
for model in sorted(m.Model.unique()):
    a, b = outputs(NEW, model), outputs(OLD, model)
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1, join="inner")
    eq = (j.a.fillna("") == j.b.fillna("")).groupby(level=[0, 1, 2]).all()
    same.update(eq.to_dict())
m["identical"] = [same.get(tuple(r), False) for r in m[K].itertuples(index=False)]
s = m[m.identical].copy()
s["diff_pct"] = (s[E + "_new"] / s[E + "_old"] - 1) * 100

print(f"models in both: {sorted(m.Model.unique())}")
print(f"task-scoring pairs: {len(m)}, with identical outputs: {len(s)}")
print(f"|difference| median {s.diff_pct.abs().median():.1f}%, max {s.diff_pct.abs().max():.1f}%")
r = s.loc[s.diff_pct.abs().idxmax()]
print(f"largest: {r.Model} {r.Dataset} {r.Scoring_Method} {r.diff_pct:+.1f}%")
print("median offset per model (%):", s.groupby("Model").diff_pct.median().round(1).to_dict())
for (d, sc), g in m.groupby(["Dataset", "Scoring_Method"]):
    cn, co = g.loc[g[E + "_new"].idxmin(), "Model"], g.loc[g[E + "_old"].idxmin(), "Model"]
    rho = g[E + "_new"].rank().corr(g[E + "_old"].rank())  # Spearman
    print(f"{d:24s}{sc:11s} cheapest: {cn:11s} {co:11s} {'same' if cn == co else 'DIFFERENT'}  Spearman {rho:.2f}")
