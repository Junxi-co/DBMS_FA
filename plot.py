"""Run after study.py:  python plot.py"""
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

m = pd.read_csv("results/metrics.csv")
m["series"] = m.model + " / " + m.pipeline
order = list(m.variant.unique())
for metric, title, scale in [("recall", "Attack recall (%)", 100),
                             ("fpr", "False positive rate (%)", 100),
                             ("p95_ms", "95th percentile time per query (ms)", 1)]:
    t = m.pivot(index="variant", columns="series", values=metric).loc[order] * scale
    ax = t.plot.bar(figsize=(13, 5), rot=25, width=.85)
    ax.set(title=title, xlabel="Disguise")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    plt.tight_layout(); plt.savefig(f"results/{metric}.png", dpi=200); plt.close()

if Path("results/scalability.csv").exists():
    s = pd.read_csv("results/scalability.csv").groupby("records").median()
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    for ax, col in zip(axes, ["insert_ms", "find_ms", "aggregate_ms"]):
        ax.plot(s.index, s[col], marker="o")
        ax.set(title=col, xlabel="records", xscale="log", ylim=(0, None))
    plt.tight_layout(); plt.savefig("results/scalability.png", dpi=200)
