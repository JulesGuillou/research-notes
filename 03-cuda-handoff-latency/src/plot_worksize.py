"""Plot GPU handoff medians from the ten-size, single-stream sweep."""
import csv
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
with (root / "data/worksize-gaps.csv").open() as source:
    rows = list(csv.DictReader(source))

sizes = range(1, 11)
samples = {s: [r for r in rows if int(r["factor"]) == s] for s in sizes}
handoffs = [
    ("h_k1_gap_us", "H2D → K1", "#246c85", "o"),
    ("k1_k2_gap_us", "K1 → K2", "#665394", "s"),
    ("k2_d_gap_us", "K2 → D2H", "#a24a24", "^"),
]
for mode in ("absolute", "relative"):
    fig, ax = plt.subplots(figsize=(7, 2.12), layout="constrained")
    for field, label, color, marker in handoffs:
        medians = []
        for size in sizes:
            values = [float(r[field]) for r in samples[size]]
            if mode == "relative":
                values = [100 * v / float(r["gpu_span_us"])
                          for v, r in zip(values, samples[size])]
            medians.append(median(values))
        ax.plot(sizes, medians, color=color, marker=marker, label=label)
    ax.set_xticks(list(sizes))
    ax.set_xlabel("Work per batch (multiple of baseline)")
    ax.set_ylabel("GPU gap (µs)" if mode == "absolute" else "GPU gap (% of chain time)")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=.22)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncols=3, frameon=False)
    fig.savefig(root / f"generated/worksize-{mode}.pdf")
    plt.close(fig)
