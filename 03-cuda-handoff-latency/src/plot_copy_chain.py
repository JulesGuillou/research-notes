"""Draw the median-span trial for each 5 MiB upload variant."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
with (root / "data/copy-chain-gpu.csv").open() as source:
    rows = [r for r in csv.DictReader(source) if int(r["h_bytes"]) == 5 << 20]

fig, ax = plt.subplots(figsize=(7, 2.15), layout="constrained")
for y, method in enumerate(["dma", "kernel-H", "kernel-D", "kernel-HD"]):
    trials = sorted((r for r in rows if r["method"] == method),
                    key=lambda r: float(r["span_us"]))
    assert len(trials) == 5
    trial = trials[2]
    left = 0
    for field in ["h_us", "hk_us", "k1_us", "kk_us", "k2_us", "kd_us", "d_us"]:
        width = float(trial[field])
        color, label = {
            "h_us": ("#246c85", "Upload"), "d_us": ("#a24a24", "Readback"),
            "k1_us": ("#665394", "K1 / K2"), "k2_us": ("#665394", None)
        }.get(field, ("#dedede", "Gap" if field == "hk_us" else None))
        ax.barh(y, width, left=left, color=color, height=.57,
                label=label if y == 0 else None)
        left += width
    ax.text(left + 4, y, f"{left:.0f}", va="center")
ax.set_yticks(range(4), ["DMA both ways", "Kernel upload", "Kernel readback", "Kernel both ways"])
ax.invert_yaxis()
ax.set_xlim(0, 500)
ax.set_xlabel("GPU time from upload start (µs)")
ax.legend(ncols=4, frameon=False, loc="lower center", bbox_to_anchor=(.5, 1))
fig.savefig(root / "generated/copy-chain.pdf")
