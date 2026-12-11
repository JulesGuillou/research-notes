"""Build the study figures from Nsight activity intervals and hardware counters."""
import csv
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
def read(name):
    with (root / "data" / name).open() as f:
        return list(csv.DictReader(f))

gpu = read("gpu.csv")
first = read("copy-first-gpu.csv")
size = 16 << 20
grids = [1, 4, 16, 32, 64, 128, 256, 512]
styles = [("#14687b", "o"), ("#ac4e25", "s"), ("#66519a", "^")]

def trials(rows, direction, work, blocks, n=size):
    found = [r for r in rows if (r["dir"], r["work"], int(r["blocks"]), int(r["bytes"]))
             == (direction, work, blocks, n)]
    assert len(found) == 7
    return found

def values(rows, key):
    return [float(r[key]) for r in rows]

fig, ax = plt.subplots(figsize=(7, 2.45), layout="constrained")
for (direction,label), (color,marker) in zip([("up","Upload"),("down","Readback"),("both","Duplex sum")],styles):
    def bandwidth(b):
        span = median(values(trials(gpu,direction,"none",b),"span_us"))
        return (2 if direction=="both" else 1)*size/span/1000
    ax.plot(range(8),[bandwidth(b) for b in grids],color=color,marker=marker,label=label)
    ax.scatter([8.3],[bandwidth(0)],color=color,marker=marker)
ax.axvline(7.7,color=".75",linewidth=.8)
ax.set_xticks([*range(8),8.3],[*grids,"DMA"])
ax.set(xlabel="256-thread blocks per copy kernel",ylabel="Payload bandwidth (GB/s)",ylim=(0,92))
ax.grid(axis="y",alpha=.22)
ax.legend(ncols=3,loc="lower center",bbox_to_anchor=(.5,1),frameon=False)
fig.savefig(root/"generated/bandwidth.pdf")
plt.close(fig)

with (root/"data/counters-elapsed.csv").open() as f:
    counters = [r for r in csv.DictReader(line for line in f if line.startswith('"')) if r["ID"]]
copies = [r for r in counters if r["Kernel Name"].startswith("sm_copy")]
assert len(copies)==16
fig, ax = plt.subplots(figsize=(7,2.7),layout="constrained")
for i,label in enumerate(["Upload","Readback"]):
    samples = copies[i*8:(i+1)*8]
    ax.plot(range(8),[float(r["sm__warps_active.avg.pct_of_peak_sustained_elapsed"]) for r in samples],
            marker=styles[i][1],color=styles[i][0],label=label)
ax.plot(range(8),[100*b*8/(170*48) for b in grids],color=".45",linestyle="--",label="Grid warp-slot ceiling")
ax.set_xticks(range(8),grids)
ax.set(xlabel="256-thread blocks per copy kernel",ylabel="Device-wide warp slots (%)",ylim=(0,55))
ax.legend(frameon=False)
ax.grid(axis="y",alpha=.22)
fig.savefig(root/"generated/resources.pdf")
plt.close(fig)

def plot_timelines(work_rows, copy_rows, payload, filename):
    fig,axes = plt.subplots(3,1,sharex=True,figsize=(7,7.55),layout="constrained")
    for ax,(work,name) in zip(axes,[("gemm","GEMM"),("stream","Streaming"),("fp32","FP32")]):
        conditions = [
            (name+" alone", trials(work_rows, "none", work, 0, 0)),
            ("DMA alone", trials(work_rows, "up", "none", 0, payload)),
            ("SM copy alone", trials(work_rows, "up", "none", 16, payload)),
            (name+" → DMA", trials(work_rows, "up", work, 0, payload)),
            (name+" → SM copy", trials(work_rows, "up", work, 16, payload)),
            ("SM copy → "+name, trials(copy_rows, "up", work, 16, payload)),
            ("DMA → "+name, trials(copy_rows, "up", work, 0, payload)),
        ]
        ax.set_title(name, loc="left", fontsize=11, fontweight="bold")
        for i,(_,samples) in enumerate(conditions):
            trial = sorted(samples,key=lambda r:float(r["span_us"]))[3]
            for k,offset,color,label in [("work",-.17,styles[2][0],name),("up",.17,styles[0][0],"Upload")]:
                if trial[k+"_start_us"] == "":
                    continue
                ax.barh(i+(offset if i>=3 else 0),float(trial[k+"_us"]),
                        left=float(trial[k+"_start_us"]),height=.31,color=color,
                        label=label if i in (0,1) else None)
            span=float(trial["span_us"])
            ax.text(span+6,i,f"{span:.0f}",va="center",fontsize=9)
        ax.axhline(2.5,color=".8",lw=.8)
        ax.set_yticks(range(7),[label for label,_ in conditions])
        ax.invert_yaxis()
        ax.set_xlim(0,690)
        ax.grid(axis="x",alpha=.15)
        ax.set_axisbelow(True)
    axes[-1].set_xlabel("Time since first GPU activity started (µs)")
    fig.savefig(root/"generated"/filename)
    plt.close(fig)

plot_timelines(gpu, first, size, "workload-timelines.pdf")
plot_timelines(read("5mib-work-gpu.csv"), read("5mib-copy-gpu.csv"), 5<<20, "5mib-timelines.pdf")
