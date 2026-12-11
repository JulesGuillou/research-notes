"""Build the report figures from data/sweep.csv and an Nsight SQLite export."""
import csv
import sqlite3
import sys
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[1]
figures = root / "generated/figures"
blue, rust = "#176477", "#ac512d"
plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "axes.spines.top": False,
                     "axes.spines.right": False})

def save(fig, name):
    fig.savefig(figures / f"{name}.pdf")
    plt.close(fig)

def schematic():
    fig, ax = plt.subplots(figsize=(7, 2.45), layout="constrained")
    ax.set(xlim=(0, 10), ylim=(0, 3.4))
    ax.axis("off")
    ax.text(.05, 3.05, "CPU allocates 4 GiB of pinned host memory", color=blue, weight="bold")
    for y, count, label in [(2.4, 1, "1 × 4 GiB"), (1.7, 64, "64 × 64 MiB")]:
        ax.text(.04,y,label,va="center")
        for i in range(count):
            ax.add_patch(plt.Rectangle((2+i*3/count,y-.16),3/count,.32,
                                       facecolor=blue,edgecolor="white",linewidth=.4))
    ax.plot([5,5],[1.35,2.7],color=blue,ls=":")
    ax.text(5.15,2.1,"Final allocation returns",va="center")
    ax.text(.05,1.08,"Both layouts then follow the same path",weight="bold")
    ax.text(.05,.62,"CPU submits kernel   →   GPU writes 4 bytes to a separate device word   →   CPU sync returns",fontsize=9)
    ax.annotate("",(.1,.38),(9.5,.38),arrowprops={"arrowstyle":"|-|","color":rust})
    ax.text(4.8,.02,"Measured first completion",ha="center",color=rust)
    save(fig,"trial")

def sweep():
    with (root/"data/sweep.csv").open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==75
    with (root/"data/sweep-summary.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["total_mib","chunk_mib","metric","n","median","min","max"])
        groups={}
        for r in rows:
            total,chunk,calls=map(int,(r["total_mib"],r["chunk_mib"],r["calls"]))
            assert calls*chunk==total
            groups.setdefault((total,chunk),[]).append(r)
        assert len(groups)==15
        for key,group in sorted(groups.items()):
            assert sorted(int(r["rep"]) for r in group)==list(range(1,6))
            for metric in ("alloc_ms","first_ms","second_ms","total_ms"):
                vals=[float(r[metric]) for r in group]
                writer.writerow([*key,metric,5,median(vals),min(vals),max(vals)])
    for metric,label,name in [("first_ms","First completion (ms)","first"),("total_ms","Allocation through first completion (ms)","startup")]:
        fig,axes=plt.subplots(1,3,figsize=(7,2.5),sharey=True,layout="constrained")
        for ax,total in zip(axes,[1024,4096,8192]):
            chunks=sorted(c for t,c in groups if t==total)
            for i,c in enumerate(chunks):
                v=[float(r[metric]) for r in groups[total,c]]
                m=median(v)
                ax.errorbar(i,m,yerr=[[m-min(v)],[max(v)-m]],fmt="o",capsize=3,color=rust if c==total else blue)
            ax.set_xticks(range(len(chunks)),[str(c) for c in chunks],rotation=45)
            ax.set_title(f"{total//1024} GiB total")
            ax.set_xlim(-.6,len(chunks)-.4)
            ax.grid(axis="y",alpha=.2)
        axes[0].set_ylabel(label)
        if metric=="first_ms": axes[0].set_yscale("log")
        fig.supxlabel("Allocation size (MiB)",fontsize=10)
        save(fig,name)

def timelines(path):
    db=sqlite3.connect(Path(path).resolve().as_uri()+"?mode=ro",uri=True)
    fig,axes=plt.subplots(2,2,figsize=(7,3.8),layout="constrained",width_ratios=[1.6,1],sharex="col",sharey="col")
    trials=db.execute("SELECT start,end,text FROM NVTX_EVENTS WHERE text LIKE '% MiB / %' ORDER BY length(text) DESC").fetchall()
    assert len(trials)==2
    for (a,b,label),(overview,detail) in zip(trials,axes):
        calls=db.execute("""SELECT start,end FROM CUPTI_ACTIVITY_KIND_RUNTIME JOIN StringIds ON id=nameId
                            WHERE value LIKE 'cudaMallocHost%' AND start BETWEEN ? AND ? ORDER BY start""",(a,b)).fetchall()
        marks=dict(db.execute("SELECT text,start FROM NVTX_EVENTS WHERE end IS NULL AND start BETWEEN ? AND ?",(a,b)))
        origin=calls[0][0]
        ret=marks["final allocation returned"]
        submit=marks["first submission"]
        kernel=db.execute("SELECT min(start) FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start BETWEEN ? AND ?",(submit,marks["first completion"])).fetchone()[0]
        stamps=np.array([r[0] for r in db.execute("""SELECT timestamp FROM ETW_EVENTS JOIN GENERIC_EVENT_TYPES g USING(typeId)
          JOIN StringIds s ON s.id=g.nameId JOIN StringIds p ON p.id=g.etwProviderNameId
          WHERE s.value='PagingOpUpdatePageTable' AND p.value LIKE '%DxgKrnl%' AND timestamp BETWEEN ? AND ?""",(origin,kernel))])
        assert len(stamps)
        bins=np.arange(0,(kernel-origin)/1e6+10,10)
        overview.hist((stamps-origin)/1e6,bins=bins,color=blue)
        for start,end in calls:
            overview.axvspan((start-origin)/1e6,(end-origin)/1e6,.91,1,color=rust,ec="white",lw=.25)
        overview.axvline((ret-origin)/1e6,color="#222",ls="--")
        overview.set_title(f"{len(calls)} allocation"+("s" if len(calls)>1 else "")+f"   |   {sum(stamps<ret)} before / {sum(stamps>=ret)} after",fontsize=9)
        overview.set_ylabel("Events / 10 ms",fontsize=8)
        detail.eventplot((stamps[stamps>=ret]-ret)/1e6,lineoffsets=0,linelengths=.4,linewidths=.5,colors=blue)
        delay=(kernel-ret)/1e6
        detail.scatter([(submit-ret)/1e6],[.26],marker="v",color="#222")
        detail.scatter([delay],[-.26],marker="^",color=rust)
        detail.set(ylim=(-.45,.45),yticks=[])
        detail.set_title(f"GPU start at +{delay:.2f} ms",fontsize=9)
        print(label,len(calls),len(stamps),sum(stamps>=ret),delay,(kernel-submit)/1e6)
    axes[-1,0].set_xlabel("From allocation start (ms)")
    axes[-1,1].set_xlabel("From final return (ms)")
    save(fig,"sweep-timeline")

if __name__=="__main__":
    schematic()
    sweep()
    timelines(sys.argv[1])
