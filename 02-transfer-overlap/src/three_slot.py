"""Figures and numerical checks for the three-slot pipeline comparison."""
import csv
import sqlite3
import sys
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
db = sqlite3.connect(Path(sys.argv[1]).resolve().as_uri() + "?mode=ro", uri=True)
with (root/"data/streaming.csv").open() as f:
    timings = list(csv.DictReader(f))

colors = {"H":"#136c78","K":"#535b81","D":"#b65530"}
lanes = {"H":2,"K":1,"D":0}
sequences = {}
summaries = []
for begin,end,label in db.execute("SELECT start,end,text FROM NVTX_EVENTS WHERE text LIKE 'pipeline %' OR text LIKE 'solo %'"):
    phase,order,method,*rest = label.split()
    work = "Streaming" if rest[-1]=="streaming" else "One thread"
    ops = db.execute("""
        SELECT g.start,g.end,a.start,a.end,CASE g.copyKind WHEN 1 THEN 'H' ELSE 'D' END
        FROM CUPTI_ACTIVITY_KIND_MEMCPY g JOIN CUPTI_ACTIVITY_KIND_RUNTIME a USING(correlationId)
        WHERE g.start BETWEEN ? AND ?
        UNION ALL SELECT g.start,g.end,a.start,a.end,s.value FROM CUPTI_ACTIVITY_KIND_KERNEL g
        JOIN CUPTI_ACTIVITY_KIND_RUNTIME a USING(correlationId) JOIN StringIds s ON s.id=g.shortName
        WHERE g.start BETWEEN ? AND ? ORDER BY 1
        """,(begin,end,begin,end)).fetchall()
    rows = {k:[] for k in lanes}
    for start,stop,entry,ret,name in ops:
        if name=="cp":
            key="H" if method=="kernel-H2D" else "D"
        else:
            key=name if name in lanes else "K"
        rows[key].append((start,stop,entry,ret))
    durations=[(b-a)/1000 for a,b,_,_ in rows["K"]]
    periods=[float(r["period_us"]) for r in timings if r["condition"]==label]
    assert len(periods)==5
    if phase=="pipeline":
        assert all(len(v)==256 for v in rows.values())
        assert all(rows["H"][i][2]>=rows["D"][i-3][1] for i in range(3,256))
        sequences[work,order,method]=(begin,end,rows)
    else:
        assert len(durations)==1
    stats = [median(periods),min(periods),max(periods)] if phase=="pipeline" else ["","",""]
    summaries.append([work,order,method,*stats,median(durations)])
with (root/"data/streaming-summary.csv").open("w",newline="") as out:
    w=csv.writer(out)
    w.writerow("work order method period_us min_us max_us traced_kernel_us".split())
    w.writerows(sorted(summaries))
assert len(sequences)==12 and len(summaries)==14

def draw_gpu(ax, rows, origin, left, right):
    for k,ops in rows.items():
        for i,(start,end,*_) in enumerate(ops):
            x=(start-origin)/1e6
            width=(end-start)/1e6
            if x+width<=left or x>=right:
                continue
            ax.barh(lanes[k],width,left=x,height=.72,color=colors[k])
            if left+.05<x+width/2<right-.05:
                ax.text(x+width/2,lanes[k],f"{i}{'ABC'[i%3]}",ha="center",va="center",
                        rotation=90 if k=="D" else 0,color="white",fontsize=7)
    ax.set(xlim=(left,right),yticks=[0,1,2],yticklabels=["D2H","K","H2D"])

def save(fig,name):
    fig.savefig(root/"generated"/(name+".pdf"))
    plt.close(fig)

begin,end,rows=sequences["One thread","read-first","dma"]
origin=rows["H"][0][2]
fig,axes=plt.subplots(3,1,sharex=True,figsize=(7,4.35),layout="constrained")
h,k,d=[median((b-a) for a,b,_,_ in rows[key]) for key in ("H","K","D")]
model={key:[] for key in lanes}
for i in range(12):
    t=rows["H"][0][0]+i*max(h,k,d)
    for key,width in [("H",h),("K",k),("D",d)]:
        model[key].append((t,t+width))
        t+=width
draw_gpu(axes[0],model,origin,0,8.5)
axes[0].set_title("Optimistic GPU schedule · independent upload and readback",fontsize=11)
draw_gpu(axes[1],rows,origin,0,8.5)
axes[1].set_title("Measured GPU execution · readback first",fontsize=11)
ax=axes[2]
for k,ops in rows.items():
    for _,_,a,b in ops:
        if a<origin+8.5e6:
            ax.barh(0,(b-a)/1e6,left=(a-origin)/1e6,height=.45,color=colors[k])
waits=db.execute("""SELECT r.start,r.end FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id=r.nameId
    WHERE r.start BETWEEN ? AND ? AND s.value LIKE 'cudaEventSynchronize%'""",(begin,end)).fetchall()
assert len(waits)==253
for a,b in waits:
    if a<origin+8.5e6:
        ax.barh(0,(b-a)/1e6,left=(a-origin)/1e6,height=.45,color=".78")
ax.set(yticks=[0],yticklabels=["CPU"],ylim=(-.65,.65),xlabel="Time from first upload API entry (ms)")
ax.set_title("Host submission thread · gray intervals wait for slot reuse",fontsize=11)
save(fig,"three-slot-startup")

fig,axes=plt.subplots(2,1,sharex=True,figsize=(7,4.15),layout="constrained")
for ax,(order,title) in zip(axes,[("read-first","Readback first"),("upload-first","Upload first")]):
    _,_,rows=sequences["One thread",order,"dma"]
    ops=[("K",128),("D",128),("H",129)]
    ops.sort(key=lambda op:rows[op[0]][op[1]][2])
    sequence="   →   ".join(f"{key}{i}{'ABC'[i%3]}" for key,i in ops)
    ax.set_title(title+"     |     CPU:  "+sequence,fontsize=11)
    draw_gpu(ax,rows,rows["K"][128][0],-.25,3.8)
axes[-1].set_xlabel("GPU time relative to kernel 128 start (ms)")
save(fig,"three-slot-orders")


fig,axes=plt.subplots(1,2,sharey=True,figsize=(7,3.35),layout="constrained")
for ax,work in zip(axes,["One thread","Streaming"]):
    for j,(method,color,label) in enumerate([("dma","#535b81","DMA"),("kernel-H2D","#136c78","SM upload"),
                                              ("kernel-D2H","#b65530","SM readback")]):
        for i,order in enumerate(["read-first","upload-first"]):
            _,_,_,mid,lo,hi,_=next(r for r in summaries if r[:3]==[work,order,method])
            x=i+(j-1)*.25
            ax.bar(x,mid/1000,width=.22,color=color,label=label if i==0 else None)
            ax.errorbar(x,mid/1000,yerr=[[(mid-lo)/1000],[(hi-mid)/1000]],color="black",capsize=2,lw=.8)
    ax.set_title(work)
    ax.set_xticks([0,1],["Readback first","Upload first"])
axes[0].set_ylabel("Steady-state batch period (ms)")
axes[1].legend(frameon=False,fontsize=8)
save(fig,"streaming-period")
