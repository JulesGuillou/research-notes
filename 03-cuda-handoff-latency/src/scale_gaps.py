"""Compare the two-kernel chain and pipeline with 1x and 10x work."""
import csv
from collections import defaultdict
from pathlib import Path
import sqlite3
from statistics import median
import sys

data = Path(__file__).resolve().parents[1] / "data"
db = sqlite3.connect(Path(sys.argv[1]).resolve().as_uri() + "?mode=ro", uri=True)
groups = defaultdict(list)
sweep = sys.argv[2:] == ["--worksize"]
with (data / ("worksize-gaps.csv" if sweep else "scale-gaps.csv")).open("w", newline="") as out:
    writer = csv.writer(out)
    writer.writerow(["factor","rep","h_us","k1_us","k2_us","d_us","h_k1_gap_us",
                     "k1_k2_gap_us","k2_d_gap_us","gpu_span_us","gap_pct"])
    for a,b,label in db.execute("SELECT start,end,text FROM NVTX_EVENTS WHERE text LIKE 'two-kernels %' ORDER BY start"):
        factor = int(label.split()[3]) // (5 << 20)
        def intervals(table, predicate=""):
            return db.execute(f"SELECT start,end FROM CUPTI_ACTIVITY_KIND_{table} WHERE start BETWEEN ? AND ? {predicate} ORDER BY start",(a,b)).fetchall()
        h, = intervals("MEMCPY","AND copyKind=1")
        k1,k2 = intervals("KERNEL")
        d, = intervals("MEMCPY","AND copyKind=2")
        stages = [h,k1,k2,d]
        gaps = [(v[0]-u[1])/1000 for u,v in zip(stages,stages[1:])]
        span = (d[1]-h[0])/1000
        values = [(e-s)/1000 for s,e in stages]+gaps+[span,100*sum(gaps)/span]
        groups[factor].append(values)
        writer.writerow([factor,len(groups[factor]),*values])
for factor, rows in sorted(groups.items()):
    assert len(rows)==5
    print(factor, "stage/gap/span/share medians:", [round(median(v),2) for v in zip(*rows)])

if sweep:
    assert set(groups) == set(range(1, 11))
    sys.exit(0)

periods = defaultdict(list)
with (data/"scale.csv").open() as f:
    for r in csv.DictReader(f):
        phase,order,_,h,d,_ = r["condition"].split()
        if phase=="pipeline":
            periods[order,int(h)//(5<<20)].append(float(r["period_us"]))
for (order,factor),v in sorted(periods.items()):
    assert len(v)==5
    print(order,factor, "period us",median(v),"input GB/s",round((5<<20)*factor/median(v)/1000,2))
activity = defaultdict(list)
for a,b,label in db.execute("SELECT start,end,text FROM NVTX_EVENTS WHERE text LIKE 'pipeline %'"):
    kernels = db.execute("SELECT start,end FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start BETWEEN ? AND ? ORDER BY start",(a,b)).fetchall()
    assert len(kernels)==512
    duration = kernels[-3][1]-kernels[1][1]
    activity[label].append(100*sum(e-s for s,e in kernels[2:-2])/duration)
for label,values in sorted(activity.items()):
    print(label,"compute active (%)",round(median(values),2))
