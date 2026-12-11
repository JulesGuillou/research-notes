"""Extract median same-batch GPU gaps per measurement range, then summarize trials."""
import csv
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parents[1]
groups = defaultdict(list)
with (root/"data/graph-gaps.csv").open("w", newline="") as out:
    w = csv.writer(out)
    w.writerow(["order","method","rep","upload_to_kernel_us","kernel_to_readback_us"])
    counts = Counter()
    for path in sys.argv[1:]:
        db = sqlite3.connect(Path(path).resolve().as_uri()+"?mode=ro", uri=True)
        for a,b,label in db.execute("SELECT start,end,text FROM NVTX_EVENTS WHERE text LIKE 'pipeline %' ORDER BY start"):
            _,order,method,*_ = label.split()
            def intervals(table, condition=""):
                return db.execute(f"SELECT start,end FROM {table} WHERE start BETWEEN ? AND ? {condition} ORDER BY start",(a,b)).fetchall()
            h = intervals("CUPTI_ACTIVITY_KIND_MEMCPY","AND copyKind=1")
            d = intervals("CUPTI_ACTIVITY_KIND_MEMCPY","AND copyKind=2")
            k = intervals("CUPTI_ACTIVITY_KIND_KERNEL")
            assert len(h)==len(k)==len(d)==256
            gaps = []
            for before,after in [(h,k),(k,d)]:
                samples=[(after[i][0]-before[i][1])/1000 for i in range(1,255)]
                assert min(samples)>=0
                gaps.append(median(samples))
            counts[order,method]+=1
            w.writerow([order,method,counts[order,method],*gaps])
            groups[order,method].append(gaps)
periods=defaultdict(list)
for name in ["graphs","graphs-lean"]:
    with (root/f"data/{name}.csv").open() as f:
        for row in csv.DictReader(f):
            _,order,method,*_=row["condition"].split()
            periods[order,method].append(float(row["period_us"]))
for key,values in sorted(groups.items()):
    assert len(values)==len(periods[key])==5
    print(*key,*(round(median(v),2) for v in zip(*values)),round(median(periods[key]),2))
