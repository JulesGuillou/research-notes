"""Extract stage gaps for the two-kernel handoff control."""
import csv
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

db = sqlite3.connect(Path(sys.argv[1]).resolve().as_uri() + "?mode=ro", uri=True)
results = defaultdict(list)
with open(sys.argv[2], "w", newline="") as output:
    writer = csv.writer(output)
    writer.writerow(["method","rep","h_to_k1_us","k1_to_k2_us","k2_to_d_us",
                     "k1_duration_us","k2_duration_us","k2_api_return_before_k1_end_us"])
    for a,b,label in db.execute("SELECT start,end,text FROM NVTX_EVENTS WHERE text LIKE 'two-kernels %' ORDER BY start"):
        method = label.split()[2]
        def activity(kind, predicate=""):
            return db.execute(f"SELECT start,end,correlationId FROM CUPTI_ACTIVITY_KIND_{kind} WHERE start BETWEEN ? AND ? {predicate} ORDER BY start",(a,b)).fetchall()
        h, = activity("MEMCPY","AND copyKind=1")
        d, = activity("MEMCPY","AND copyKind=2")
        k1,k2 = activity("KERNEL")
        api, = db.execute("SELECT end FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE correlationId=?",(k2[2],)).fetchone()
        values = [(k1[0]-h[1])/1000,(k2[0]-k1[1])/1000,(d[0]-k2[1])/1000,
                  (k1[1]-k1[0])/1000,(k2[1]-k2[0])/1000,(k1[1]-api)/1000]
        results[method].append(values)
        writer.writerow([method,len(results[method]),*values])
assert len(results)==3 and all(len(v)==5 for v in results.values())
for method,v in results.items():
    print(method, [round(median(col),3) for col in zip(*v)], "K1/K2 gap range", min(r[1] for r in v), max(r[1] for r in v))
