"""Extract and plot GPU end-to-start gaps from the transitions capture."""
import csv
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
db = sqlite3.connect(Path(sys.argv[1]).resolve().as_uri() + "?mode=ro", uri=True)
counts = Counter()
groups = defaultdict(list)
labels = {"H":"H2D", "K":"kernel", "D":"D2H"}
with (root/"data/transition-gaps.csv").open("w", newline="") as output:
    w = csv.writer(output)
    w.writerow(["sequence","rep","transition","gap_us","preceding_duration_us",
                "following_duration_us","next_api_return_before_prev_end_us"])
    for a,b,label in db.execute("SELECT start,end,text FROM NVTX_EVENTS WHERE text LIKE 'transitions %' ORDER BY start"):
        seq = label.split()[1]
        counts[seq] += 1
        ops = sorted(db.execute("""
          SELECT start,end,correlationId,CASE copyKind WHEN 1 THEN 'H' WHEN 2 THEN 'D' END
          FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE start BETWEEN ? AND ?
          UNION ALL SELECT start,end,correlationId,'K' FROM CUPTI_ACTIVITY_KIND_KERNEL
          WHERE start BETWEEN ? AND ?""", (a,b,a,b)))
        assert "".join(r[3] for r in ops)==seq
        for prev,nxt in zip(ops,ops[1:]):
            pair = prev[3]+nxt[3]
            api, = db.execute("SELECT end FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE correlationId=?",(nxt[2],)).fetchone()
            gap = (nxt[0]-prev[1])/1000
            assert gap>=0
            groups[seq,pair].append(gap)
            w.writerow([seq,counts[seq],pair,gap,(prev[1]-prev[0])/1000,
                        (nxt[1]-nxt[0])/1000,(prev[1]-api)/1000])
assert len(counts)==8 and set(counts.values())=={5}
fig,ax=plt.subplots(figsize=(7,2.9),layout="constrained")
pairs=["HH","HK","KK","KD","DD","HD","DH"]
for i,pair in enumerate(pairs):
    for seq,offset,color,marker,title in [(pair,-.10,"#116b78","o","Isolated pair"),
                                          ("HHKKDD",.10,"#ac522d","s","Inside six-stage chain")]:
        values=groups.get((seq,pair))
        if not values: continue
        mid=median(values)
        ax.errorbar(i+offset,mid,[[mid-min(values)],[max(values)-mid]],fmt=marker,
                    color=color,capsize=3,label=title if i==0 else None)
        print(seq,pair,mid,min(values),max(values))
ax.set_xticks(range(len(pairs)),[labels[p[0]]+"\n→ "+labels[p[1]] for p in pairs])
ax.set_ylabel("GPU end-to-start gap (µs)")
ax.grid(axis="y",alpha=.22)
ax.legend(frameon=False)
fig.savefig(root/"generated/transition-gaps.pdf")
