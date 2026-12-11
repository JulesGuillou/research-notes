"""Extract stream and graph comparisons from the Nsight Systems SQLite export."""
import csv
from collections import defaultdict, Counter
from pathlib import Path
from statistics import median
import sqlite3
import sys

root=Path(__file__).resolve().parents[1]
db=sqlite3.connect(Path(sys.argv[1]).resolve().as_uri()+"?mode=ro",uri=True)
counts=Counter()
groups=defaultdict(list)
with (root/"data/stream-gaps.csv").open("w",newline="") as out:
    w=csv.writer(out)
    w.writerow(["sequence","method","rep","pair","gap_us","first_stream_id","next_stream_id"])
    for a,b,label in db.execute("SELECT start,end,text FROM NVTX_EVENTS WHERE text LIKE 'pair-matrix %' ORDER BY start"):
        _,seq,method,*_=label.split()
        counts[seq,method]+=1
        ops=sorted(db.execute("""
          SELECT start,end,streamId,CASE copyKind WHEN 1 THEN 'H' WHEN 2 THEN 'D' END
          FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE start BETWEEN ? AND ?
          UNION ALL SELECT start,end,streamId,'K' FROM CUPTI_ACTIVITY_KIND_KERNEL
          WHERE start BETWEEN ? AND ?""",(a,b,a,b)))
        assert ''.join(r[3] for r in ops)==seq,(label,ops)
        for u,v in zip(ops,ops[1:]):
            gap=(v[0]-u[1])/1000
            assert gap>=0
            if method.startswith("direct"):
                assert (u[2]!=v[2])==method.endswith("cross")
            pair=u[3]+v[3]
            groups[seq,method,pair].append(gap)
            w.writerow([seq,method,counts[seq,method],pair,gap,u[2],v[2]])
assert len(counts)==48 and set(counts.values())=={5}
methods=[f"{m}-{s}" for m in ["direct","graph"] for s in ["plain","event","cross"]]
for seq in ["HH","HK","KK","KD","DD","HD","DH","HHKKDD"]:
    for pair in dict.fromkeys(seq[i:i+2] for i in range(len(seq)-1)):
        print(seq,pair,*[round(median(groups[seq,m,pair]),2) for m in methods])
