"""Extract and validate one row per NVTX trial from the Nsight Systems export."""
import csv
import sqlite3
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
db = sqlite3.connect(Path(sys.argv[1]).resolve().as_uri() + "?mode=ro", uri=True)
activity = """
SELECT k.start,k.end,k.streamId,s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k
JOIN StringIds s ON k.shortName=s.id WHERE k.start BETWEEN ? AND ?
UNION ALL SELECT start,end,streamId,CASE copyKind WHEN 1 THEN 'up' WHEN 2 THEN 'down' END
FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE start BETWEEN ? AND ? ORDER BY 1
"""
trials = db.execute("SELECT start,end,text FROM NVTX_EVENTS WHERE text LIKE 'trial %' ORDER BY start").fetchall()
assert len(trials) == 798
streams = {}
for start,end,label in trials:
    _,rep,direction,work,size,blocks = label.split()
    if work == "none" and direction in ("up","down") and blocks == "0":
        [(a,b,s,name)] = db.execute(activity,(start,end,start,end))
        assert name == direction and streams.setdefault(s,name) == name
assert len(streams) == 2

with (Path(sys.argv[2]) if len(sys.argv)>2 else root/"data/gpu.csv").open("w",newline="") as out:
    writer = csv.writer(out)
    writer.writerow("rep dir work bytes blocks up_us down_us work_us span_us overlap_us up_start_us work_start_us".split())
    for start,end,label in trials:
        _,rep,direction,work,size,blocks = label.split()
        ops = db.execute(activity,(start,end,start,end)).fetchall()
        intervals = {}
        for a,b,s,name in ops:
            role = streams.get(s,"work")
            assert role not in intervals and start <= a < b <= end
            if role in ("up","down"):
                assert name == ("sm_copy" if blocks != "0" else role)
            intervals[role] = (a,b)
        assert ("work" in intervals) == (work != "none")
        assert ("up" in intervals) == (direction in ("up","both"))
        assert ("down" in intervals) == (direction in ("down","both"))
        lengths = [(intervals.get(k,(0,0))[1]-intervals.get(k,(0,0))[0])/1000 for k in ("up","down","work")]
        span = (max(b for a,b in intervals.values())-min(a for a,b in intervals.values()))/1000
        origin = min(a for a,b in intervals.values())
        offsets = [(intervals[k][0]-origin)/1000 if k in intervals else "" for k in ("up","work")]
        writer.writerow([rep,direction,work,size,blocks,*lengths,span,max(0,round(sum(lengths)-span,3)),*offsets])
