"""Extract launch and execution times for the fixed-byte streaming grid sweep."""
import csv
from pathlib import Path
import sqlite3
import sys
from collections import Counter

root = Path(__file__).resolve().parents[1]
db = sqlite3.connect(Path(sys.argv[1]).resolve().as_uri() + "?mode=ro", uri=True)
counts = Counter()
with (root/"data/residency.csv").open("w", newline="") as out:
    writer = csv.writer(out)
    writer.writerow("rep,mode,grid_blocks_per_sm,stream_us,copy_us,copy_start_minus_stream_start_us,copy_start_minus_api_return_us,overlap_us,span_us".split(","))
    for begin,end,label in db.execute("SELECT start,end,text FROM NVTX_EVENTS WHERE text LIKE 'residency %' ORDER BY start"):
        _, rep, mode, n = label.split()
        ops = db.execute("""
            SELECT k.start,k.end,k.correlationId,s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k
            JOIN StringIds s ON k.shortName=s.id WHERE k.start BETWEEN ? AND ?
            UNION ALL SELECT start,end,correlationId,'dma' FROM CUPTI_ACTIVITY_KIND_MEMCPY
            WHERE start BETWEEN ? AND ?""", (begin,end,begin,end)).fetchall()
        (a,b,_,_), = [op for op in ops if op[3]=="stream_scale"]
        counts[n,mode] += 1
        if mode=="solo":
            assert len(ops)==1
            writer.writerow([rep,mode,n,(b-a)/1000,"","","","",(b-a)/1000])
            continue
        assert len(ops)==2
        (c,d,corr,name), = [op for op in ops if op[3]!="stream_scale"]
        assert name==("dma" if mode=="dma" else "sm_copy")
        (ret,), = db.execute("SELECT end FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE correlationId=? AND start BETWEEN ? AND ?",(corr,begin,end))
        times = [b-a,d-c,c-a,c-ret,max(0,min(b,d)-max(a,c)),max(b,d)-min(a,c)]
        writer.writerow([rep,mode,n,*[t/1000 for t in times]])
assert len(counts)==28 and set(counts.values())=={15}
