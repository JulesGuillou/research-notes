"""Compare the host upload launch and both GPU activities on one timestamp axis."""
import csv
from pathlib import Path
import sqlite3
import sys

payload = int(sys.argv[4]) if len(sys.argv)>4 else 16<<20
fields = ["gpu_start_lag_us", "api_entry_from_gemm_start_us", "api_return_from_gemm_start_us",
          "api_return_to_upload_us", "overlap_us", "span_us"]
with Path(sys.argv[3]).open("w", newline="") as out:
    writer = csv.writer(out)
    writer.writerow(["capture","rep","mode","blocks",*fields])
    for capture, path, pattern in [("original",sys.argv[1],f"trial % up gemm {payload} %"),
                                   ("control",sys.argv[2],"launch-check %")]:
        db = sqlite3.connect(Path(path).resolve().as_uri()+"?mode=ro", uri=True)
        for a,b,label in db.execute("SELECT start,end,text FROM NVTX_EVENTS WHERE text LIKE ? ORDER BY start",(pattern,)):
            tokens = label.split()
            rep, blocks = int(tokens[1]), int(tokens[-1])
            if blocks not in (0,16):
                continue
            mode = "direct" if capture=="original" else tokens[2]
            ops = db.execute("""
                SELECT k.start,k.end,k.correlationId,s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k
                JOIN StringIds s ON k.shortName=s.id WHERE k.start BETWEEN ? AND ?
                UNION ALL SELECT start,end,correlationId,'dma' FROM CUPTI_ACTIVITY_KIND_MEMCPY
                WHERE start BETWEEN ? AND ?""",(a,b,a,b)).fetchall()
            assert len(ops)==2
            (g,h,_,_), = [op for op in ops if op[3] not in ("sm_copy","dma")]
            (u,v,c,_), = [op for op in ops if op[3] in ("sm_copy","dma")]
            (entry,ret), = db.execute("SELECT start,end FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE correlationId=? AND start BETWEEN ? AND ?",(c,a,b))
            ns = [u-g,entry-g,ret-g,u-ret,max(0,min(h,v)-max(g,u)),max(h,v)-min(g,u)]
            writer.writerow([capture,rep,mode,blocks,*[n/1000 for n in ns]])
