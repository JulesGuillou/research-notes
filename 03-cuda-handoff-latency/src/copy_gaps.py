"""Extract GPU intervals for the serial chain and independent-compute control."""
import csv
import sqlite3
import sys
from pathlib import Path

data = Path(__file__).resolve().parents[1] / "data"
db = sqlite3.connect(Path(sys.argv[1]).resolve().as_uri() + "?mode=ro", uri=True)
activity = """
SELECT start,end,'dma' FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE start BETWEEN ? AND ?
UNION ALL
SELECT k.start,k.end,s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k
JOIN StringIds s ON s.id=k.shortName WHERE k.start BETWEEN ? AND ?
ORDER BY 1
"""
with (data / "copy-chain-gpu.csv").open("w", newline="") as cf, (
    data / "copy-overlap-gpu.csv"
).open("w", newline="") as of:
    chain, overlap = csv.writer(cf), csv.writer(of)
    chain.writerow("method h_bytes h_us hk_us k1_us kk_us k2_us kd_us d_us span_us".split())
    overlap.writerow("order method compute_us copy_us overlap_us span_us".split())
    for start, end, label in db.execute(
        "SELECT start,end,text FROM NVTX_EVENTS WHERE text LIKE 'copy-chain %' "
        "OR text LIKE 'overlap-check %' ORDER BY start"
    ):
        phase, order, method, size, _, _ = label.split()
        ops = db.execute(activity, (start, end, start, end)).fetchall()
        span = (max(b for a,b,n in ops) - ops[0][0]) / 1000
        if phase == "copy-chain":
            assert len(ops) == 4 and [n for a,b,n in ops[1:3]] == ["producer"] * 2
            boundaries = [t for a,b,n in ops for t in (a,b)]
            chain.writerow([method, size, *[(b-a)/1000 for a,b in zip(boundaries,boundaries[1:])], span])
        else:
            assert len(ops) == (2 if order == "concurrent" else 1)
            compute = sum(b-a for a,b,n in ops if n == "arithmetic") / 1000
            copy = sum(b-a for a,b,n in ops if n != "arithmetic") / 1000
            overlap.writerow([order, method, compute, copy, max(0, round(compute+copy-span, 3)), span])
