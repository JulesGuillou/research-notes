# SM copy bandwidth and contention

[Technical report](generated/report.pdf) · [Nsight Systems captures](traces) · [Per-trial data and hardware counters](data)

A single RTX 5090 moves data between mapped pinned host buffers and device memory. The standalone sweep covers DMA and eight SM grid sizes, both directions, duplex traffic and three payload sizes. Concurrent trials combine a 16 MiB upload or readback with register FP32 arithmetic, a streaming vector scale or a short-inner-dimension cuBLAS SGEMM.

## Reproduce

Use x64 Visual Studio developer PowerShell with CUDA 13.4, cuBLAS, Nsight Systems and Nsight Compute on PATH. The GPU binaries and intermediate databases below go into the temporary directory. Run from this study directory.

~~~powershell
$exe = "$env:TEMP/sm-study.exe"
nvcc -arch=sm_120 -O3 -std=c++17 src/probe.cu -lcublas -o $exe
& $exe data/repeat-wall.csv
& $exe data/repeat-copy-first-wall.csv --copy-first
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none -o traces/repeat-work-first $exe "$env:TEMP/profile-work.csv"
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none -o traces/repeat-copy-first $exe "$env:TEMP/profile-copy.csv" --copy-first
nsys export --type sqlite -o "$env:TEMP/repeat-work.sqlite" traces/repeat-work-first.nsys-rep
nsys export --type sqlite -o "$env:TEMP/repeat-copy.sqlite" traces/repeat-copy-first.nsys-rep
python src/extract.py "$env:TEMP/repeat-work.sqlite" data/repeat-gpu.csv
python src/extract.py "$env:TEMP/repeat-copy.sqlite" data/repeat-copy-first-gpu.csv
ncu --csv --page raw --metrics sm__warps_active.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed --log-file data/repeat-counters.csv $exe --counters
~~~

If PowerShell splits the comma-separated metric list in your environment, enclose it in single quotes. Each main run contains seven shuffled rounds of 114 conditions. Copy-only validation checks every byte at the largest size for both DMA and each SM launch geometry. Unprofiled wall times and GPU activity times come from separate runs. Each counters launch is a separate standalone measurement. The first eight SM-copy counter rows correspond to uploads, the next eight to readbacks, both in increasing grid order.

## Data and figures

- [GPU activities, workload submitted first](data/gpu.csv) and [copy submitted first](data/copy-first-gpu.csv) give operation durations, the full GPU span, and the intersection of activity intervals in microseconds. A block count of zero selects DMA for rows with a copy. Duplex size is bytes **per direction**.
- [Unprofiled work-first](data/wall.csv) and [copy-first](data/copy-first-wall.csv) runs give wall time through synchronization. The trace archives are [work-first](traces/measure.nsys-rep) and [copy-first](traces/copy-first.nsys-rep).
- [Device and kernel attributes](data/device.txt) and [Nsight Compute counters](data/counters-elapsed.csv) provide the launch limits and measured utilization metrics.
- To rebuild the figures from the recorded files, run the following with Matplotlib and Tectonic installed. The tables and discussion refer to the recorded measurements.

~~~powershell
python src/plots.py
Push-Location latex
tectonic --outdir ../generated report.tex
Pop-Location
~~~

## Graph launch control for the GEMM timeline

For the work-first GEMM plus 16 MiB upload, the probe checks that each captured graph has two nodes and two roots. It warms each executable graph and randomizes 15 trials of direct and replayed DMA and 16-block SM copy. The GPU and API timing offsets in [graph-timing.csv](data/graph-timing.csv) come from the original capture and the [graph control](traces/launch-check.nsys-rep). On replay the API timestamps refer to the single graph launch. [Unprofiled wall times](data/graph-wall.csv) are separate.

~~~powershell
& $exe data/repeat-graph-wall.csv --graph-check
nsys profile --cuda-graph-trace=node --trace=cuda,nvtx --sample=none --cpuctxsw=none -o traces/repeat-graph $exe "$env:TEMP/graph-profile.csv" --graph-check
nsys export --type sqlite -o "$env:TEMP/repeat-graph.sqlite" traces/repeat-graph.nsys-rep
python src/graph_check.py "$env:TEMP/repeat-work.sqlite" "$env:TEMP/repeat-graph.sqlite" data/repeat-graph-timing.csv
~~~

## Streaming residency control

Rebuild the probe, then run the following. The streaming grid changes while the payload, block dimensions and 16-block SM upload stay fixed. The [GPU intervals and host launch timestamps](data/residency.csv) come from [the retained capture](traces/residency.nsys-rep).

~~~powershell
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none -o traces/repeat-residency $exe --residency
nsys export --type sqlite -o "$env:TEMP/repeat-residency.sqlite" traces/repeat-residency.nsys-rep
python src/residency.py "$env:TEMP/repeat-residency.sqlite"
python src/plots.py
~~~

## 5 MiB comparison

Append a final --5mib argument to the direct, --copy-first, and --graph-check invocations above for unprofiled and traced runs. This substitutes 5 MiB for the 16 MiB payload while retaining the other sweep sizes, workloads and block counts. Use src/extract.py with the two Systems exports to generate data/5mib-work-gpu.csv and data/5mib-copy-gpu.csv. For src/graph_check.py use the 5 MiB work-first and graph databases, output data/5mib-graph-timing.csv, and append 5242880 as its final argument.
