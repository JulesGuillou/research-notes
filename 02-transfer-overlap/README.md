# Transfer overlap in a three-stream CUDA pipeline

[Technical report](generated/report.pdf) · [Unprofiled trials](data/streaming.csv) · [Period and kernel-duration summary](data/streaming-summary.csv) · [Standalone streaming counters](data/streaming-counters.csv)

The measured pipeline uses three reusable pinned host and device slots, three nonblocking CUDA streams, and 256 batches of 50 MiB up and 10 MiB down. The CPU waits for the previous readback before reusing its slot and checks every output tag. The comparison crosses two submission orders, three transfer methods and two producers. The one-thread clock loop targets 940 µs. The bandwidth stress reference reads and writes 704 MiB each per launch and verifies a scaled element at warm-up.

## Reproduce the report

Run from this directory in a Visual Studio x64 developer PowerShell with CUDA 13.4, Nsight Systems, Nsight Compute, Matplotlib and Tectonic available.

~~~powershell
$exe = "$env:TEMP/pipe-ref.exe"
nvcc -arch=sm_120 -O3 -std=c++17 src/probe.cu -o $exe
& $exe compare data/streaming.csv --large
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none -o traces/repeat-streaming $exe compare-trace "$env:TEMP/compare-wall.csv" --large
nsys export --type sqlite -o "$env:TEMP/pipe-compare.sqlite" traces/repeat-streaming.nsys-rep
python src/three_slot.py "$env:TEMP/pipe-compare.sqlite"
ncu --kernel-name streaming_producer --launch-skip 1 --launch-count 1 --csv --page raw --metrics 'sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed' --log-file data/repeat-counters.csv $exe counters "$env:TEMP/counters-wall.csv" --large
Push-Location latex
tectonic --outdir ../generated report.tex
Pop-Location
~~~

To regenerate the figures from the recorded measurements, export [the pipeline capture](traces/streaming.nsys-rep) to SQLite and pass its path to `src/three_slot.py`. The analyzer checks that each slot's next upload was submitted after its previous readback finished in all 12 pipeline configurations.

Timing columns separate five unprofiled period measurements from a representative trace. Within a pipeline trace the kernel duration is the median across 256 batches. Solo rows give a single traced kernel duration. Separate Nsight Compute counters describe the standalone streaming reference.
