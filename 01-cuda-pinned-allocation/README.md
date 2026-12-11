# Pinned allocation and first GPU completion

[Technical report](generated/report.pdf) · [Trial data](data/sweep.csv) · [Median and range](data/sweep-summary.csv)

The CPU allocates pinned host blocks sequentially. Once the final call returns, a single CUDA thread writes four bytes to separate device memory. The synthetic sweep measures 1, 4 and 8 GiB totals, each with several chunk sizes and a single-allocation condition.

## Reproduce

From the experiment directory in an x64 Visual Studio developer PowerShell with CUDA 13.4:

```powershell
nvcc -arch=sm_120 -O2 -std=c++17 src/probe.cu -o "$env:TEMP/pinsweep.exe"
& "$env:TEMP/pinsweep.exe" sweep data/repeat-sweep.csv
```

The sweep runs five shuffled repetitions (seed 17023) per condition. A row is written after synchronization, result verification and cleanup. All host elapsed times are milliseconds.

## Representative 4 GiB capture

Use Nsight Systems with Performance Log Users enabled. The recorded files are in traces/sweep.*. To repeat:

```powershell
nsys profile --trace=cuda,nvtx,wddm --wddm-additional-events=true --wddm-memory-trace=false --sample=none --cpuctxsw=none -o traces/repeat-sweep "$env:TEMP/pinsweep.exe" trace traces/repeat-sweep.csv
```

## Rebuild figures and report

Export the recorded capture to SQLite and use Python with Matplotlib and NumPy. The plotting script reads data/sweep.csv and writes the summary and vector figures. The checked-in figures also allow rebuilding the PDF directly.

```powershell
nsys export --type sqlite -o "$env:TEMP/pinsweep.sqlite" traces/sweep.nsys-rep
python src/plot_results.py "$env:TEMP/pinsweep.sqlite"
Push-Location latex
tectonic --outdir ../generated report.tex
Pop-Location
```

See [the synchronization trials](data/sync.csv) for the measurements behind Table 1.

## Isolate kernel benchmarking from allocation

Run `pinsweep.exe sync data/repeat-sync.csv` with the executable built above. The phase compares immediate launch, bare device synchronization and a four-byte device memset followed by device synchronization after one 4 GiB allocation. A no-allocation control provides a reference. Five repetitions per condition record setup cost separately in prep_ms. Use the same preparation for all implementations being compared, outside the timed interval when measuring warmed performance.
