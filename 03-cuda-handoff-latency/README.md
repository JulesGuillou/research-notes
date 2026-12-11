# GPU handoff latency between copies and kernels

[Report](generated/report.pdf) · [Per-trial GPU gaps and execution stream IDs](data/stream-gaps.csv)

One-stream ordering, redundant same-stream event waits and cross-stream event waits are compared under direct submission and replay of the same captured workload. The latency measure runs from one GPU activity ending to the next starting. All results are local to the tested RTX 5090 WDDM configuration.

## Reproduce the stream and graph comparison

Run from this directory in an x64 Visual Studio developer PowerShell with CUDA 13.4 and Nsight Systems on PATH:

```powershell
nvcc -arch=sm_120 -O2 -std=c++17 src/probe.cu -o "$env:TEMP/latency.exe"
& "$env:TEMP/latency.exe" pair-matrix data/repeat-pair-matrix.csv
nsys profile --cuda-graph-trace=node --trace=cuda,nvtx,wddm --sample=none --cpuctxsw=none -o traces/repeat-pair-matrix "$env:TEMP/latency.exe" pair-matrix "$env:TEMP/profile-matrix.csv"
nsys export --type sqlite -o "$env:TEMP/ol-matrix.sqlite" traces/pair-matrix.nsys-rep
python src/stream_gaps.py "$env:TEMP/ol-matrix.sqlite"
Push-Location latex
tectonic --outdir ../generated report.tex
Pop-Location
```

The report also includes a ten-size sweep of the direct, single-stream chain. Earlier controls and pipeline measurements are documented below.

## Graph replay comparison

Run the probe with phases `graphs` and `graphs-lean` for direct versus warm CUDA Graph replay. Both capture orders represent an entire 256-batch pipeline. The lean phase keeps output timing events only at batches 0, 254 and 255. Capture and instantiation are outside timing. Direct and replay trials each warm up once. To regenerate the same-batch GPU gap measurements from the two recorded captures:

```powershell
foreach ($p in 'graphs','graphs-lean') {
    nsys export --type sqlite -o "$env:TEMP/ol-$p.sqlite" "traces/$p.nsys-rep"
}
python src/graph_gaps.py "$env:TEMP/ol-graphs.sqlite" "$env:TEMP/ol-graphs-lean.sqlite"
```

For fresh captures, add `--cuda-graph-trace=node` to the profile command and run all five repetitions of each phase. Raw unprofiled periods and per-trial gap medians are in data/graphs.csv, data/graphs-lean.csv and data/graph-gaps.csv.

## Event handoff control

The `handoff` phase runs a single batch with three variants: one stream with no events between stages, one stream with redundant record/wait pairs, and three streams with required record/wait pairs. The copy and producer sizes are identical. Use the same Nsight profile command as for the other phases, substituting `handoff`. The timing-disabled dependency events are separate from profiler timestamps. See data/handoff-gaps.csv for GPU gaps and the lead time of each downstream API return relative to the preceding GPU activity's end.

## Kernel-to-kernel handoff

The `two-kernels` phase adds a dependent kernel before readback and verifies its increment. For GPU end-to-start gaps, export traces/two-kernels.nsys-rep to SQLite and run:

```powershell
nsys export --type sqlite -o "$env:TEMP/ol-two.sqlite" traces/two-kernels.nsys-rep
python src/kernel_gaps.py "$env:TEMP/ol-two.sqlite" data/two-kernel-gaps.csv
```

data/two-kernels.csv holds the separate unprofiled wall times. The per-trial gap CSV includes both kernel durations and how far in advance the CPU finished submitting the second kernel.

## Scaling work per batch

Run the `scale` phase for five shuffled repetitions at both sizes. It compares a one-stream chain without handoff events and both submission orders of a three-stream pipeline with two dependent kernels on the compute stream. Exact payloads and producer targets are in the condition labels. The throughput numerator is uploaded bytes per batch (decimal GB/s). Reproduce the trace analysis with:

```powershell
nsys export --type sqlite -o "$env:TEMP/ol-scale.sqlite" traces/scale.nsys-rep
python src/scale_gaps.py "$env:TEMP/ol-scale.sqlite"
```

The retained capture used the full `scale` phase, five repetitions per condition. See data/scale.csv for unprofiled timings and data/scale-gaps.csv for GPU intervals.

## Adjacent operation pairs

Run `transitions` for the one-stream HHKKDD chain plus isolated HH, HK, KK, KD, DD, HD and DH pairs. H uploads 5 MiB, K launches one producer, and D reads back 1 MiB. There are no explicit handoff events; synchronization follows the last operation. To reproduce the GPU gaps and plot:

```powershell
nsys export --type sqlite -o "$env:TEMP/ol-transitions.sqlite" traces/transitions.nsys-rep
python src/transition_gaps.py "$env:TEMP/ol-transitions.sqlite"
```

Per-trial GPU activity durations, gaps and downstream CPU API lead times are in data/transition-gaps.csv; data/transitions.csv contains the unprofiled measurements.

## Report work-size curves

Section 2 uses five shuffled repetitions at each integer factor from 1 through 10. The per-trial GPU intervals are in [worksize-gaps.csv](data/worksize-gaps.csv). To repeat the sweep with the executable built above and rebuild the figures and report:

~~~powershell
nsys profile --trace=cuda,nvtx,wddm --sample=none --cpuctxsw=none -o traces/repeat-worksize "$env:TEMP/latency.exe" worksize "$env:TEMP/profile-worksize.csv"
nsys export --type sqlite -o "$env:TEMP/repeat-worksize.sqlite" traces/repeat-worksize.nsys-rep
python src/scale_gaps.py "$env:TEMP/repeat-worksize.sqlite" --worksize
python src/plot_worksize.py
Push-Location latex
tectonic --outdir ../generated report.tex
Pop-Location
~~~

## Copy kernels and independent compute

The single-stream chain compares DMA, kernel upload, kernel readback and kernel copies both ways. The independent-compute control uses separate buffers and nonblocking streams. Rebuild the probe as above, then run:

~~~powershell
& "$env:TEMP/latency.exe" copy-chain data/repeat-copy-chain-wall.csv
nsys profile --trace=cuda,nvtx,wddm --sample=none --cpuctxsw=none -o traces/repeat-copy-chain "$env:TEMP/latency.exe" copy-chain "$env:TEMP/profile-copy-chain.csv"
nsys export --type sqlite -o "$env:TEMP/repeat-copy-chain.sqlite" traces/repeat-copy-chain.nsys-rep
python src/copy_gaps.py "$env:TEMP/repeat-copy-chain.sqlite"
python src/plot_copy_chain.py
~~~

[Unprofiled wall times](data/copy-chain-wall.csv) · [GPU chain intervals](data/copy-chain-gpu.csv) · [Independent arithmetic and upload intervals](data/copy-overlap-gpu.csv)
