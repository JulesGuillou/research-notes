# Research notes

Standalone experiments with reproducible benchmarks and PDF reports.

## 01 · Pinned host allocation and GPU latency

How does allocating pinned host memory on Windows affect the next unrelated CUDA kernel? The experiment compares allocation sizes on an RTX 5090 and tests a warm-up for measuring kernel performance.

[Read the PDF report](01-cuda-pinned-allocation/generated/report.pdf) · [Reproduce the experiment](01-cuda-pinned-allocation/README.md)

## 02 · Transfer overlap under Windows WDDM

A readback waiting for a producer can delay an independent upload. The three-slot pipeline compares two DMA submission orders and measures throughput when an SM copy kernel handles the upload or readback.

[Read the PDF report](02-transfer-overlap/generated/report.pdf) · [Reproduce the experiment](02-transfer-overlap/README.md)

## 03 · GPU handoff latency between copies and kernels

GPU end-to-start gaps for DMA and compute operations under same-stream ordering, cross-stream event waits and CUDA Graph replay.

[Read the PDF report](03-cuda-handoff-latency/generated/report.pdf) · [Reproduce the experiment](03-cuda-handoff-latency/README.md)

## 04 · SM copy bandwidth and contention

How many copy warps does host PCIe need, and what happens to concurrent FP32 arithmetic, streaming memory traffic and GEMM?

[Read the PDF report](04-sm-copy/generated/report.pdf) · [Reproduce the experiment](04-sm-copy/README.md)
