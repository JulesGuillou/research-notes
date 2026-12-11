# Research notes

Standalone experiments with reproducible benchmarks and PDF reports.

## 01 · Pinned host allocation and GPU latency

How does allocating pinned host memory on Windows affect the next unrelated CUDA kernel? The experiment compares allocation sizes on an RTX 5090 and tests a warm-up for measuring kernel performance.

[Read the PDF report](01-cuda-pinned-allocation/generated/report.pdf) · [Reproduce the experiment](01-cuda-pinned-allocation/README.md)
