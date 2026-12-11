#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <fstream>
#include <nvtx3/nvToolsExt.h>
#include <random>
#include <string>
#include <vector>
using namespace std;
#define C(x)                                                                   \
  do {                                                                         \
    auto status = (x);                                                         \
    if (status != cudaSuccess) {                                               \
      fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(status));             \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)
constexpr int big = 5 << 20, readback_bytes = 1 << 20, producer_us = 94;
using Clock = chrono::steady_clock;
__global__ void cp(uint4 *d, const uint4 *s, int n) {
  for (int i = threadIdx.x + blockIdx.x * blockDim.x; i < n;
       i += gridDim.x * blockDim.x)
    d[i] = s[i];
}
__global__ void producer(char *out, const char *in, unsigned long long ticks,
                         int id) {
  auto t = clock64();
  while (clock64() - t < ticks) {
  }
  out[0] = in[0] + id;
}
__global__ void arithmetic(float *out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float x = 1.0f + i;
  for (int step = 0; step < 100000; ++step)
    x = fmaf(x, 0.99999f, 0.00002f);
  out[i] = x;
}
int sm_count;
struct Slot {
  char *h, *r, *mh, *mr, *d, *o;
  cudaEvent_t uploaded, computed, returned;
};
Slot slots[2];
cudaStream_t H, K, D;
double ticks;
void init(int capacity) {
  C(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0));
  for (auto s : {&H, &K, &D})
    C(cudaStreamCreateWithFlags(s, cudaStreamNonBlocking));
  for (auto &s : slots) {
    for (auto p : {&s.h, &s.r})
      C(cudaHostAlloc(p, capacity, cudaHostAllocMapped));
    C(cudaHostGetDevicePointer(&s.mh, s.h, 0));
    C(cudaHostGetDevicePointer(&s.mr, s.r, 0));
    for (auto p : {&s.d, &s.o})
      C(cudaMalloc(p, capacity));
    for (auto e : {&s.uploaded, &s.computed, &s.returned})
      C(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
    memset(s.h, 37, capacity);
    C(cudaMemset(s.o, 93, capacity));
    C(cudaMemcpy(s.d, s.h, capacity, cudaMemcpyHostToDevice));
  }
  cudaEvent_t a, b;
  C(cudaEventCreate(&a));
  C(cudaEventCreate(&b));
  auto &s = slots[0];
  for (int i = 0; i < 2; ++i) {
    C(cudaEventRecord(a, K));
    producer<<<1, 1, 0, K>>>(s.o, s.d, 4000000, 0);
    C(cudaEventRecord(b, K));
    C(cudaEventSynchronize(b));
    float ms;
    C(cudaEventElapsedTime(&ms, a, b));
    ticks = 4000 / ms;
  }
  C(cudaEventDestroy(a));
  C(cudaEventDestroy(b));
  cp<<<128, 256, 0, H>>>((uint4 *)s.d, (uint4 *)s.mh, capacity / 16);
  cp<<<128, 256, 0, D>>>((uint4 *)s.mr, (uint4 *)s.o, capacity / 16);
  C(cudaDeviceSynchronize());
}
void transfer(Slot &s, bool up, int bytes, bool kernel, cudaStream_t stream) {
  if (kernel)
    cp<<<min(128, (bytes / 16 + 255) / 256), 256, 0, stream>>>(
        (uint4 *)(up ? s.d : s.mr), (uint4 *)(up ? s.mh : s.o), bytes / 16);
  else if (up)
    C(cudaMemcpyAsync(s.d, s.h, bytes, cudaMemcpyHostToDevice, stream));
  else
    C(cudaMemcpyAsync(s.r, s.o, bytes, cudaMemcpyDeviceToHost, stream));
}
struct Job {
  string phase, order, method;
  int h, d, us;
};
void enqueue_pipeline(const Job &j, cudaEvent_t base, cudaEvent_t *ends,
                      bool capture) {
  const int n = 256;
  const bool early = j.order == "read-first";
  auto stamp = [&](cudaEvent_t event, cudaStream_t stream) {
    if (capture)
      C(cudaEventRecordWithFlags(event, stream, cudaEventRecordExternal));
    else
      C(cudaEventRecord(event, stream));
  };
  stamp(base, H);
  auto upload = [&](int i) {
    auto &v = slots[i % 2];
    if (i >= 2)
      C(cudaStreamWaitEvent(H, v.computed));
    transfer(v, true, j.h, j.method == "kernel-H2D", H);
    C(cudaEventRecord(v.uploaded, H));
  };
  upload(0);
  for (int i = 0; i < n; ++i) {
    auto &v = slots[i % 2];
    C(cudaStreamWaitEvent(K, v.uploaded));
    if (i >= 2)
      C(cudaStreamWaitEvent(K, v.returned));
    producer<<<1, 1, 0, K>>>(v.o, v.d, j.us * ticks, i);
    if (j.method == "two-stage")
      producer<<<1, 1, 0, K>>>(v.o, v.o, j.us * ticks, 1);
    C(cudaEventRecord(v.computed, K));
    if (!early && i + 1 < n)
      upload(i + 1);
    C(cudaStreamWaitEvent(D, v.computed));
    transfer(v, false, j.d, j.method == "kernel-D2H", D);
    C(cudaEventRecord(v.returned, D));
    if (j.method.find("-lean") == string::npos || i == 0 || i >= n - 2)
      stamp(ends[i], D);
    if (early && i + 1 < n)
      upload(i + 1);
  }
}
// H and D are DMA operations. Each occurrence uses its own pinned buffer.
void transition_chain(const Job &job, int rep, cudaStream_t primary,
                      cudaStream_t secondary) {
  int uploads = 0, downloads = 0, kernels = 0;
  auto stream = primary;
  for (size_t i = 0; i < job.order.size(); ++i) {
    char op = job.order[i];
    if (i && (job.method.find("event") != string::npos ||
              job.method.find("cross") != string::npos)) {
      C(cudaEventRecord(slots[0].computed, stream));
      if (job.method.find("cross") != string::npos)
        stream = stream == primary ? secondary : primary;
      C(cudaStreamWaitEvent(stream, slots[0].computed));
    }
    if (op == 'H') {
      transfer(slots[uploads++], true, job.h, false, stream);
    } else if (op == 'D') {
      char *source = kernels ? slots[0].o : slots[1].o;
      C(cudaMemcpyAsync(slots[downloads++].r, source, job.d,
                        cudaMemcpyDeviceToHost, stream));
    } else {
      char *source = kernels ? slots[0].o : slots[uploads ? uploads - 1 : 0].d;
      producer<<<1, 1, 0, stream>>>(slots[0].o, source, job.us * ticks,
                                    kernels ? 1 : rep);
      ++kernels;
    }
  }
  if (stream != primary) {
    C(cudaEventRecord(slots[0].returned, stream));
    C(cudaStreamWaitEvent(primary, slots[0].returned));
  }
}
void run(Job j, int rep, ostream &out) {
  auto &s = slots[0];
  bool early = j.order == "read-first";
  int n = 1;
  float fill = 0, period = 0, drain = 0;
  string label = j.phase + " " + j.order + " " + j.method + " " +
                 to_string(j.h) + " " + to_string(j.d) + " " + to_string(j.us);
  cudaEvent_t ends[256], base;
  const bool graph_mode = j.method == "graph" || j.method == "graph-lean";
  cudaGraph_t graph{};
  cudaGraphExec_t exec{};
  auto primary = rep % 2 ? H : D, secondary = rep % 2 ? D : H;
  bool pair_graph = j.phase == "pair-matrix" && j.method.rfind("graph", 0) == 0;
  if (j.phase == "pair-matrix") {
    if (pair_graph) {
      C(cudaStreamBeginCapture(primary, cudaStreamCaptureModeThreadLocal));
      transition_chain(j, rep, primary, secondary);
      C(cudaStreamEndCapture(primary, &graph));
      C(cudaGraphInstantiateWithFlags(&exec, graph, 0));
      C(cudaGraphLaunch(exec, primary));
    } else
      transition_chain(j, rep, primary, secondary);
    C(cudaDeviceSynchronize());
  }
  if (j.phase == "pipeline") {
    for (auto &e : ends)
      C(cudaEventCreate(&e));
    C(cudaEventCreate(&base));
    if (graph_mode) {
      C(cudaStreamBeginCapture(H, cudaStreamCaptureModeThreadLocal));
      enqueue_pipeline(j, base, ends, true);
      cudaEvent_t joined;
      C(cudaEventCreateWithFlags(&joined, cudaEventDisableTiming));
      C(cudaEventRecord(joined, D));
      C(cudaStreamWaitEvent(H, joined));
      C(cudaStreamEndCapture(H, &graph));
      C(cudaEventDestroy(joined));
      C(cudaGraphInstantiateWithFlags(&exec, graph, 0));
      C(cudaGraphLaunch(exec, H));
      C(cudaStreamSynchronize(H));
    } else if (j.method == "direct" || j.method == "direct-lean") {
      enqueue_pipeline(j, base, ends, false);
      C(cudaDeviceSynchronize());
    }
  }
  C(cudaDeviceSynchronize());
  nvtxRangePushA(label.c_str());
  auto start = Clock::now();
  if (j.phase == "transitions" || j.phase == "pair-matrix") {
    if (pair_graph)
      C(cudaGraphLaunch(exec, primary));
    else
      transition_chain(j, rep, j.phase == "transitions" ? H : primary,
                       secondary);
  } else if (j.phase == "overlap-check") {
    if (j.order != "copy-only")
      arithmetic<<<sm_count * 2, 256, 0, K>>>((float *)slots[1].o);
    if (j.order != "compute-only")
      transfer(s, true, j.h, j.method == "kernel", H);
  } else if (j.phase == "handoff" || j.phase == "two-kernels" ||
             j.phase == "copy-chain") {
    const bool split = j.method == "cross-stream";
    const bool events = j.phase != "copy-chain" && j.method != "no-events";
    const auto compute_stream = split ? K : H, readback_stream = split ? D : H;
    transfer(s, true, j.h, j.method == "kernel-H" || j.method == "kernel-HD",
             H);
    if (events) {
      C(cudaEventRecord(s.uploaded, H));
      C(cudaStreamWaitEvent(compute_stream, s.uploaded));
    }
    producer<<<1, 1, 0, compute_stream>>>(s.o, s.d, j.us * ticks, rep);
    if (events) {
      C(cudaEventRecord(s.computed, compute_stream));
      C(cudaStreamWaitEvent(j.phase == "two-kernels" ? H : readback_stream,
                            s.computed));
    }
    if (j.phase != "handoff") {
      producer<<<1, 1, 0, H>>>(s.o, s.o, j.us * ticks, 1);
      if (events) {
        C(cudaEventRecord(s.returned, H));
        C(cudaStreamWaitEvent(readback_stream, s.returned));
      }
    }
    transfer(s, false, j.d, j.method == "kernel-D" || j.method == "kernel-HD",
             readback_stream);
  } else if (j.phase == "pipeline") {
    n = 256;
    if (graph_mode)
      C(cudaGraphLaunch(exec, H));
    else
      enqueue_pipeline(j, base, ends, false);
  }
  C(cudaDeviceSynchronize());
  auto end = Clock::now();
  nvtxRangePop();
  if (pair_graph) {
    C(cudaGraphExecDestroy(exec));
    C(cudaGraphDestroy(graph));
  }
  if (j.phase == "transitions" || j.phase == "pair-matrix") {
    int downloads = 0, kernels = 0;
    for (char op : j.order) {
      if (op == 'K')
        ++kernels;
      if (op == 'D' &&
          slots[downloads++].r[0] != (kernels ? 37 + rep + kernels - 1 : 93))
        exit(2);
    }
  }
  if (j.phase == "handoff" && s.r[0] != (char)(37 + rep))
    exit(2);
  if ((j.phase == "two-kernels" || j.phase == "copy-chain") &&
      s.r[0] != (char)(38 + rep))
    exit(2);
  if (j.phase == "pipeline") {
    C(cudaEventElapsedTime(&fill, base, ends[0]));
    C(cudaEventElapsedTime(&period, ends[0], ends[n - 2]));
    C(cudaEventElapsedTime(&drain, ends[n - 2], ends[n - 1]));
    period /= n - 2;
    if (graph_mode) {
      C(cudaGraphExecDestroy(exec));
      C(cudaGraphDestroy(graph));
    }
    for (auto e : ends)
      C(cudaEventDestroy(e));
    C(cudaEventDestroy(base));
    for (int i = n - 2; i < n; i++)
      if (slots[i % 2].r[0] != (char)(37 + i + (j.method == "two-stage")))
        exit(2);
  }
  out << rep << ',' << label << ','
      << chrono::duration<double, micro>(end - start).count() << ',' << n << ','
      << fill * 1000 << ',' << period * 1000 << ',' << drain * 1000 << endl;
}
int main(int argc, char **argv) {
  if (argc != 3)
    return 1;
  string phase = argv[1];
  vector<Job> jobs;
  if (phase == "copy-chain") {
    for (int bytes : {big / 32, big, big * 10})
      for (auto method : {"dma", "kernel-H", "kernel-D", "kernel-HD"})
        jobs.push_back(
            {phase, "serial", method, bytes, bytes / 5, producer_us});
    for (auto method : {"dma", "kernel"})
      for (auto order : {"copy-only", "concurrent"})
        jobs.push_back({"overlap-check", order, method, big, 0, 0});
    jobs.push_back({"overlap-check", "compute-only", "alone", big, 0, 0});
  } else if (phase == "worksize") {
    for (int factor = 1; factor <= 10; ++factor)
      jobs.push_back({"two-kernels", "serial", "no-events", big * factor,
                      readback_bytes * factor, producer_us * factor});
  } else if (phase == "pair-matrix") {
    for (auto seq : {"HHKKDD", "HH", "HK", "KK", "KD", "DD", "HD", "DH"})
      for (auto method : {"direct-plain", "direct-event", "direct-cross",
                          "graph-plain", "graph-event", "graph-cross"})
        jobs.push_back({phase, seq, method, big, readback_bytes, producer_us});
  } else if (phase == "transitions") {
    for (auto sequence : {"HHKKDD", "HH", "HK", "KK", "KD", "DD", "HD", "DH"})
      jobs.push_back(
          {phase, sequence, "one-stream", big, readback_bytes, producer_us});
  } else if (phase == "scale" || phase == "scale-trace") {
    for (int factor : {1, 10}) {
      jobs.push_back({"two-kernels", "serial", "no-events", big * factor,
                      readback_bytes * factor, producer_us * factor});
      for (auto order : {"read-first", "upload-first"})
        jobs.push_back({"pipeline", order, "two-stage", big * factor,
                        readback_bytes * factor, producer_us * factor});
    }
  } else if (phase == "handoff" || phase == "two-kernels") {
    for (auto method : {"no-events", "same-stream", "cross-stream"})
      jobs.push_back(
          {phase, "serial", method, big, readback_bytes, producer_us});
  } else if (phase == "graphs" || phase == "graphs-lean") {
    for (auto order : {"read-first", "upload-first"})
      for (string method : {"direct", "graph"})
        jobs.push_back({"pipeline", order,
                        phase == "graphs-lean" ? method + "-lean" : method, big,
                        readback_bytes, producer_us});
  } else
    return 1;
  init(phase == "copy-chain" || phase == "worksize" || phase == "scale" ||
               phase == "scale-trace"
           ? 10 * big
           : big);
  if (phase == "copy-chain") {
    arithmetic<<<sm_count * 2, 256, 0, K>>>((float *)slots[1].o);
    C(cudaDeviceSynchronize());
  }
  ofstream out(argv[2]);
  out.exceptions(ios::badbit | ios::failbit);
  out << "rep,condition,wall_us,n,fill_us,period_us,drain_us\n";
  mt19937 rng(17023);
  for (int r = 1; r <= (phase.find("trace") != string::npos ? 1 : 5); r++) {
    shuffle(jobs.begin(), jobs.end(), rng);
    for (auto j : jobs)
      run(j, r, out);
  }
}
