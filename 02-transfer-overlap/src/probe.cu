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
// A working set larger than L2 keeps the independent reference traffic in DRAM.
float4 *stream_src, *stream_dst;
int stream_count, stream_blocks;
__global__ void streaming_producer(float4 *dst, const float4 *src, int count,
                                   char *out, const char *in) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  for (int i = tid; i < count; i += gridDim.x * blockDim.x) {
    auto x = src[i];
    dst[i] = make_float4(2 * x.x, 2 * x.y, 2 * x.z, 2 * x.w);
  }
  if (tid == 0)
    out[0] = in[0] + 1;
}
struct Slot {
  char *h, *r, *mh, *mr, *d, *o;
  cudaEvent_t uploaded, computed, returned;
};
vector<Slot> slots(3);
cudaStream_t H, K, D;
double ticks;
void init(int capacity) {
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
  bool heavy = false;
};
void launch_producer(Slot &s, const Job &j) {
  if (j.heavy)
    streaming_producer<<<stream_blocks, 256, 0, K>>>(stream_dst, stream_src,
                                                     stream_count, s.o, s.d);
  else
    producer<<<1, 1, 0, K>>>(s.o, s.d, j.us * ticks, 1);
}
void enqueue_pipeline(const Job &j, cudaEvent_t base, cudaEvent_t *ends) {
  const int n = 256;
  const bool early = j.order == "read-first";
  const int depth = static_cast<int>(slots.size());
  C(cudaEventRecord(base, H));
  auto upload = [&](int i) {
    auto &v = slots[i % depth];
    if (i >= depth) {
      C(cudaEventSynchronize(ends[i - depth]));
      if (v.r[0] != static_cast<char>(i - depth + 1))
        exit(2);
    }
    v.h[0] = static_cast<char>(i);
    transfer(v, true, j.h, j.method == "kernel-H2D", H);
    C(cudaEventRecord(v.uploaded, H));
  };
  upload(0);
  for (int i = 0; i < n; ++i) {
    auto &v = slots[i % depth];
    C(cudaStreamWaitEvent(K, v.uploaded));
    launch_producer(v, j);
    C(cudaEventRecord(v.computed, K));
    if (!early && i + 1 < n)
      upload(i + 1);
    C(cudaStreamWaitEvent(D, v.computed));
    transfer(v, false, j.d, j.method == "kernel-D2H", D);

    C(cudaEventRecord(ends[i], D));
    if (early && i + 1 < n)
      upload(i + 1);
  }
}
void run(Job j, int rep, ostream &out) {
  auto &s = slots[0];
  bool early = j.order == "read-first";
  int n = 1;
  float fill = 0, period = 0, drain = 0;
  string label = j.phase + " " + j.order + " " + j.method + " " +
                 to_string(j.h) + " " + to_string(j.d) + " " + to_string(j.us);
  if (j.heavy)
    label += " streaming";
  cudaEvent_t ends[256], base;
  if (j.phase == "pipeline") {
    for (auto &e : ends)
      C(cudaEventCreate(&e));
    C(cudaEventCreate(&base));
  }
  C(cudaDeviceSynchronize());
  nvtxRangePushA(label.c_str());
  auto start = Clock::now();
  if (j.phase == "solo")
    launch_producer(s, j);
  else if (j.phase == "copy") {
    n = j.order == "batch" ? 64 : 1;
    for (int i = 0; i < n; ++i)
      transfer(s, j.h > 0, max(j.h, j.d), j.method == "kernel", H);
  } else if (j.phase == "ready") {
    if (j.order == "down-first")
      transfer(s, false, j.d, false, D);
    transfer(slots[1], true, j.h, false, H);
    if (j.order != "down-first")
      transfer(s, false, j.d, false, j.order == "serial" ? H : D);
  } else if (j.phase == "pipeline") {
    n = 256;
    enqueue_pipeline(j, base, ends);
  } else {
    producer<<<1, 1, 0, K>>>(s.o, s.d, j.us * ticks, 1);
    auto ds = j.phase == "event" ? D : K;
    if (ds == D) {
      C(cudaEventRecord(s.computed, K));
      C(cudaStreamWaitEvent(D, s.computed));
    }
    if (early)
      transfer(s, false, j.d, false, ds);
    transfer(slots[1], true, j.h, false, H);
    if (!early && j.order != "control")
      transfer(s, false, j.d, false, ds);
  }
  C(cudaDeviceSynchronize());
  auto end = Clock::now();
  nvtxRangePop();
  if (j.phase == "pipeline") {
    C(cudaEventElapsedTime(&fill, base, ends[0]));
    C(cudaEventElapsedTime(&period, ends[0], ends[n - 2]));
    C(cudaEventElapsedTime(&drain, ends[n - 2], ends[n - 1]));
    period /= n - 2;
    for (auto e : ends)
      C(cudaEventDestroy(e));
    C(cudaEventDestroy(base));
    const int depth = static_cast<int>(slots.size());
    for (int i = n - depth; i < n; i++)
      if (slots[i % depth].r[0] != static_cast<char>(i + 1))
        exit(2);
  }
  if (j.phase == "copy") {
    vector<char> v(max(j.h, j.d));
    C(cudaMemcpy(v.data(), j.h ? s.d : s.o, v.size(), cudaMemcpyDeviceToHost));
    if (memcmp(v.data(), j.h ? s.h : s.r, v.size()))
      exit(2);
  }
  out << rep << ',' << label << ','
      << chrono::duration<double, micro>(end - start).count() << ',' << n << ','
      << fill * 1000 << ',' << period * 1000 << ',' << drain * 1000 << endl;
}
int main(int argc, char **argv) {
  if (argc >= 4 && string(argv[argc - 1]) == "--three-slots") {
    slots.resize(3);
    --argc;
  }
  bool large = argc == 4 && string(argv[3]) == "--large";
  if (argc != 3 && !large)
    return 1;
  string phase = argv[1];
  vector<Job> jobs;
  if (phase == "copy") {
    for (int k : {4, 16, 64, 160, 256, 1024, 5120})
      for (bool up : {false, true})
        for (auto m : {"dma", "kernel"})
          for (auto o : {"single", "batch"})
            jobs.push_back(
                {phase, o, m, up ? k * 1024 : 0, up ? 0 : k * 1024, 0});
  } else if (phase == "compare" || phase == "compare-trace" ||
             phase == "counters") {
    for (bool heavy : {false, true}) {
      jobs.push_back(
          {"solo", "alone", "none", big, readback_bytes, producer_us, heavy});
      if (phase != "counters")
        for (auto method : {"dma", "kernel-H2D", "kernel-D2H"})
          for (auto order : {"read-first", "upload-first"})
            jobs.push_back({"pipeline", order, method, big, readback_bytes,
                            producer_us, heavy});
    }
  } else if (phase == "pipeline" || phase == "pipe-trace") {
    for (auto method : {"dma", "kernel-H2D", "kernel-D2H"})
      for (auto order : {"read-first", "upload-first"})
        jobs.push_back(
            {"pipeline", order, method, big, readback_bytes, producer_us});
  } else if (phase == "test" || phase == "trace") {
    for (auto o : {"serial", "down-first", "up-first"})
      jobs.push_back({"ready", o, "dma", big, big, 0});
    for (int us : {0, producer_us})
      for (auto p : {"order", "event"})
        for (auto o : {"control", "read-first", "upload-first"})
          jobs.push_back({p, o, "dma", big, readback_bytes, us});
  } else
    return 1;
  if (large && phase == "copy")
    return 1;
  if (large) {
    for (auto &job : jobs) {
      job.h *= 10;
      job.d *= 10;
      job.us *= 10;
    }
  }
  init(large ? 10 * big : big);
  if (phase == "compare" || phase == "compare-trace" || phase == "counters") {
    int sms;
    C(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    stream_blocks = sms * 16;
    int bytes = (large ? 704 : 72) * (1 << 20);
    stream_count = bytes / sizeof(float4);
    C(cudaMalloc(&stream_src, bytes));
    C(cudaMalloc(&stream_dst, bytes));
    C(cudaMemset(stream_src, 0x3f, bytes));
    C(cudaDeviceSynchronize());
    auto &s = slots[0];
    streaming_producer<<<stream_blocks, 256, 0, K>>>(stream_dst, stream_src,
                                                     stream_count, s.o, s.d);
    C(cudaDeviceSynchronize());
    float expected, actual;
    C(cudaMemcpy(&expected, stream_src, 4, cudaMemcpyDeviceToHost));
    C(cudaMemcpy(&actual, stream_dst + stream_count - 1, 4,
                 cudaMemcpyDeviceToHost));
    if (actual != 2 * expected)
      return 3;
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
