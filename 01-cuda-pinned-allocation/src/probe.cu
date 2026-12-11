#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>

#include <cuda_runtime.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <nvtx3/nvToolsExt.h>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;
using Size = size_t;
const Size MiB = 1024 * 1024;
template <class F> double ms(F f) {
  auto t = Clock::now();
  f();
  return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}
void check(cudaError_t e, const char *name) {
  if (e != cudaSuccess)
    throw std::runtime_error(std::string(name) + " " + cudaGetErrorString(e));
}
#define CK(x) check((x), #x)
__global__ void set_value(unsigned *dst) {
  if (threadIdx.x == 0)
    *dst = 0x5a5a5a5a;
}

struct Cuda {
  cudaStream_t stream{};
  cudaGraph_t graph{};
  cudaGraphExec_t cached{};
  unsigned *dev{}, *scratch{};
  Cuda() {
    CK(cudaSetDevice(0));
    CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CK(cudaMalloc(&dev, 4096));
    CK(cudaMallocHost(&scratch, 4096));
    set_value<<<1, 1, 0, stream>>>(dev);
    CK(cudaGetLastError());
    CK(cudaStreamSynchronize(stream));
    CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    set_value<<<1, 1, 0, stream>>>(dev);
    CK(cudaGetLastError());
    CK(cudaStreamEndCapture(stream, &graph));
    CK(cudaGraphInstantiateWithFlags(&cached, graph, 0));
    for (int i = 0; i < 5; ++i)
      settle();
  }
  void settle() {
    CK(cudaGraphLaunch(cached, stream));
    CK(cudaStreamSynchronize(stream));
  }
  ~Cuda() {
    cudaGraphExecDestroy(cached);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    cudaFreeHost(scratch);
    cudaFree(dev);
  }
};

struct Case {
  Size total_mib, chunk_mib;
  std::string prep = "none";
};
double elapsed(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}
void measure(Cuda &c, Case job, int rep, std::ostream &out) {
  std::vector<Size> sizes;
  for (Size left = job.total_mib; left; left -= job.chunk_mib)
    sizes.push_back(job.chunk_mib * MiB);
  std::vector<void *> buffers(sizes.size());
  c.settle();
  CK(cudaMemsetAsync(c.dev, 0, sizeof(unsigned), c.stream));
  CK(cudaStreamSynchronize(c.stream));
  auto launch = [&] {
    set_value<<<1, 1, 0, c.stream>>>(c.dev);
    CK(cudaGetLastError());
  };
  auto label = std::to_string(job.total_mib) + " MiB / " +
               std::to_string(job.chunk_mib) + " MiB";
  nvtxRangePushA(label.c_str());
  auto start = Clock::now();
  for (Size i = 0; i < sizes.size(); ++i)
    CK(cudaMallocHost(&buffers[i], sizes[i]));
  auto allocated = Clock::now();
  nvtxMarkA("final allocation returned");
  auto prep_start = Clock::now();
  if (job.prep == "work+sync")
    CK(cudaMemsetAsync(c.dev, 0, sizeof(unsigned), c.stream));
  if (job.prep == "sync" || job.prep == "work+sync")
    CK(cudaDeviceSynchronize());
  auto submit = Clock::now();
  nvtxMarkA("first submission");
  launch();
  CK(cudaStreamSynchronize(c.stream));
  auto done = Clock::now();
  nvtxMarkA("first completion");
  double second = ms([&] {
    launch();
    CK(cudaStreamSynchronize(c.stream));
  });
  nvtxRangePop();
  CK(cudaMemcpy(c.scratch, c.dev, sizeof(unsigned), cudaMemcpyDeviceToHost));
  if (*c.scratch != 0x5a5a5a5a)
    throw std::runtime_error("incorrect result");
  for (void *p : buffers)
    CK(cudaFreeHost(p));
  out << rep << ',' << job.total_mib << ',' << job.chunk_mib << ','
      << sizes.size() << ',' << elapsed(start, allocated) << ','
      << elapsed(submit, done) << ',' << second << ',' << elapsed(start, done);
  if (job.prep != "none")
    out << ',' << job.prep << ',' << elapsed(prep_start, submit);
  out << std::endl;
}
int main(int argc, char **argv) {
  try {
    if (argc != 3)
      throw std::runtime_error("usage: probe sweep|sync|trace output.csv");
    std::string phase = argv[1];
    std::vector<Case> jobs;
    if (phase == "sweep") {
      jobs.push_back({0, 0});
      for (Size total : {1024, 4096, 8192}) {
        for (Size chunk : {16, 64, 256, 1024})
          jobs.push_back({total, chunk});
        if (total > 1024)
          jobs.push_back({total, total});
      }
    } else if (phase == "sync") {
      jobs = {{4096, 4096, "immediate"},
              {4096, 4096, "sync"},
              {4096, 4096, "work+sync"},
              {0, 0, "immediate"}};
    } else if (phase == "trace")
      jobs = {{4096, 4096}, {4096, 64}};
    else
      throw std::runtime_error("unknown phase");
    std::ofstream out(argv[2]);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out << "rep,total_mib,chunk_mib,calls,alloc_ms,first_ms,second_ms,total_"
           "ms";
    if (phase == "sync")
      out << ",prep,prep_ms";
    out << '\n';
    out << std::fixed << std::setprecision(5);
    Cuda c;
    std::mt19937 rng(17023);
    for (int rep = 1; rep <= (phase == "trace" ? 1 : 5); ++rep) {
      std::shuffle(jobs.begin(), jobs.end(), rng);
      for (const auto &job : jobs)
        measure(c, job, rep, out);
    }
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
