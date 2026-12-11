#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <fstream>
#include <nvtx3/nvToolsExt.h>
#include <random>
#include <string>
#include <vector>

#define CHECK(x)                                                               \
  do {                                                                         \
    auto rc = (x);                                                             \
    if (rc != 0) {                                                             \
      fprintf(stderr, "%s failed (%d)\n", #x, int(rc));                        \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)
constexpr int MiB = 1 << 20, capacity = 64 * MiB, threads = 256;
constexpr int elements = 64 * MiB, side = 8192, inner = 64;
struct Job {
  std::string dir, work;
  int bytes, blocks;
};
cudaStream_t up, down, compute;
cudaDeviceProp gpu;
cublasHandle_t blas;
float *a, *b, *out;
uint4 *h, *r, *mh, *mr, *d, *src;

__global__ void sm_copy(uint4 *dst, const uint4 *src, int count) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += gridDim.x * blockDim.x)
    dst[i] = src[i];
}
__global__ void fp32(float *out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float v[8];
#pragma unroll
  for (int j = 0; j < 8; ++j)
    v[j] = float(i + j);
  for (int k = 0; k < 4096; ++k) {
#pragma unroll
    for (int j = 0; j < 8; ++j)
      v[j] = fmaf(v[j], 0.99999f, float(j + 1) * 0.00002f);
  }
  float sum = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j)
    sum += v[j];
  out[i] = sum;
}
__global__ void stream_scale(float4 *dst, const float4 *src, int count) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += gridDim.x * blockDim.x) {
    auto x = src[i];
    dst[i] = make_float4(2 * x.x, 2 * x.y, 2 * x.z, 2 * x.w);
  }
}
void workload(const std::string &name) {
  if (name == "fp32")
    fp32<<<gpu.multiProcessorCount * 6, threads, 0, compute>>>(out);
  if (name == "stream")
    stream_scale<<<gpu.multiProcessorCount * 16, threads, 0, compute>>>(
        (float4 *)out, (float4 *)a, elements / 4);
  if (name == "gemm") {
    const float alpha = 1, beta = 0;
    CHECK(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, side, side, inner, &alpha,
                      a, side, b, inner, &beta, out, side));
  }
}
void transfer(const Job &j, bool upload) {
  auto s = upload ? up : down;
  if (j.blocks)
    sm_copy<<<j.blocks, threads, 0, s>>>(upload ? d : mr, upload ? mh : src,
                                         j.bytes / 16);
  else
    CHECK(cudaMemcpyAsync(
        upload ? d : r, upload ? h : src, j.bytes,
        upload ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost, s));
}
bool copy_first = false;
void submit(const Job &j) {
  if (!copy_first)
    workload(j.work);
  if (j.dir == "up" || j.dir == "both")
    transfer(j, true);
  if (j.dir == "down" || j.dir == "both")
    transfer(j, false);
  if (copy_first)
    workload(j.work);
  CHECK(cudaDeviceSynchronize());
}
void graph_check(const char *path, int upload_bytes) {
  cudaEvent_t fork, join;
  CHECK(cudaEventCreateWithFlags(&fork, cudaEventDisableTiming));
  CHECK(cudaEventCreateWithFlags(&join, cudaEventDisableTiming));
  cudaGraphExec_t exec[2];
  for (int i = 0; i < 2; ++i) {
    Job job{"up", "gemm", upload_bytes, 16 * i};
    submit(job);
    cudaGraph_t graph;
    CHECK(cudaStreamBeginCapture(compute, cudaStreamCaptureModeThreadLocal));
    CHECK(cudaEventRecord(fork, compute));
    CHECK(cudaStreamWaitEvent(up, fork));
    workload(job.work);
    transfer(job, true);
    CHECK(cudaEventRecord(join, up));
    CHECK(cudaStreamWaitEvent(compute, join));
    CHECK(cudaStreamEndCapture(compute, &graph));
    size_t nodes = 0, roots = 0;
    CHECK(cudaGraphGetNodes(graph, nullptr, &nodes));
    CHECK(cudaGraphGetRootNodes(graph, nullptr, &roots));
    if (nodes != 2 || roots != 2) {
      fprintf(stderr, "Unexpected graph: %zu nodes, %zu roots\n", nodes, roots);
      exit(4);
    }
    CHECK(cudaGraphInstantiateWithFlags(&exec[i], graph, 0));
    CHECK(cudaGraphDestroy(graph));
    CHECK(cudaGraphLaunch(exec[i], compute));
    CHECK(cudaDeviceSynchronize());
  }
  std::ofstream file(path);
  file.exceptions(std::ios::badbit | std::ios::failbit);
  file << "rep,mode,blocks,wall_us\n";
  std::vector<int> cases{0, 1, 2, 3};
  std::mt19937 rng(3921);
  for (int rep = 1; rep <= 15; ++rep) {
    std::shuffle(cases.begin(), cases.end(), rng);
    for (int c : cases) {
      int i = c % 2;
      std::string mode = c < 2 ? "direct" : "graph";
      std::string label = "launch-check " + std::to_string(rep) + " " + mode +
                          " " + std::to_string(16 * i);
      nvtxRangePushA(label.c_str());
      auto start = std::chrono::steady_clock::now();
      if (c < 2)
        submit({"up", "gemm", upload_bytes, 16 * i});
      else {
        CHECK(cudaGraphLaunch(exec[i], compute));
        CHECK(cudaDeviceSynchronize());
      }
      auto us = std::chrono::duration<double, std::micro>(
                    std::chrono::steady_clock::now() - start)
                    .count();
      nvtxRangePop();
      file << rep << ',' << mode << ',' << 16 * i << ',' << us << '\n';
    }
  }
  for (auto e : exec)
    CHECK(cudaGraphExecDestroy(e));
  CHECK(cudaEventDestroy(join));
  CHECK(cudaEventDestroy(fork));
}
void residency_check() {
  struct Trial {
    int blocks_per_sm;
    std::string mode;
  };
  std::vector<Trial> trials;
  for (int n : {1, 4, 5, 6, 7, 12, 16})
    for (auto mode : {"solo", "dma", "sm", "sm-first"})
      trials.push_back({n, mode});
  auto run = [&](const Trial &t) {
    Job upload{"up", "none", 16 * MiB, t.mode == "dma" ? 0 : 16};
    if (t.mode == "sm-first")
      transfer(upload, true);
    stream_scale<<<gpu.multiProcessorCount * t.blocks_per_sm, threads, 0,
                   compute>>>((float4 *)out, (float4 *)a, elements / 4);
    if (t.mode == "sm" || t.mode == "dma")
      transfer(upload, true);
    CHECK(cudaDeviceSynchronize());
  };
  for (auto &t : trials)
    run(t);
  std::mt19937 rng(3921);
  for (int rep = 1; rep <= 15; ++rep) {
    std::shuffle(trials.begin(), trials.end(), rng);
    for (const auto &t : trials) {
      auto label = "residency " + std::to_string(rep) + " " + t.mode + " " +
                   std::to_string(t.blocks_per_sm);
      nvtxRangePushA(label.c_str());
      run(t);
      nvtxRangePop();
    }
  }
  std::vector<float> result(elements);
  CHECK(cudaMemcpy(result.data(), out, elements * sizeof(float),
                   cudaMemcpyDeviceToHost));
  if (!std::all_of(result.begin(), result.end(),
                   [](float x) { return x == 2.0f; }))
    exit(3);
  CHECK(cudaMemcpy(result.data(), d, 16 * MiB, cudaMemcpyDeviceToHost));
  if (memcmp(result.data(), h, 16 * MiB))
    exit(3);
}
int main(int argc, char **argv) {
  bool small_upload = argc >= 3 && std::string(argv[argc-1]) == "--5mib";
  if (small_upload) --argc;
  const int upload_bytes = (small_upload ? 5 : 16) * MiB;
  copy_first = argc == 3 && std::string(argv[2]) == "--copy-first";
  bool check_graph = argc == 3 && std::string(argv[2]) == "--graph-check";
  if (argc != 2 && !copy_first && !check_graph)
    return 1;
  CHECK(cudaGetDeviceProperties(&gpu, 0));
  for (auto s : {&up, &down, &compute})
    CHECK(cudaStreamCreateWithFlags(s, cudaStreamNonBlocking));
  CHECK(cublasCreate(&blas));
  CHECK(cublasSetStream(blas, compute));
  for (auto p : {&h, &r})
    CHECK(cudaHostAlloc(p, capacity, cudaHostAllocMapped));
  CHECK(cudaHostGetDevicePointer(&mh, h, 0));
  CHECK(cudaHostGetDevicePointer(&mr, r, 0));
  for (auto p : {&d, &src})
    CHECK(cudaMalloc(p, capacity));
  CHECK(cudaMalloc(&a, elements * sizeof(float)));
  CHECK(cudaMalloc(&out, elements * sizeof(float)));
  CHECK(cudaMalloc(&b, side * inner * sizeof(float)));
  std::vector<float> ones(elements, 1.f);
  CHECK(cudaMemcpy(a, ones.data(), elements * sizeof(float),
                   cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(b, ones.data(), side * inner * sizeof(float),
                   cudaMemcpyHostToDevice));
  // Distinct lane patterns for the two directions.
  auto words = (unsigned *)h;
  for (int i = 0; i < capacity / 4; ++i)
    words[i] = i * 2654435761u;
  CHECK(cudaMemset(src, 0x53, capacity));
  cudaFuncAttributes attr;
  CHECK(cudaFuncGetAttributes(&attr, sm_copy));
  int resident;
  CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, sm_copy,
                                                      threads, 0));
  printf("%s, SMs=%d maxThreadsPerSM=%d warp=%d copyRegs/thread=%d "
         "staticShared=%zu local/thread=%zu maxResidentBlocks/SM=%d\n",
         gpu.name, gpu.multiProcessorCount, gpu.maxThreadsPerMultiProcessor,
         gpu.warpSize, attr.numRegs, attr.sharedSizeBytes, attr.localSizeBytes,
         resident);
  if (std::string(argv[1]) == "--residency") {
    residency_check();
    return 0;
  }
  if (check_graph) {
    graph_check(argv[1], upload_bytes);
    return 0;
  }
  if (std::string(argv[1]) == "--counters") {
    for (auto direction : {"up", "down"})
      for (int blocks : {1, 4, 16, 32, 64, 128, 256, 512})
        submit({direction, "none", 16 * MiB, blocks});
    for (auto work : {"fp32", "stream", "gemm"})
      submit({"none", work, 0, 0});
    return 0;
  }
  std::vector<Job> jobs;
  for (int size : {MiB / 4, upload_bytes, capacity})
    for (int blocks : {0, 1, 4, 16, 32, 64, 128, 256, 512})
      for (auto dir : {"up", "down", "both"})
        jobs.push_back({dir, "none", size, blocks});
  for (auto work : {"fp32", "stream", "gemm"}) {
    jobs.push_back({"none", work, 0, 0});
    for (auto dir : {"up", "down"})
      for (int blocks : {0, 16, 64, 128, 512})
        jobs.push_back({dir, work, upload_bytes, blocks});
  }
  // Warm all paths, verify both copy directions and the workload outputs.
  for (int blocks : {0, 1, 4, 16, 32, 64, 128, 256, 512}) {
    CHECK(cudaMemset(d, 0, capacity));
    memset(r, 0, capacity);
    submit({"both", "none", capacity, blocks});
    CHECK(cudaMemcpy(ones.data(), d, capacity, cudaMemcpyDeviceToHost));
    if (memcmp(ones.data(), h, capacity))
      return 2;
    auto bytes = (unsigned char *)r;
    if (!std::all_of(bytes, bytes + capacity,
                     [](unsigned char x) { return x == 0x53; }))
      return 2;
  }
  for (auto work : {"fp32", "stream", "gemm"}) {
    submit({"none", work, 0, 0});
    float first;
    CHECK(cudaMemcpy(&first, out, 4, cudaMemcpyDeviceToHost));
    if (!(first > 0) || (std::string(work) == "stream" && first != 2) ||
        (std::string(work) == "gemm" && first != inner))
      return 3;
  }
  std::ofstream file(argv[1]);
  file.exceptions(std::ios::badbit | std::ios::failbit);
  file << "rep,dir,work,bytes,blocks,wall_us\n";
  std::mt19937 rng(3921);
  using Clock = std::chrono::steady_clock;
  for (int rep = 1; rep <= 7; ++rep) {
    std::shuffle(jobs.begin(), jobs.end(), rng);
    for (const auto &j : jobs) {
      auto label = "trial " + std::to_string(rep) + " " + j.dir + " " + j.work +
                   " " + std::to_string(j.bytes) + " " +
                   std::to_string(j.blocks);
      nvtxRangePushA(label.c_str());
      auto start = Clock::now();
      submit(j);
      auto us = std::chrono::duration<double, std::micro>(Clock::now() - start)
                    .count();
      nvtxRangePop();
      file << rep << ',' << j.dir << ',' << j.work << ',' << j.bytes << ','
           << j.blocks << ',' << us << '\n';
    }
  }
}
