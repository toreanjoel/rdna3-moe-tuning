// rdna3/graphbench.hip - does a HIP graph of many small kernels run at the kernels' speed on this card?
// The Qwen4 verify window is one captured graph of ~1,200 kernel nodes (most 2-10 us); a profile of it showed the GPU
// idle ~2/3 of the time.  This replays a graph of N tiny kernels (each reads/writes a few KB, like the engine's small
// stages) and compares its wall time with the same kernels launched back to back on a stream.
//   hipcc -O2 --offload-arch=gfx1100 rdna3/graphbench.hip -o ../logs/graphbench && ../logs/graphbench [N] [work]
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>

__global__ void tiny(float* x, int n, int work) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        for (int k = 0; k < work; ++k) v = v * 0.999f + 0.001f;
        x[i] = v;
    }
}
#define CK(e) do { hipError_t r = (e); if (r != hipSuccess) { std::printf("%s: %s\n", #e, hipGetErrorString(r)); std::exit(1); } } while (0)

int main(int argc, char** argv) {
    const int N = argc > 1 ? std::atoi(argv[1]) : 1200, work = argc > 2 ? std::atoi(argv[2]) : 64, n = 4096;
    float* x;
    CK(hipMalloc(&x, n * sizeof(float)));
    hipStream_t s;
    CK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    // plain stream launches
    for (int w = 0; w < 3; ++w) for (int i = 0; i < N; ++i) tiny<<<16, 256, 0, s>>>(x, n, work);
    CK(hipStreamSynchronize(s));
    auto a = now();
    for (int r = 0; r < 10; ++r) for (int i = 0; i < N; ++i) tiny<<<16, 256, 0, s>>>(x, n, work);
    CK(hipStreamSynchronize(s));
    const double stream_ms = ms(a, now()) / 10;
    // one captured graph
    hipGraph_t g; hipGraphExec_t ge;
    CK(hipStreamBeginCapture(s, hipStreamCaptureModeGlobal));
    for (int i = 0; i < N; ++i) tiny<<<16, 256, 0, s>>>(x, n, work);
    CK(hipStreamEndCapture(s, &g));
    CK(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));
    CK(hipGraphUpload(ge, s));
    for (int w = 0; w < 3; ++w) CK(hipGraphLaunch(ge, s));
    CK(hipStreamSynchronize(s));
    a = now();
    for (int r = 0; r < 10; ++r) CK(hipGraphLaunch(ge, s));
    CK(hipStreamSynchronize(s));
    const double graph_ms = ms(a, now()) / 10;
    // one kernel's own time (events around a single launch, many times)
    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    CK(hipEventRecord(e0, s));
    for (int i = 0; i < 200; ++i) tiny<<<16, 256, 0, s>>>(x, n, work);
    CK(hipEventRecord(e1, s)); CK(hipEventSynchronize(e1));
    float k200 = 0; CK(hipEventElapsedTime(&k200, e0, e1));
    // the same graph with a branch every FORK kernels: one kernel on a second stream, forked and joined with events
    const int FORK = argc > 3 ? std::atoi(argv[3]) : 0;
    if (FORK > 0) {
        hipStream_t s2; CK(hipStreamCreateWithFlags(&s2, hipStreamNonBlocking));
        hipEvent_t ef, ej; CK(hipEventCreateWithFlags(&ef, hipEventDisableTiming)); CK(hipEventCreateWithFlags(&ej, hipEventDisableTiming));
        float* y; CK(hipMalloc(&y, n * sizeof(float)));
        hipGraph_t g2; hipGraphExec_t ge2;
        CK(hipStreamBeginCapture(s, hipStreamCaptureModeGlobal));
        int forks = 0;
        for (int i = 0; i < N; ++i) {
            if (i % FORK == 0) {
                CK(hipEventRecord(ef, s)); CK(hipStreamWaitEvent(s2, ef, 0));
                tiny<<<16, 256, 0, s2>>>(y, n, work);
                CK(hipEventRecord(ej, s2)); ++forks;
            }
            tiny<<<16, 256, 0, s>>>(x, n, work);
            if (i % FORK == FORK / 2) CK(hipStreamWaitEvent(s, ej, 0));
        }
        CK(hipStreamEndCapture(s, &g2));
        CK(hipGraphInstantiate(&ge2, g2, nullptr, nullptr, 0));
        CK(hipGraphUpload(ge2, s));
        for (int w = 0; w < 3; ++w) CK(hipGraphLaunch(ge2, s));
        CK(hipStreamSynchronize(s));
        a = now();
        for (int r = 0; r < 10; ++r) CK(hipGraphLaunch(ge2, s));
        CK(hipStreamSynchronize(s));
        const double fork_ms = ms(a, now()) / 10;
        std::printf("with a fork/join every %d kernels (%d branches): graph %.3f ms (+%.3f ms, %.0f us per branch)\n", FORK,
                    forks, fork_ms, fork_ms - graph_ms, 1000 * (fork_ms - graph_ms) / forks);
    }
    std::printf("N %d kernels (work %d): stream %.3f ms (%.2f us/kernel), graph %.3f ms (%.2f us/kernel), "
                "200 back-to-back %.3f ms (%.2f us/kernel)\n", N, work, stream_ms, 1000 * stream_ms / N, graph_ms,
                1000 * graph_ms / N, k200, 1000 * k200 / 200);
    return 0;
}
