// src/kernels/cuda/router_top10_dev.cuh - router_top10_fast_body (router_top10.cu's S6 top-k, see the notes there) with
// the token, the thread and the thread count as parameters, so a kernel of another shape can run it: router_top10.cu's
// kernels pass (blockIdx.x, threadIdx.x, blockDim.x); native_mmvq.cu's STRATA_ROUTE_SHPAIR kernel runs it in 128-thread
// blocks beside the shared expert's gate/up rows.  Its ids and weights do not depend on the thread count (the block
// sum only brackets the serial sum, router_top10.cu).
#pragma once
#include <cuda_runtime.h>
#include <cmath>
#if defined(__HIPCC__)   // (AMD wave32 code: readlane)

namespace strata::kernels {
namespace {
constexpr int kRtFastMaxThreads = 512;
template <bool FORCE_SERIAL, bool THRESH = false, int PER = 16>   // PER: experts per lane (n_expert <= 32 PER)
__device__ __forceinline__ void router_top10_fast_body(const float* __restrict__ logits, int n_tokens, int n_expert, int k,
                                                       int* __restrict__ ids, float* __restrict__ weights, const int t,
                                                       const int tid, const int nt) {
    extern __shared__ unsigned char s_raw[];
    const size_t taken_bytes = ((size_t) n_expert + 15u) & ~(size_t) 15u;
    double* s_ex = (double*) (s_raw + taken_bytes);
    __shared__ float s_red[kRtFastMaxThreads / 32];
    __shared__ double s_dred[kRtFastMaxThreads / 32];
    __shared__ float s_inv;
    if (t >= n_tokens) return;
    const int lane = tid & 31, warp = tid >> 5;
    const int nw = (nt + 31) >> 5;
    const float* l = logits + (size_t) t * n_expert;
    // the max: as router_top10_kernel (exact, order-independent)
    float mx = -INFINITY;
    for (int e = tid; e < n_expert; e += nt) mx = fmaxf(mx, l[e]);
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
    if (lane == 0) s_red[warp] = mx;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < nw) ? s_red[tid] : -INFINITY;
        for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
        if (tid == 0) s_red[0] = v;
    }
    __syncthreads();
    mx = s_red[0];
    // the exponentials (the same expression), and a tree sum of them for the bracket
    double part = 0.0;
    for (int e = tid; e < n_expert; e += nt) {
        const double x = exp((double) l[e] - (double) mx);
        s_ex[e] = x;
        part += x;
    }
    for (int off = 16; off > 0; off >>= 1) part += __shfl_xor_sync(0xffffffffu, part, off);
    if (lane == 0) s_dred[warp] = part;
    __syncthreads();
    double tot = 0.0;
    for (int w = 0; w < nw; ++w) tot += s_dred[w];
    const double lo = tot * (1.0 - 0x1p-40), hi = tot * (1.0 + 0x1p-40);
    const float f_lo = (float) (1.0 / hi), f_hi = (float) (1.0 / lo);
    float inv;
    if (!FORCE_SERIAL && tot >= 1.0 && hi < 1e300 && f_lo == f_hi) {
        inv = f_lo;
    } else {   // block-uniform (every thread computed the same tot): the serial sum, exactly as router_top10_kernel
        if (tid == 0) {
            double sum = 0.0;
            for (int e = 0; e < n_expert; ++e) sum += s_ex[e];
            s_inv = (float) (1.0 / sum);
        }
        __syncthreads();
        inv = s_inv;
    }
    if (warp != 0) return;   // (router_topk_plan_kernel's other warps go on to its barrier: nothing below touches them)
    // wave 0: lane holds experts lane + 32 j; p is router_top10_kernel's expression
    float pv[PER];
    unsigned live = 0;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int e = lane + 32 * j;
        pv[j] = -INFINITY;
        if (e < n_expert) { pv[j] = (float) (s_ex[e] * inv); live |= 1u << j; }
    }
    float my_w = 0.0f;
    int my_id = 0, nsel = 0;
    bool picked = false;
    if constexpr (THRESH) {
        // STRATA_ROUTER_THRESH: the same picks without k serial rounds. A lower bound first: the k-th largest of the 32
        // lanes' maxima (k real experts are at or above it, so the k-th pick is too). The experts at or above it are
        // "upward closed" in the loop's order (p descending, the lower index first among equal p, NaN never picked):
        // anything ahead of one of them is one of them. So an expert's place among them is its place overall, and the
        // ones with place < k are the loop's picks, at their places. More than 32 of them (wide ties): the loop below.
        __shared__ float s_cv[32], s_pw[32];
        __shared__ int s_ci[32], s_pi[32];
        float m = -INFINITY;
#pragma unroll
        for (int j = 0; j < PER; ++j)
            if ((live >> j) & 1u) m = fmaxf(m, pv[j]);   // a NaN p is passed over
        int above = 0;   // lanes with a larger maximum
#pragma unroll
        for (int j = 0; j < 32; ++j) above += __int_as_float(__builtin_amdgcn_readlane(__float_as_int(m), j)) > m;
        float lb = above < k ? m : INFINITY;   // the lanes in the top k; the smallest of theirs is the bound
        for (int off = 16; off > 0; off >>= 1) lb = fminf(lb, __shfl_xor_sync(0xffffffffu, lb, off));
        int cnt = 0;   // wave-uniform
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            const bool c = ((live >> j) & 1u) && pv[j] >= lb;
            const unsigned msk = __ballot_sync(0xffffffffu, c);
            if (c) {
                const int pos = cnt + __popc(msk & ((1u << lane) - 1u));
                if (pos < 32) { s_cv[pos] = pv[j]; s_ci[pos] = lane + 32 * j; }
            }
            cnt += __popc(msk);
        }
        if (cnt <= 32) {
            __syncwarp();
            // key: p's bits (p >= +0 here) then the index inverted, so "ahead in the order" is "larger key"
            unsigned kh = 0u, kl = 0u;
            if (lane < cnt) { kh = __float_as_uint(s_cv[lane]); kl = ~(unsigned) s_ci[lane]; }
            const unsigned long long key = ((unsigned long long) kh << 32) | kl;
            int pa = 0, pb = 0;
#pragma unroll
            for (int i = 0; i < 32; i += 2) {
                if (i >= cnt) break;
                const unsigned long long o0 = ((unsigned long long) (unsigned) __builtin_amdgcn_readlane((int) kh, i) << 32) |
                                              (unsigned) __builtin_amdgcn_readlane((int) kl, i);
                pa += o0 > key;
                if (i + 1 < cnt) {
                    const unsigned long long o1 = ((unsigned long long) (unsigned) __builtin_amdgcn_readlane((int) kh, i + 1) << 32) |
                                                  (unsigned) __builtin_amdgcn_readlane((int) kl, i + 1);
                    pb += o1 > key;
                }
            }
            const int place = pa + pb;
            if (lane < cnt && place < k) { s_pw[place] = __uint_as_float(kh); s_pi[place] = (int) ~kl; }
            __syncwarp();
            nsel = cnt < k ? cnt : k;   // cnt < k only when the bound is -inf: then they are every non-NaN expert
            if (lane < nsel) { my_w = s_pw[lane]; my_id = s_pi[lane]; }
            picked = true;
        }
    }
    if (!picked)
    for (int i = 0; i < k; ++i) {
        float bv = -INFINITY;
        int bi = n_expert;   // a sentinel that loses to every real index
#pragma unroll
        for (int j = 0; j < PER; ++j)
            if (((live >> j) & 1u) && pv[j] > bv) { bv = pv[j]; bi = lane + 32 * j; }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (bi >= n_expert) break;   // as router_top10_kernel: no rank i or later is written (every p left is NaN)
        if ((bi & 31) == lane) live &= ~(1u << (bi >> 5));
        if (lane == i) { my_w = bv; my_id = bi; }
        nsel = i + 1;
    }
    if (nsel == k) {
        double s = 0.0;
        if constexpr (THRESH) {
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                if (i >= k) break;
                s += (double) __int_as_float(__builtin_amdgcn_readlane(__float_as_int(my_w), i));
            }
        } else {
            for (int i = 0; i < k; ++i) s += (double) __shfl_sync(0xffffffffu, my_w, i);
        }
        const double sc = fmax(s, 6.103515625e-05);       // 2**-14
        if (lane < k) {
            ids[(size_t) t * k + lane] = my_id;
            weights[(size_t) t * k + lane] = (float) ((double) my_w / sc);
        }
    } else {   // router_top10_kernel's tail exactly: unwritten ranks keep what the buffer held and are renormalised too
        if (lane < nsel) { ids[(size_t) t * k + lane] = my_id; weights[(size_t) t * k + lane] = my_w; }
        __threadfence();
        if (lane == 0) {
            double s = 0.0;
            for (int i = 0; i < k; ++i) s += (double) weights[(size_t) t * k + i];
            const double sc = fmax(s, 6.103515625e-05);
            for (int i = 0; i < k; ++i)
                weights[(size_t) t * k + i] = (float) ((double) weights[(size_t) t * k + i] / sc);
        }
    }
}

}  // namespace
}  // namespace strata::kernels
#endif
