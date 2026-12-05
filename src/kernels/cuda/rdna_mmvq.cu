// src/kernels/cuda/rdna_mmvq.cu - gfx1100 multi-column Q6_K x q8_1 decode GEMV (STRATA_RDNA_Q6K=1, opt-in).
// One wave per output row; per superblock every lane takes 8 consecutive weights (half n, quadrant qd, 8 l's), decodes
// them once (ql nibble | qh 2 bits, -32) and applies them to every column with two dp4a.  The same products and
// per-16 scales as ggml's vec_dot_q6_K_q8_1, another summation order (not bitwise the reference kernel).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"   // iq3s_grid (IQ3_S)

namespace strata::kernels {
bool rdna_q6k_mmvq2(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream,
                    const void* w2, float* y2, int n_out2);
bool rdna_kq_mmvq2(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream,
                   const void* w2, float* y2, int n_out2);
namespace {
struct Q81 { half2 ds; int8_t qs[32]; };
constexpr int QK = 256, BB = 210;   // Q6_K: ql[128] qh[64] scales[16] d(2)

__device__ __forceinline__ float wsum32(float v) {
#define STRATA_DPP6(v, c) __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), c, 0xf, 0xf, false))
    v += STRATA_DPP6(v, 0x161); v += STRATA_DPP6(v, 0x162); v += STRATA_DPP6(v, 0x164); v += STRATA_DPP6(v, 0x168);
    v += __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
    return v;
}
__device__ __forceinline__ uint32_t ld32u(const uint8_t* p) {   // gfx11: unaligned dword loads are fine
    return *reinterpret_cast<const uint32_t*>(p);
}

// rdna3-moe-tuning: 8 columns (an 8-row verify window) unroll the superblock loop once, not twice: at 2 the Q6_K head took
// 1,913 us at 8 columns against 885 at 7 (claude_bench q4, 2048 -> 248,320); at 1 it takes 890.  Q5_K qkv 46.6 -> 39.2 us.
// Capping the occupancy instead (amdgpu_waves_per_eu 10 or 12) changed nothing.  Same per-lane arithmetic and order: bitwise.
#define STRATA_RDNA_U8 1
template <int NC, int UNR = (NC <= 2 ? 5 : NC <= 4 ? 3 : NC <= 7 ? 2 : STRATA_RDNA_U8)>
__device__ __forceinline__ void rdna_q6k_body(int row_in, const uint8_t* __restrict__ w, const Q81* __restrict__ x,
                                              float* __restrict__ y, int n_in, int n_out, const uint8_t* __restrict__ w2, float* __restrict__ y2, int n_out2) {
    const int lane = threadIdx.x & 31;
    int row = row_in;
    if (w2 != nullptr && row >= n_out) {   // STRATA_RDNA_PAIR: rows past the first matrix are the second's
        row -= n_out; w = w2; y = y2; n_out = n_out2;
    }
    if (row >= n_out) return;
    const int nsb = n_in / QK, xs = n_in / 32;
    const int n = lane >> 4, qd = (lane >> 2) & 3, l = (lane & 3) * 8;
    const int ql_off = n * 64 + (qd & 1) * 32 + l, qh_off = 128 + n * 32 + l, sc_off = 192 + n * 8 + (l >> 4) + 2 * qd;
    const int xb = n * 4 + qd, xi = l >> 2;     // the q8_1 block of these 8 weights inside the superblock, int index
    const int hs = 2 * qd, ns = (qd >= 2) ? 4 : 0;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    const uint8_t* wr = w + (size_t) row * nsb * BB;
#pragma unroll UNR
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* b = wr + (size_t) sb * BB;
        const uint32_t l0 = ld32u(b + ql_off), l1 = ld32u(b + ql_off + 4);
        const uint32_t h0 = ld32u(b + qh_off), h1 = ld32u(b + qh_off + 4);
        const int sc = (int) (int8_t) b[sc_off];
        const float d = __half2float(*reinterpret_cast<const __half*>(b + 208));
        // 8 six-bit weights as two packed int8x4, minus 32 (signed saturating like ggml's __vsubss4)
        const uint32_t lo0 = (l0 >> ns) & 0x0f0f0f0fu, lo1 = (l1 >> ns) & 0x0f0f0f0fu;
        const uint32_t hi0 = ((h0 >> hs) & 0x03030303u) << 4, hi1 = ((h1 >> hs) & 0x03030303u) << 4;
        // per-byte x - 32 for x in 0..63 without a borrow across bytes: set each byte's top bit, subtract, flip it back
        const int w0 = (int) ((((lo0 | hi0) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        const int w1 = (int) ((((lo1 | hi1) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        const float ds = d * (float) sc;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81* xb8 = x + (size_t) c * xs + sb * 8 + xb;
            const int* q = reinterpret_cast<const int*>(xb8->qs) + xi;
            int s = __builtin_amdgcn_sudot4(true, w0, true, q[0], 0, false);
            s = __builtin_amdgcn_sudot4(true, w1, true, q[1], s, false);
            acc[c] = fmaf(ds * __low2float(xb8->ds), (float) s, acc[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = wsum32(acc[c]);
        if (lane == 0) y[(size_t) c * n_out + row] = v;
    }
}
template <int NC, int UNR = (NC <= 2 ? 5 : NC <= 4 ? 3 : NC <= 7 ? 2 : STRATA_RDNA_U8)>
__global__ void __launch_bounds__(256) rdna_q6k_kernel(const uint8_t* __restrict__ w, const Q81* __restrict__ x,
                                                       float* __restrict__ y, int n_in, int n_out, const uint8_t* __restrict__ w2, float* __restrict__ y2, int n_out2) {
    rdna_q6k_body<NC, UNR>(blockIdx.x * 8 + (threadIdx.x >> 5), w, x, y, n_in, n_out, w2, y2, n_out2);
}

// ---- Q4_K / Q5_K / IQ4_XS: lane = (sub-block j = lane / 4, 8 weights l0 = 8 (lane % 4)); weights decoded once per
// superblock; K-quants take the min term from the lane's own activation sum (dot with ones) - same products,
// another summation order than ggml's vec_dot.
__device__ __forceinline__ int dot2(int w0, int w1, const int* q, int acc) {
    acc = __builtin_amdgcn_sudot4(true, w0, true, q[0], acc, false);
    return __builtin_amdgcn_sudot4(true, w1, true, q[1], acc, false);
}
__device__ __forceinline__ void kq_scale(const uint8_t* s, int j, int& sc, int& m) {
    if (j < 4) { sc = s[j] & 63; m = s[j + 4] & 63; }
    else { sc = (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4); m = (s[j + 4] >> 4) | ((s[j] >> 6) << 4); }
}
__device__ __forceinline__ uint32_t iq4_lut4(uint32_t idx) {   // 4 nibble indices (one per byte) -> 4 int8 table values
    const uint32_t t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu, t2 = 0x26190D01u, t3 = 0x71594535u;   // -127..-10 | 1..113
    const uint32_t sel = idx & 0x07070707u;
    const uint32_t lo = __builtin_amdgcn_perm(t1, t0, sel), hi = __builtin_amdgcn_perm(t3, t2, sel);
    const uint32_t msk = ((idx >> 3) & 0x01010101u) * 0xFFu;
    return (lo & ~msk) | (hi & msk);
}
template <int FMT> struct KFmt;   // 12 Q4_K, 13 Q5_K, 23 IQ4_XS
template <> struct KFmt<12> { static constexpr int B = 144; };
template <> struct KFmt<13> { static constexpr int B = 176; };
template <> struct KFmt<23> { static constexpr int B = 136; };
template <> struct KFmt<21> { static constexpr int B = 110; };   // IQ3_S: d, qs[64], qh[8], signs[32], scales[4]
template <> struct KFmt<14> { static constexpr int B = BB; };   // Q6_K (rdna_kq_body_v4 only)

template <int FMT, int NC, int UNR = (FMT == 21 ? 2 : (NC <= 2 ? 5 : NC <= 4 ? 3 : NC <= 7 ? 2 : STRATA_RDNA_U8))>
__device__ __forceinline__ void rdna_kq_body(int row_in, const uint8_t* __restrict__ w, const Q81* __restrict__ x,
                                             float* __restrict__ y, int n_in, int n_out, const uint8_t* __restrict__ w2, float* __restrict__ y2, int n_out2) {
    constexpr int BB_ = KFmt<FMT>::B;
    const int lane = threadIdx.x & 31;
    int row = row_in;
    // IQ3_S: the 512-entry grid staged in LDS (2 KB) before any early return
    __shared__ uint32_t s_grid[FMT == 21 ? 512 : 1];
    if constexpr (FMT == 21) {
        for (int i = threadIdx.x; i < 512; i += blockDim.x) s_grid[i] = iq3s_grid[i];
        __syncthreads();
    }
    if (w2 != nullptr && row >= n_out) {   // STRATA_RDNA_PAIR: rows past the first matrix are the second's
        row -= n_out; w = w2; y = y2; n_out = n_out2;
    }
    if (row >= n_out) return;
    const int nsb = n_in / QK, xs = n_in / 32;
    const int j = lane >> 2, l0 = (lane & 3) * 8;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    const uint8_t* wr = w + (size_t) row * nsb * BB_;
#pragma unroll UNR
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* b = wr + (size_t) sb * BB_;
        int w0, w1;
        float f1, f2 = 0.0f;   // acc += d8 * (f1 * dot(w, q) - f2 * dot(1, q))
        if constexpr (FMT == 21) {
            // IQ3_S: lane (j, l) owns values 8l..8l+7 of 32-block j: two grid entries (high bit from qh[j]), signs
            // byte 4j + l, scale 1 + 2 * nibble j of scales[j / 2] (vec_dot_iq3_s_q8_1's decode, per lane)
            const int l = lane & 3;
            const uint8_t* qs = b + 2 + 8 * j + 2 * l;
            const int qh = b[66 + j];
            const int sg = b[74 + 4 * j + l];
            const int g1 = (int) s_grid[qs[0] | ((qh << (8 - 2 * l)) & 0x100)];
            const int g2 = (int) s_grid[qs[1] | ((qh << (7 - 2 * l)) & 0x100)];
            const int sg0 = __vcmpne4(((sg & 0x03) << 7) | ((sg & 0x0C) << 21), 0x00000000);
            const int sg1 = __vcmpne4(((sg & 0x30) << 3) | ((sg & 0xC0) << 17), 0x00000000);
            w0 = __vsub4(g1 ^ sg0, sg0);
            w1 = __vsub4(g2 ^ sg1, sg1);
            const int sc = (b[106 + j / 2] >> (4 * (j & 1))) & 0x0f;
            f1 = __half2float(*reinterpret_cast<const __half*>(b)) * (float) (1 + 2 * sc);
        } else if constexpr (FMT == 23) {
            const int hl = l0 >= 16 ? 4 : 0;
            const uint32_t q0 = ld32u(b + 8 + 16 * j + (l0 & 15)), q1 = ld32u(b + 8 + 16 * j + (l0 & 15) + 4);
            w0 = (int) iq4_lut4((q0 >> hl) & 0x0f0f0f0fu);
            w1 = (int) iq4_lut4((q1 >> hl) & 0x0f0f0f0fu);
            const uint16_t sh = *reinterpret_cast<const uint16_t*>(b + 2);
            const int ls = ((b[4 + j / 2] >> (4 * (j & 1))) & 0xf) | (((sh >> (2 * j)) & 3) << 4);
            f1 = __half2float(*reinterpret_cast<const __half*>(b)) * (float) (ls - 32);
        } else {
            const int qo = (FMT == 12 ? 16 : 48) + (j >> 1) * 32 + l0, ns = 4 * (j & 1);
            uint32_t v0 = (ld32u(b + qo) >> ns) & 0x0f0f0f0fu, v1 = (ld32u(b + qo + 4) >> ns) & 0x0f0f0f0fu;
            if constexpr (FMT == 13) {
                v0 |= ((ld32u(b + 16 + l0) >> j) & 0x01010101u) << 4;
                v1 |= ((ld32u(b + 16 + l0 + 4) >> j) & 0x01010101u) << 4;
            }
            w0 = (int) v0; w1 = (int) v1;
            // the 12 scale bytes as three dwords (the same for every lane), bytes picked arithmetically, no branches
            const uint32_t s0 = ld32u(b + 4), s1 = ld32u(b + 8), s2 = ld32u(b + 12);
            auto sb8 = [&](int k) -> int {
                const uint32_t w = k < 4 ? s0 : (k < 8 ? s1 : s2);
                return (int) ((w >> (8 * (k & 3))) & 0xffu);
            };
            int sc, m;
            if (j < 4) { sc = sb8(j) & 63; m = sb8(j + 4) & 63; }
            else { sc = (sb8(j + 4) & 0xF) | ((sb8(j - 4) >> 6) << 4); m = (sb8(j + 4) >> 4) | ((sb8(j) >> 6) << 4); }
            const float2 dm = __half22float2(*reinterpret_cast<const half2*>(b));
            f1 = dm.x * (float) sc; f2 = dm.y * (float) m;
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81* xb8 = x + (size_t) c * xs + sb * 8 + j;
            const int* q = reinterpret_cast<const int*>(xb8->qs) + (l0 >> 2);
            const float d8 = __low2float(xb8->ds);
            const int s1 = dot2(w0, w1, q, 0);
            if constexpr (FMT == 23 || FMT == 21) acc[c] = fmaf(d8 * f1, (float) s1, acc[c]);
            else {
                const int s2 = dot2(0x01010101, 0x01010101, q, 0);
                acc[c] = fmaf(d8, f1 * (float) s1 - f2 * (float) s2, acc[c]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = wsum32(acc[c]);
        if (lane == 0) y[(size_t) c * n_out + row] = v;
    }
}
template <int FMT, int NC, int UNR = (FMT == 21 ? 2 : (NC <= 2 ? 5 : NC <= 4 ? 3 : NC <= 7 ? 2 : STRATA_RDNA_U8))>
__global__ void __launch_bounds__(256) rdna_kq_kernel(const uint8_t* __restrict__ w, const Q81* __restrict__ x,
                                                      float* __restrict__ y, int n_in, int n_out, const uint8_t* __restrict__ w2, float* __restrict__ y2, int n_out2) {
    rdna_kq_body<FMT, NC, UNR>(blockIdx.x * 8 + (threadIdx.x >> 5), w, x, y, n_in, n_out, w2, y2, n_out2);
}
// rdna3-moe-tuning STRATA_RDNA_KQ_R=R (Q4_K / Q5_K / IQ4_XS, 4+ columns): a wave takes R consecutive rows.  Each row is
// rdna_kq_body's (the same lane decode, the same products and fmaf chain in the same order, the same wsum32): bitwise.
// What changes is that each column's activation loads (its q8_1 ints and scale) serve R rows instead of one.
template <int FMT, int NC, int R, int UNR = 1>
__device__ __forceinline__ void rdna_kq_body_r(int row0, const uint8_t* __restrict__ w, const Q81* __restrict__ x,
                                               float* __restrict__ y, int n_in, int n_out, const uint8_t* __restrict__ w2,
                                               float* __restrict__ y2, int n_out2) {
    static_assert(FMT == 12 || FMT == 13 || FMT == 23, "rows per wave: the K-quants and IQ4_XS");
    constexpr int BB_ = KFmt<FMT>::B;
    const int lane = threadIdx.x & 31;
    const int nsb = n_in / QK, xs = n_in / 32;
    const int j = lane >> 2, l0 = (lane & 3) * 8;
    const uint8_t* wr[R];
    float* yr[R];
    int rr[R], nr[R];
    bool ok[R];
#pragma unroll
    for (int i = 0; i < R; ++i) {
        int row = row0 + i;
        const uint8_t* wi = w; float* yi = y; int ni = n_out;
        if (w2 != nullptr && row >= n_out) { row -= n_out; wi = w2; yi = y2; ni = n_out2; }
        ok[i] = row < ni;
        rr[i] = ok[i] ? row : 0; nr[i] = ni; yr[i] = yi;
        wr[i] = wi + (size_t) rr[i] * nsb * BB_;
    }
    if (!ok[0]) return;
    float acc[R][NC];
#pragma unroll
    for (int i = 0; i < R; ++i)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[i][c] = 0.0f;
#pragma unroll UNR
    for (int sb = 0; sb < nsb; ++sb) {
        int w0[R], w1[R];
        float f1[R], f2[R];
#pragma unroll
        for (int i = 0; i < R; ++i) {
            const uint8_t* b = wr[i] + (size_t) sb * BB_;
            f2[i] = 0.0f;
            if constexpr (FMT == 23) {
                const int hl = l0 >= 16 ? 4 : 0;
                const uint32_t q0 = ld32u(b + 8 + 16 * j + (l0 & 15)), q1 = ld32u(b + 8 + 16 * j + (l0 & 15) + 4);
                w0[i] = (int) iq4_lut4((q0 >> hl) & 0x0f0f0f0fu);
                w1[i] = (int) iq4_lut4((q1 >> hl) & 0x0f0f0f0fu);
                const uint16_t sh = *reinterpret_cast<const uint16_t*>(b + 2);
                const int ls = ((b[4 + j / 2] >> (4 * (j & 1))) & 0xf) | (((sh >> (2 * j)) & 3) << 4);
                f1[i] = __half2float(*reinterpret_cast<const __half*>(b)) * (float) (ls - 32);
            } else {
                const int qo = (FMT == 12 ? 16 : 48) + (j >> 1) * 32 + l0, ns = 4 * (j & 1);
                uint32_t v0 = (ld32u(b + qo) >> ns) & 0x0f0f0f0fu, v1 = (ld32u(b + qo + 4) >> ns) & 0x0f0f0f0fu;
                if constexpr (FMT == 13) {
                    v0 |= ((ld32u(b + 16 + l0) >> j) & 0x01010101u) << 4;
                    v1 |= ((ld32u(b + 16 + l0 + 4) >> j) & 0x01010101u) << 4;
                }
                w0[i] = (int) v0; w1[i] = (int) v1;
                const uint32_t s0 = ld32u(b + 4), s1 = ld32u(b + 8), s2 = ld32u(b + 12);
                auto sb8 = [&](int k) -> int {
                    const uint32_t ww = k < 4 ? s0 : (k < 8 ? s1 : s2);
                    return (int) ((ww >> (8 * (k & 3))) & 0xffu);
                };
                int sc, m;
                if (j < 4) { sc = sb8(j) & 63; m = sb8(j + 4) & 63; }
                else { sc = (sb8(j + 4) & 0xF) | ((sb8(j - 4) >> 6) << 4); m = (sb8(j + 4) >> 4) | ((sb8(j) >> 6) << 4); }
                const float2 dm = __half22float2(*reinterpret_cast<const half2*>(b));
                f1[i] = dm.x * (float) sc; f2[i] = dm.y * (float) m;
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81* xb8 = x + (size_t) c * xs + sb * 8 + j;
            const int* q = reinterpret_cast<const int*>(xb8->qs) + (l0 >> 2);
            const float d8 = __low2float(xb8->ds);
            int s2 = 0;
            if constexpr (FMT != 23) s2 = dot2(0x01010101, 0x01010101, q, 0);
#pragma unroll
            for (int i = 0; i < R; ++i) {
                const int s1 = dot2(w0[i], w1[i], q, 0);
                if constexpr (FMT == 23) acc[i][c] = fmaf(d8 * f1[i], (float) s1, acc[i][c]);
                else acc[i][c] = fmaf(d8, f1[i] * (float) s1 - f2[i] * (float) s2, acc[i][c]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < R; ++i)
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float v = wsum32(acc[i][c]);
            if (lane == 0 && ok[i]) yr[i][(size_t) c * nr[i] + rr[i]] = v;
        }
}
template <int FMT, int NC, int R>
__global__ void __launch_bounds__(256) rdna_kq_kernel_r(const uint8_t* __restrict__ w, const Q81* __restrict__ x,
                                                        float* __restrict__ y, int n_in, int n_out, const uint8_t* __restrict__ w2,
                                                        float* __restrict__ y2, int n_out2) {
    rdna_kq_body_r<FMT, NC, R>((blockIdx.x * 8 + (threadIdx.x >> 5)) * R, w, x, y, n_in, n_out, w2, y2, n_out2);
}
// rdna3-moe-tuning STRATA_RDNA_KQ_V=1: one lane does the work of 4 neighbouring lanes of rdna_kq_body / rdna_q6k_body
// (the 4 quarters of a 32-block), so 8 lanes make a row and a wave 4 rows.  Each of the 4 is that kernel's lane: the same
// decode, products and fmaf chain; the 4 accumulators meet as wsum32's first two steps do ((q0 + q1) + (q2 + q3)), and
// its last three (xor 4, 8, 16) are xor 1, 2, 4 across the row's 8 lanes: bitwise.  What changes is the loads: a row's
// superblock took ~26 vector loads at 6 columns (each lane its own 8 activation bytes, scale and weight words), here the
// 4 quarters' bytes come as runs of 4 dwords (merged into wide loads) and each column's 32 bytes and scale once.
__device__ __forceinline__ float dpp_x(float v, int c) {   // v + lane (lane ^ c), c = 1, 2, 4 (row_xmask)
    switch (c) {
        case 1: return v + STRATA_DPP6(v, 0x161);
        case 2: return v + STRATA_DPP6(v, 0x162);
        default: return v + STRATA_DPP6(v, 0x164);
    }
}
template <int FMT, int NC, int UNR, int NSB = 0>
__device__ __forceinline__ void rdna_kq_body_v4(int row, const uint8_t* __restrict__ w, const Q81* __restrict__ x,
                                                float* __restrict__ y, int n_in, int n_out, const uint8_t* __restrict__ w2,
                                                float* __restrict__ y2, int n_out2) {
    static_assert(FMT == 12 || FMT == 13 || FMT == 23 || FMT == 14, "4 lanes a lane: the K-quants, IQ4_XS, Q6_K");
    constexpr int BB_ = KFmt<FMT>::B;
    const int g = threadIdx.x & 7;   // rdna_kq_body's lanes 4g..4g+3 (K-quants, IQ4_XS: 32-block j = g); Q6_K: n = g / 4, qd = g % 4
    if (w2 != nullptr && row >= n_out) { row -= n_out; w = w2; y = y2; n_out = n_out2; }
    if (row >= n_out) return;   // the row's 8 lanes together: the sums below stay inside them
    const int nsb = NSB > 0 ? NSB : n_in / QK, xs = n_in / 32;   // NSB: the superblock count fixed (n_in 2048: 8) so the loads issue ahead
    float acc[4][NC];
#pragma unroll
    for (int u = 0; u < 4; ++u)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[u][c] = 0.0f;
    const uint8_t* wr = w + (size_t) row * nsb * BB_;
#pragma unroll UNR
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* b = wr + (size_t) sb * BB_;
        int w0[4], w1[4];
        float f1[4], f2 = 0.0f;
        int xb;   // the q8_1 block of these 32 weights inside the superblock
        if constexpr (FMT == 14) {
            const int n = g >> 2, qd = g & 3, hs = 2 * qd, ns = (qd >= 2) ? 4 : 0;
            xb = n * 4 + qd;
            const uint8_t* pl = b + n * 64 + (qd & 1) * 32;
            const uint8_t* ph = b + 128 + n * 32;
            const float d = __half2float(*reinterpret_cast<const __half*>(b + 208));
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint32_t l0 = ld32u(pl + 8 * u), l1 = ld32u(pl + 8 * u + 4);
                const uint32_t h0 = ld32u(ph + 8 * u), h1 = ld32u(ph + 8 * u + 4);
                const uint32_t lo0 = (l0 >> ns) & 0x0f0f0f0fu, lo1 = (l1 >> ns) & 0x0f0f0f0fu;
                const uint32_t hi0 = ((h0 >> hs) & 0x03030303u) << 4, hi1 = ((h1 >> hs) & 0x03030303u) << 4;
                w0[u] = (int) ((((lo0 | hi0) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
                w1[u] = (int) ((((lo1 | hi1) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
                const int sc = (int) (int8_t) b[192 + n * 8 + (u >> 1) + 2 * qd];
                f1[u] = d * (float) sc;
            }
        } else if constexpr (FMT == 23) {
            const int j = g;
            xb = j;
            const uint8_t* pq = b + 8 + 16 * j;
            const uint16_t sh = *reinterpret_cast<const uint16_t*>(b + 2);
            const int ls = ((b[4 + j / 2] >> (4 * (j & 1))) & 0xf) | (((sh >> (2 * j)) & 3) << 4);
            const float f = __half2float(*reinterpret_cast<const __half*>(b)) * (float) (ls - 32);
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int hl = u >= 2 ? 4 : 0;
                const uint32_t q0 = ld32u(pq + 8 * (u & 1)), q1 = ld32u(pq + 8 * (u & 1) + 4);
                w0[u] = (int) iq4_lut4((q0 >> hl) & 0x0f0f0f0fu);
                w1[u] = (int) iq4_lut4((q1 >> hl) & 0x0f0f0f0fu);
                f1[u] = f;
            }
        } else {
            const int j = g;
            xb = j;
            const uint8_t* pq = b + (FMT == 12 ? 16 : 48) + (j >> 1) * 32;
            const int ns = 4 * (j & 1);
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                uint32_t v0 = (ld32u(pq + 8 * u) >> ns) & 0x0f0f0f0fu, v1 = (ld32u(pq + 8 * u + 4) >> ns) & 0x0f0f0f0fu;
                if constexpr (FMT == 13) {
                    v0 |= ((ld32u(b + 16 + 8 * u) >> j) & 0x01010101u) << 4;
                    v1 |= ((ld32u(b + 16 + 8 * u + 4) >> j) & 0x01010101u) << 4;
                }
                w0[u] = (int) v0; w1[u] = (int) v1;
            }
            const uint32_t s0 = ld32u(b + 4), s1 = ld32u(b + 8), s2 = ld32u(b + 12);
            auto sb8 = [&](int k) -> int {
                const uint32_t ww = k < 4 ? s0 : (k < 8 ? s1 : s2);
                return (int) ((ww >> (8 * (k & 3))) & 0xffu);
            };
            int sc, m;
            if (j < 4) { sc = sb8(j) & 63; m = sb8(j + 4) & 63; }
            else { sc = (sb8(j + 4) & 0xF) | ((sb8(j - 4) >> 6) << 4); m = (sb8(j + 4) >> 4) | ((sb8(j) >> 6) << 4); }
            const float2 dm = __half22float2(*reinterpret_cast<const half2*>(b));
            const float f = dm.x * (float) sc;
#pragma unroll
            for (int u = 0; u < 4; ++u) f1[u] = f;
            f2 = dm.y * (float) m;
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81* xb8 = x + (size_t) c * xs + sb * 8 + xb;
            const int* q = reinterpret_cast<const int*>(xb8->qs);
            const float d8 = __low2float(xb8->ds);
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                if constexpr (FMT == 14) {
                    int s = __builtin_amdgcn_sudot4(true, w0[u], true, q[2 * u], 0, false);
                    s = __builtin_amdgcn_sudot4(true, w1[u], true, q[2 * u + 1], s, false);
                    acc[u][c] = fmaf(f1[u] * d8, (float) s, acc[u][c]);
                } else if constexpr (FMT == 23) {
                    const int s1 = dot2(w0[u], w1[u], q + 2 * u, 0);
                    acc[u][c] = fmaf(d8 * f1[u], (float) s1, acc[u][c]);
                } else {
                    const int s1 = dot2(w0[u], w1[u], q + 2 * u, 0);
                    const int s2 = dot2(0x01010101, 0x01010101, q + 2 * u, 0);
                    acc[u][c] = fmaf(d8, f1[u] * (float) s1 - f2 * (float) s2, acc[u][c]);
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        float v = (acc[0][c] + acc[1][c]) + (acc[2][c] + acc[3][c]);
        v = dpp_x(v, 1); v = dpp_x(v, 2); v = dpp_x(v, 4);
        if (g == 0) y[(size_t) c * n_out + row] = v;
    }
}
template <int FMT, int NC, int UNR, int NSB = 0>
__global__ void __launch_bounds__(256) rdna_kq_kernel_v4(const uint8_t* __restrict__ w, const Q81* __restrict__ x,
                                                         float* __restrict__ y, int n_in, int n_out, const uint8_t* __restrict__ w2,
                                                         float* __restrict__ y2, int n_out2) {
    rdna_kq_body_v4<FMT, NC, UNR, NSB>(blockIdx.x * 32 + (threadIdx.x >> 3), w, x, y, n_in, n_out, w2, y2, n_out2);
}
int g_kq_v = -1;   // rdna_kq_set_v (the bench); -1 = STRATA_RDNA_KQ_V (default off)
int kq_v() {
    static const int env = [] { const char* v = std::getenv("STRATA_RDNA_KQ_V"); return v ? std::atoi(v) : 0; }();
    return g_kq_v >= 0 ? g_kq_v : env;
}
template <int FMT>
bool kq_launch_v4(const uint8_t* wb, const Q81* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s,
                  const uint8_t* w2, float* y2, int n_out2) {
    // 1: by format and width (claude_bench q4, gfx1100, us at 4 / 5 / 6 / 7 / 8 columns, bitwise): Q5_K qkv+z 2048 ->
    // 12288 44.4 / 43.8 / 47.1 / 50.7 / 55.8 -> 28.5 / 29.5 / 32.8 / 35.9 / 39.6 (5); the Q6_K head 2048 -> 248,320 513 /
    // 583 / 696 / 783 / 909 -> 492 (1 at 4) / - / 648 / 678 / 730 (5 from 6; at 1-3 and 5 the wave kernel is faster).
    // 11-15: variant 1-5 everywhere (the bench)
    const int e = kq_v();
    if (e <= 0) return false;
    int v = e > 10 ? e - 10 : 0;
    if (e == 1) {
        if (FMT == 14) v = ncols >= 6 ? 5 : (ncols == 4 ? 1 : 0);
        else v = 5;
        if (v == 5 && n_in != 2048) v = 2;
        if (v == 0) return false;
    }
    const unsigned blocks = (unsigned) ((n_out + (w2 ? n_out2 : 0) + 31) / 32);
#define STRATA_KQV(U, N) switch (ncols) { \
        case 1: rdna_kq_kernel_v4<FMT, 1, U, N><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break; \
        case 2: rdna_kq_kernel_v4<FMT, 2, U, N><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break; \
        case 3: rdna_kq_kernel_v4<FMT, 3, U, N><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break; \
        case 4: rdna_kq_kernel_v4<FMT, 4, U, N><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break; \
        case 5: rdna_kq_kernel_v4<FMT, 5, U, N><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break; \
        case 6: rdna_kq_kernel_v4<FMT, 6, U, N><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break; \
        case 7: rdna_kq_kernel_v4<FMT, 7, U, N><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break; \
        default: rdna_kq_kernel_v4<FMT, 8, U, N><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break; }
    // 1 / 2: the superblock loop unrolled 1 / 2; n_in 2048 only: 3 / 4 / 5 the 8 superblocks unrolled 8 / 4 / 2
    if (n_in == 2048 && v == 3) STRATA_KQV(8, 8) else if (n_in == 2048 && v == 4) STRATA_KQV(4, 8)
    else if (n_in == 2048 && v == 5) STRATA_KQV(2, 8) else if (v == 2) STRATA_KQV(2, 0) else STRATA_KQV(1, 0)
#undef STRATA_KQV
    return true;
}
int g_kq_rows = -1;   // rdna_kq_set_rows (the bench); -1 = STRATA_RDNA_KQ_R
int kq_rows() {
    static const int env = [] { const char* v = std::getenv("STRATA_RDNA_KQ_R"); return v ? std::atoi(v) : 1; }();
    return g_kq_rows >= 0 ? g_kq_rows : env;
}
// rdna3-moe-tuning STRATA_RDNA_MIX: two formats in one launch, each row exactly its own RDNA kernel's (the default unroll:
// IQ4_XS 2 as kq_launch, the rest stock)
template <int F, int NC>
__device__ __forceinline__ void mix_row(int row, const uint8_t* w, const Q81* x, float* y, int n_in, int n_out) {
    if constexpr (F == 14) rdna_q6k_body<NC>(row, w, x, y, n_in, n_out, nullptr, nullptr, 0);
    else rdna_kq_body<F, NC, (F == 23 ? 2 : (NC <= 2 ? 5 : NC <= 4 ? 3 : 2))>(row, w, x, y, n_in, n_out, nullptr, nullptr, 0);
}
template <int F1, int F2, int NC>
__global__ void __launch_bounds__(256) rdna_mix_kernel(const uint8_t* __restrict__ w1, float* __restrict__ y1, int n1,
                                                       const uint8_t* __restrict__ w2, float* __restrict__ y2, int n2,
                                                       const Q81* __restrict__ x, int n_in) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row < n1) mix_row<F1, NC>(row, w1, x, y1, n_in, n1);
    else mix_row<F2, NC>(row - n1, w2, x, y2, n_in, n2);
}
template <int F1, int F2>
void mix_launch(const uint8_t* w1, float* y1, int n1, const uint8_t* w2, float* y2, int n2, const Q81* x, int n_in, int nc, cudaStream_t s) {
    const unsigned blocks = (unsigned) (n1 / 8 + (n2 + 7) / 8);
    switch (nc) {
        case 1: rdna_mix_kernel<F1, F2, 1><<<blocks, 256, 0, s>>>(w1, y1, n1, w2, y2, n2, x, n_in); break;
        case 2: rdna_mix_kernel<F1, F2, 2><<<blocks, 256, 0, s>>>(w1, y1, n1, w2, y2, n2, x, n_in); break;
        case 3: rdna_mix_kernel<F1, F2, 3><<<blocks, 256, 0, s>>>(w1, y1, n1, w2, y2, n2, x, n_in); break;
        case 4: rdna_mix_kernel<F1, F2, 4><<<blocks, 256, 0, s>>>(w1, y1, n1, w2, y2, n2, x, n_in); break;
        default: rdna_mix_kernel<F1, F2, 5><<<blocks, 256, 0, s>>>(w1, y1, n1, w2, y2, n2, x, n_in); break;
    }
}
template <int F1>
bool mix_f2(int t2, const uint8_t* w1, float* y1, int n1, const uint8_t* w2, float* y2, int n2, const Q81* x, int n_in, int nc, cudaStream_t s) {
    switch (t2) {
        case 12: if constexpr (F1 != 12) { mix_launch<F1, 12>(w1, y1, n1, w2, y2, n2, x, n_in, nc, s); return true; } break;
        case 13: if constexpr (F1 != 13) { mix_launch<F1, 13>(w1, y1, n1, w2, y2, n2, x, n_in, nc, s); return true; } break;
        case 14: if constexpr (F1 != 14) { mix_launch<F1, 14>(w1, y1, n1, w2, y2, n2, x, n_in, nc, s); return true; } break;
        case 23: if constexpr (F1 != 23) { mix_launch<F1, 23>(w1, y1, n1, w2, y2, n2, x, n_in, nc, s); return true; } break;
        default: break;
    }
    return false;
}
template <int FMT>
void kq_launch(const uint8_t* wb, const Q81* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s,
               const uint8_t* w2 = nullptr, float* y2 = nullptr, int n_out2 = 0) {
    if constexpr (FMT != 21) if (kq_launch_v4<FMT>(wb, x, y, n_in, n_out, ncols, s, w2, y2, n_out2)) return;   // STRATA_RDNA_KQ_V
    const unsigned blocks = (unsigned) ((n_out + 7) / 8 + (w2 ? (n_out2 + 7) / 8 : 0));
    // rdna3-moe-tuning STRATA_RDNA_KQ_UNR=1-5|10|12 (Q4_K / Q5_K / IQ4_XS, 1-4 columns): superblocks unrolled per loop pass; the
    // same per-lane arithmetic and reduction, so bitwise the default.  Default 2 for IQ4_XS: the stock unroll (5 at 1-2 columns,
    // 3 at 3-4) falls off a cliff at 2 columns on gfx1100 (claude_bench, IQ4_XS 2560->12288: T1-4 24.7 / 56.7 / 29.4 / 33.1 us
    // -> 23.8 / 25.5 / 28.8 / 33.3 at 2; 4 and 5 hit the same cliff at other widths).  =0: the stock unroll.
    static const int unr_env = [] { const char* v = std::getenv("STRATA_RDNA_KQ_UNR"); return v ? std::atoi(v) : -1; }();
    const int unr = unr_env >= 0 ? unr_env : (FMT == 23 ? 2 : 0);
    if constexpr (FMT != 21) if (unr > 0 && ncols <= 4) {
#define STRATA_KQU(U) switch (ncols) { \
            case 1: rdna_kq_kernel<FMT, 1, U><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break; \
            case 2: rdna_kq_kernel<FMT, 2, U><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break; \
            case 3: rdna_kq_kernel<FMT, 3, U><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break; \
            default: rdna_kq_kernel<FMT, 4, U><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break; }
        if (unr >= 12) STRATA_KQU(12) else if (unr >= 10) STRATA_KQU(10) else if (unr == 5) STRATA_KQU(5) else if (unr == 4) STRATA_KQU(4) else if (unr == 3) STRATA_KQU(3) else if (unr == 2) STRATA_KQU(2) else STRATA_KQU(1)
#undef STRATA_KQU
        return;
    }
    if constexpr (FMT == 12 || FMT == 13 || FMT == 23) {
        const int R = kq_rows();
        if (R > 1 && ncols >= 4) {
            const int rows = n_out + (w2 ? n_out2 : 0);
            const unsigned rb = (unsigned) ((rows + 8 * R - 1) / (8 * R));
#define STRATA_KQR(RR) switch (ncols) { \
                case 4: rdna_kq_kernel_r<FMT, 4, RR><<<rb, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break; \
                case 5: rdna_kq_kernel_r<FMT, 5, RR><<<rb, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break; \
                case 6: rdna_kq_kernel_r<FMT, 6, RR><<<rb, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break; \
                case 7: rdna_kq_kernel_r<FMT, 7, RR><<<rb, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break; \
                default: rdna_kq_kernel_r<FMT, 8, RR><<<rb, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break; }
            if (R >= 4) STRATA_KQR(4) else STRATA_KQR(2)
#undef STRATA_KQR
            return;
        }
    }
    switch (ncols) {
        case 1: rdna_kq_kernel<FMT, 1><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 2: rdna_kq_kernel<FMT, 2><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 3: rdna_kq_kernel<FMT, 3><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 4: rdna_kq_kernel<FMT, 4><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 5: rdna_kq_kernel<FMT, 5><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 6: rdna_kq_kernel<FMT, 6><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 7: rdna_kq_kernel<FMT, 7><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        default: rdna_kq_kernel<FMT, 8><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
    }
}
}  // namespace

void rdna_kq_set_rows(int r) { g_kq_rows = r; }
void rdna_kq_set_v(int v) { g_kq_v = v; }
static bool kq_min_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_RDNA_KQ_MIN"); return v == nullptr || v[0] != '0'; }();
    return on;
}
bool rdna_kq_mmvq(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    return rdna_kq_mmvq2(type, w, xq, y, n_in, n_out, ncols, stream, nullptr, nullptr, 0);
}
bool rdna_kq_mmvq2(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream,
                   const void* w2v, float* y2, int n_out2) {
    if (n_in % QK != 0 || ncols < 1 || ncols > 8) return false;
    if (w2v != nullptr && n_out % 8 != 0) return false;
    const auto* w2 = static_cast<const uint8_t*>(w2v);
    const auto* wb = static_cast<const uint8_t*>(w);
    const auto* x = static_cast<const Q81*>(xq);
    cudaStream_t s = (cudaStream_t) stream;
    switch (type) {
        // Q4_K / Q5_K: measured slower than the native wave kernels on gfx1100 - not taken (kept for the bench)
        // rdna3-moe-tuning STRATA_RDNA_KQ_MIN (default on, =0 off): Q4_K from 3 columns, and from 2 on the 6144-wide rows
        // (claude_bench on gfx1100, bitwise the wave kernel: z 2560->6144 T3 28.3 -> 25.4 us, out 6144->2560 T2 24.1 -> 19.4,
        // T3 27.8 -> 21.1; z at T2 even, T1 the wave kernel wins)
        case 12: if (ncols < 4 && std::getenv("STRATA_RDNA_KQ_ALL") == nullptr && !(kq_min_on() && (ncols >= 3 || (ncols == 2 && n_in >= 4096))))
                     return false;
            kq_launch<12>(wb, x, y, n_in, n_out, ncols, s, w2, y2, n_out2); return true;
        case 13: if (ncols < 4 && std::getenv("STRATA_RDNA_KQ_ALL") == nullptr) return false;
            kq_launch<13>(wb, x, y, n_in, n_out, ncols, s, w2, y2, n_out2); return true;
        case 23: kq_launch<23>(wb, x, y, n_in, n_out, ncols, s, w2, y2, n_out2); return true;
        case 21: kq_launch<21>(wb, x, y, n_in, n_out, ncols, s, w2, y2, n_out2); return true;
        default: return false;
    }
}
namespace {
}  // namespace

bool rdna_q6k_enabled() {
    static const bool on = [] { const char* v = std::getenv("STRATA_RDNA_Q6K"); return v != nullptr && v[0] == '1'; }();
    return on;
}

bool rdna_q6k_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    return rdna_q6k_mmvq2(w, xq, y, n_in, n_out, ncols, stream, nullptr, nullptr, 0);
}
bool rdna_q6k_mmvq2(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream,
                    const void* w2v, float* y2, int n_out2) {
    if (n_in % QK != 0 || ncols < 1 || ncols > 8) return false;
    if (w2v != nullptr && n_out % 8 != 0) return false;   // the second matrix starts on a block boundary
    const auto* wb = static_cast<const uint8_t*>(w);
    const auto* w2 = static_cast<const uint8_t*>(w2v);
    const auto* x = static_cast<const Q81*>(xq);
    const unsigned blocks = (unsigned) ((n_out + 7) / 8 + (w2 ? (n_out2 + 7) / 8 : 0));
    cudaStream_t s = (cudaStream_t) stream;
    if (kq_launch_v4<14>(wb, x, y, n_in, n_out, ncols, s, w2, y2, n_out2)) return true;   // STRATA_RDNA_KQ_V
    switch (ncols) {
        case 1: rdna_q6k_kernel<1><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 2: rdna_q6k_kernel<2><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 3: rdna_q6k_kernel<3><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 4: rdna_q6k_kernel<4><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 5: rdna_q6k_kernel<5><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 6: rdna_q6k_kernel<6><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 7: rdna_q6k_kernel<7><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        default: rdna_q6k_kernel<8><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
    }
    return true;
}

// rdna3-moe-tuning STRATA_RDNA_MIX (default on, =0 off): see mix_row.  sweep24 (8K): verify -0.32 ms a window (18.53 -> 18.21);
// quality25: top-1 100%, KL 0.00000, PPL 4.041 vs 4.040 (not bitwise vs the stock Q4_K / Q5_K wave kernels at 1-2 columns)
bool rdna_mix_enabled() {
    static const bool on = [] { const char* v = std::getenv("STRATA_RDNA_MIX"); return v == nullptr || v[0] != '0'; }();
    return on;
}
bool rdna_mmvq_mix(int t1, const void* w1, float* y1, int n1, int t2, const void* w2, float* y2, int n2, const void* xq,
                   int n_in, int ncols, void* stream) {
    if (!rdna_mix_enabled() || t1 == t2 || n_in % QK != 0 || n1 % 8 != 0 || ncols < 1 || ncols > 5) return false;
    const auto* a = static_cast<const uint8_t*>(w1);
    const auto* b = static_cast<const uint8_t*>(w2);
    const auto* x = static_cast<const Q81*>(xq);
    cudaStream_t s = (cudaStream_t) stream;
    switch (t1) {
        case 12: return mix_f2<12>(t2, a, y1, n1, b, y2, n2, x, n_in, ncols, s);
        case 13: return mix_f2<13>(t2, a, y1, n1, b, y2, n2, x, n_in, ncols, s);
        case 14: return mix_f2<14>(t2, a, y1, n1, b, y2, n2, x, n_in, ncols, s);
        case 23: return mix_f2<23>(t2, a, y1, n1, b, y2, n2, x, n_in, ncols, s);
        default: return false;
    }
}
}  // namespace strata::kernels
