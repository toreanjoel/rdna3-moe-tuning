// ncx_dflash2.cu - see ncx_dflash2.hpp
#include "ncx_dflash2.hpp"

#include "strata/kernels/dflash2.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace strata::kernels;

namespace {
constexpr int H = NcxDflash2::H, L = 5, NQ = 16, NKV = 2, HD = 128, INTER = 6144, GROUP = 16, DYN = 4 * H / GROUP, WIN = 2048, RANK = 256;
constexpr float EPS = 1e-6f, THETA = 1e4f;

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { std::fprintf(stderr, "dflash2: %s: %s\n", what, cudaGetErrorString(e)); std::exit(5); }
}
#define DCK(x) ck(x, #x)

__device__ inline float bf2f(uint16_t v) { return __uint_as_float((uint32_t)v << 16); }

__global__ void df2n_meta(int32_t* m, int pos0, int n, int anchor, int pos) {
    const int i = threadIdx.x;
    if (i < 8) m[i] = pos0 + (i < n ? i : n - 1);
    else if (i < 16) m[i] = pos + i - 8;
    else if (i == 16) m[i] = anchor;
    else if (i == 17) m[i] = pos;
}
__global__ void df2n_meta_host(int32_t* m, const int32_t* h) {   // the draft's part of meta from pinned memory: a graph's kernel arguments are fixed
    const int i = threadIdx.x;
    if (i >= 8 && i < 16) m[i] = h[1] + i - 8;
    else if (i == 16) m[i] = h[0];
    else if (i == 17) m[i] = h[1];
}
__global__ void df2n_tap(const uint16_t* __restrict__ in, uint16_t* __restrict__ out, int rows, int k) {
    const int c = blockIdx.x * 256 + threadIdx.x, r = blockIdx.y;
    out[((size_t)r * NcxDflash2::NTAP + k) * H + c] = in[(size_t)r * H + c];
}
__global__ void df2n_expand(const uint16_t* __restrict__ in, float* __restrict__ out) {   // rows of NTAP * H
    const size_t i = (size_t)blockIdx.y * NcxDflash2::NTAP * H + blockIdx.x * 256 + threadIdx.x;
    out[i] = bf2f(in[i]);
}
__global__ void df2n_embed(const uint16_t* __restrict__ e, float* __restrict__ h) {       // row 0: the anchor, rows 1..7: the mask
    const int c = blockIdx.x * 256 + threadIdx.x;
    h[c] = bf2f(e[c]);
    const float m = bf2f(e[H + c]);
    for (int r = 1; r < NcxDflash2::ROWS; ++r) h[(size_t)r * H + c] = m;
}
__global__ void df2n_to_bf16(const float* __restrict__ x, uint16_t* __restrict__ y) {
    const size_t i = (size_t)blockIdx.y * H + blockIdx.x * 256 + threadIdx.x;
    const uint32_t u = __float_as_uint(x[i]);
    y[i] = (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
}  // namespace

const NcxDflash2::Ten& NcxDflash2::find(const std::string& n) const {
    for (const Ten& t : ten) if (t.name == n) return t;
    std::fprintf(stderr, "dflash2: the pack has no %s\n", n.c_str());
    std::exit(5);
}

bool NcxDflash2::load(const std::string& path, int hr, HeadFn hf, std::string& err) {
    head = std::move(hf);
    head_rows = hr;
    if (const char* v = std::getenv("NCX_DF2_KEEP")) keep = std::max(8, std::min(WIN, std::atoi(v)));
    if (const char* v = std::getenv("NCX_DF2_FUSE")) fmask = std::atoi(v);
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open " + path; return false; }
    struct C { std::FILE* f; ~C() { std::fclose(f); } } closer{f};
    uint32_t hd[3];
    if (std::fread(hd, 4, 3, f) != 3 || std::memcmp(hd, "DF2P", 4) != 0 || hd[1] != 1 || hd[2] > (1u << 20)) { err = "not a DF2P v1 pack"; return false; }
    std::string idx(hd[2], ' ');
    if (std::fread(idx.data(), 1, hd[2], f) != hd[2]) { err = "the pack's index is cut short"; return false; }
    const long base = 12 + (long)hd[2];
    int hidden = 0, kv = 0;
    std::string taps;
    for (size_t i = 0; i < idx.size();) {
        const size_t j = idx.find('\n', i);
        if (j == std::string::npos) break;
        const std::string line = idx.substr(i, j - i);
        i = j + 1;
        char a[256], b[64];
        long long r, c, o, n;
        if (std::sscanf(line.c_str(), "cfg %63s %255s", b, a) == 2) {
            const std::string k = b;
            if (k == "hidden") hidden = std::atoi(a);
            else if (k == "kv_heads") kv = std::atoi(a);
            else if (k == "mask_token") mask = std::atoi(a);
            else if (k == "taps") taps = a;
        } else if (std::sscanf(line.c_str(), "t %255s %63s %lld %lld %lld %lld", a, b, &r, &c, &o, &n) == 6) {
            Ten t;
            t.name = a; t.rows = r; t.cols = c; t.off = (uint64_t)o; t.bytes = (uint64_t)n;
            t.q8 = std::string(b) == "q8_0";
            t.host = t.name.find("codebook") != std::string::npos;   // 2 x 128 MiB of which a draft reads ~120 rows: they stay in pinned RAM
            ten.push_back(t);
        }
    }
    if (hidden != H || kv != NKV || taps != "5,21,39,57,72") { err = "the pack is not a NemoChonk DFlash2 drafter with taps 5,21,39,57,72"; return false; }
    auto dev = [&](auto*& p, size_t n) {
        void* q = nullptr;
        if (cudaMalloc(&q, n * sizeof(*p)) != cudaSuccess) { (void)cudaGetLastError(); return false; }
        p = (std::remove_reference_t<decltype(p)>)q;
        vram += n * sizeof(*p);
        DCK(cudaMemset(q, 0, n * sizeof(*p)));
        return true;
    };
    bool ok = true;
    uint64_t mx = 0;
    for (const Ten& t : ten) mx = std::max(mx, t.bytes);
    std::vector<uint8_t> hb(mx);
    void* tmp = nullptr;
    size_t mq = 0;
    for (const Ten& t : ten) if (t.q8) mq = std::max<size_t>(mq, t.bytes);
    if (cudaMalloc(&tmp, mq) != cudaSuccess) { err = "no VRAM"; return false; }
    for (Ten& t : ten) {
        if (fseeko(f, base + (off_t)t.off, SEEK_SET) != 0 || std::fread(hb.data(), 1, t.bytes, f) != t.bytes) { err = "the pack is shorter than its index"; ok = false; break; }
        if (t.host) {
            void* p = nullptr;
            DCK(cudaHostAlloc(&p, t.bytes, cudaHostAllocMapped));
            std::memcpy(p, hb.data(), t.bytes);
            void* d = nullptr;
            DCK(cudaHostGetDevicePointer(&d, p, 0));
            t.p = (uint8_t*)d;
            continue;
        }
        if (!dev(t.p, t.bytes + 256)) { err = "no VRAM"; ok = false; break; }
        if (t.q8) {
            DCK(cudaMemcpy(tmp, hb.data(), t.bytes, cudaMemcpyHostToDevice));
            df2_q8_tile(tmp, t.p, t.p + t.rows * t.cols, (int)t.cols, t.rows * t.cols / 32, nullptr);
            DCK(cudaDeviceSynchronize());
        } else {
            DCK(cudaMemcpy(t.p, hb.data(), t.bytes, cudaMemcpyHostToDevice));
        }
    }
    cudaFree(tmp);
    if (!ok) return false;
    const size_t B = ROWS;
    ok = dev(d_tap, (size_t)keep * NTAP * H) && dev(d_tapf, B * NTAP * H) && dev(d_fcy, B * H) && dev(d_kc, B * NKV * HD) && dev(d_vc, B * NKV * HD) && dev(d_h, B * H) && dev(d_xn, B * H) &&
         dev(d_dyn, B * DYN) && dev(d_q, B * NQ * HD) && dev(d_qn, B * NQ * HD) && dev(d_k, B * NKV * HD) && dev(d_v, B * NKV * HD) && dev(d_kblk, B * NKV * HD) && dev(d_o, B * H) &&
         dev(d_gate, B * INTER) && dev(d_up, B * INTER) && dev(d_mlp, B * H) && dev(d_part, (size_t)kDf2MaxChunks * 8 * 32 * 130) && dev(d_fn, B * H) &&
         dev(d_logits, (size_t)DRAFTS * head_rows) && dev(d_topv, DRAFTS * 16) && dev(d_topt, DRAFTS * 16) && dev(d_hsel, DRAFTS * RANK) && dev(d_rt, 2 * B * 128) && dev(d_hrows, B * H) &&
         dev(d_meta, 32) && dev(d_tscr, (size_t)DRAFTS * kDf2TopBlocks * kDf2TopK * 2) && dev(d_cnt, 512);
    for (int i = 0; ok && i < 2; ++i) ok = dev(d_xq[i], (size_t)NTAP * H * 8 + 4096) && dev(d_xd[i], (size_t)NTAP * H / 32 * 8 + 64);
    for (int l = 0; ok && l < L; ++l) ok = dev(d_kring[l], (size_t)RING * NKV * HD) && dev(d_vring[l], (size_t)RING * NKV * HD);
    if (!ok) { err = "no VRAM for the buffers"; return false; }
    void *h = nullptr, *d = nullptr;
    DCK(cudaHostAlloc(&h, 2 * H * 2, cudaHostAllocMapped));
    DCK(cudaHostGetDevicePointer(&d, h, 0));
    h_emb = (uint16_t*)h; m_emb = (uint16_t*)d;
    DCK(cudaHostAlloc(&h, 64 * 4, cudaHostAllocMapped));
    DCK(cudaHostGetDevicePointer(&d, h, 0));
    h_out = (int32_t*)h; m_out = (int32_t*)d;
    if (!df2_attention_supported(NKV, NQ / NKV) || !df2_fused_supported(H, H, GROUP, INTER)) { err = "this build lacks the drafter's kernels"; return false; }
    return true;
}

void NcxDflash2::set_mask_embedding(const uint16_t* row) { std::memcpy(h_emb + H, row, H * 2); }

void NcxDflash2::tap(int k, const uint16_t* rows, int T, void* stream) {
    const int n = std::min(T, keep);
    df2n_tap<<<dim3(H / 256, n), 256, 0, (cudaStream_t)stream>>>(rows + (size_t)(T - n) * H, d_tap, n, k);
}

void NcxDflash2::begin(const std::vector<int>& ids, int reused) {
    floor_ = std::max(floor_, (int)seq.size() - RING);   // older rows were overwritten
    int c = 0;
    while (c < reused && c < (int)seq.size() && seq[(size_t)c] == ids[(size_t)c]) ++c;
    if (c < reused || floor_ > reused) floor_ = reused;
    if (reused == 0) floor_ = 0;
    seq.assign(ids.begin(), ids.begin() + reused);
}

void NcxDflash2::record_context(int n, void* st) {
    df2_rope_table(d_meta, n, THETA, d_rt, st);
    df2_quant_rows(d_tapf, NTAP * H, n, d_xq[0], d_xd[0], st);
    const Df2Mat fc{find("fc.weight").p, d_fcy, H};
    df2_gemm(&fc, 1, d_xq[0], d_xd[0], NTAP * H, n, st);
    df2_rms_quant(d_fcy, f32("hidden_norm.weight"), nullptr, n, H, EPS, d_xq[0], d_xd[0], st);
    for (int l = 0; l < L; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".self_attn.";
        const Df2Mat m[2] = {{find(p + "k_proj.weight").p, d_kc, NKV * HD}, {find(p + "v_proj.weight").p, d_vc, NKV * HD}};
        if (fmask & 8) {
            df2_gemm_kv_ring(m[0], m[1], d_xq[0], d_xd[0], H, n, f32(p + "k_norm.weight"), d_meta, d_rt, d_kring[l], d_vring[l], RING, EPS, d_cnt + 256, st);
        } else {
            df2_gemm(m, 2, d_xq[0], d_xd[0], H, n, st);
            df2_kv_ring(d_kc, d_vc, f32(p + "k_norm.weight"), d_meta, d_rt, d_kring[l], d_vring[l], RING, n, NKV, EPS, st);
        }
    }
}

void NcxDflash2::commit(const int* toks, int n, int T, int pos0, void* stream) {
    if ((int)seq.size() != pos0) {   // rows this drafter never saw
        floor_ = pos0;
        seq.resize((size_t)pos0, -1);
    }
    seq.insert(seq.end(), toks, toks + n);
    const int first = std::max(0, T - keep);   // the first row d_tap holds
    if (first > 0) floor_ = std::max(floor_, pos0 + first);
    for (int r = first; r < n; r += ROWS) {
        const int m = std::min(ROWS, n - r);
        df2n_meta<<<1, 32, 0, (cudaStream_t)stream>>>(d_meta, pos0 + r, m, 0, 0);
        df2n_expand<<<dim3(NTAP * H / 256, m), 256, 0, (cudaStream_t)stream>>>(d_tap + (size_t)(r - first) * NTAP * H, d_tapf);
        record_context(m, stream);
    }
}

void NcxDflash2::draft(int anchor, const uint16_t* emb, int pos, void* st, int* toks, float* probs) {
    ++rounds;
    std::memcpy(h_emb, emb, H * 2);
    h_out[48] = anchor;
    h_out[49] = pos;
    static const bool use_graph = std::getenv("NCX_DF2_GRAPH") && std::atoi(std::getenv("NCX_DF2_GRAPH")) != 0;
    const int window = floor_ > std::max(0, pos - WIN + 1) ? std::max(1, pos - floor_ + 1) : WIN;
    if (use_graph && window == WIN) {
        if (!graph) {
            cudaGraph_t g = nullptr;
            cudaGraphExec_t x = nullptr;
            DCK(cudaStreamSynchronize((cudaStream_t)st));
            DCK(cudaStreamBeginCapture((cudaStream_t)st, cudaStreamCaptureModeThreadLocal));
            record_draft(window, st);
            DCK(cudaStreamEndCapture((cudaStream_t)st, &g));
            DCK(cudaGraphInstantiate(&x, g, 0));
            cudaGraphDestroy(g);
            graph = x;
        }
        DCK(cudaGraphLaunch((cudaGraphExec_t)graph, (cudaStream_t)st));
    } else record_draft(window, st);
    static const bool tm = std::getenv("NCX_DF2_TIME") != nullptr;
    const double t0 = tm ? now() : 0;
    DCK(cudaStreamSynchronize((cudaStream_t)st));
    if (tm) wait_ms += 1e3 * (now() - t0);
    for (int i = 0; i < DRAFTS; ++i) { toks[i] = ((volatile int32_t*)h_out)[i]; probs[i] = ((volatile float*)h_out)[16 + i]; }
}

void NcxDflash2::record_draft(int window, void* st) {
    const int B = ROWS;
    float* rt = d_rt + B * 128;
    df2n_meta_host<<<1, 32, 0, (cudaStream_t)st>>>(d_meta, m_out + 48);
    df2_rope_table(d_meta + 8, B, THETA, rt, st);
    df2n_embed<<<H / 256, 256, 0, (cudaStream_t)st>>>(m_emb, d_h);
    df2_rms_quant(d_h, f32("layers.0.input_layernorm.weight"), d_xn, B, H, EPS, d_xq[0], d_xd[0], st);
    auto mat = [&](const std::string& n, float* y) { const Ten& t = find(n); return Df2Mat{t.p, y, (int)t.rows}; };
    for (int l = 0; l < L; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".", a = p + "self_attn.";
        const float *ba = f32(p + "attention_conv.base_kernel"), *bm = f32(p + "mlp_conv.base_kernel");
        auto conv_in = [&](const std::string& name, const float* base) {   // 0 -> 1
            const Df2Mat m = mat(name, d_dyn);
            if (fmask & 1) df2_gemm_conv_quant(m, d_xq[0], d_xd[0], H, d_xn, base, H, GROUP, d_xq[1], d_xd[1], st);
            else { df2_gemm(&m, 1, d_xq[0], d_xd[0], H, B, st); df2_conv_quant(d_xn, d_dyn, DYN, base, B, H, GROUP, d_xq[1], d_xd[1], st); }
        };
        conv_in(p + "attention_conv.kernel_projection.weight", ba);
        const Df2Mat q[3] = {mat(a + "q_proj.weight", d_q), mat(a + "k_proj.weight", d_k), mat(a + "v_proj.weight", d_v)};
        if (fmask & 2) df2_gemm_qkv_norm_rope(q[0], q[1], q[2], d_xq[1], d_xd[1], H, f32(a + "q_norm.weight"), f32(a + "k_norm.weight"), rt, d_qn, d_kblk, EPS, d_cnt, st);
        else { df2_gemm(q, 3, d_xq[1], d_xd[1], H, B, st); df2_norm_rope_qk(d_q, d_k, f32(a + "q_norm.weight"), f32(a + "k_norm.weight"), rt, d_qn, d_kblk, B, NQ, NKV, EPS, st); }
        df2_attention_gqa(NKV, NQ / NKV, d_qn, d_kring[l], d_vring[l], d_kblk, d_v, d_meta + 17, RING, window, d_part, d_xq[0], d_xd[0], st);
        const Df2Mat o = mat(a + "o_proj.weight", d_o);
        df2_gemm(&o, 1, d_xq[0], d_xd[0], NQ * HD, B, st);
        df2_conv_rms_quant(d_o, d_dyn + DYN / 2, DYN, ba + 2 * H, d_h, f32(p + "post_attention_layernorm.weight"), d_xn, B, H, GROUP, EPS, d_xq[0], d_xd[0], st);
        conv_in(p + "mlp_conv.kernel_projection.weight", bm);
        const Df2Mat g[2] = {mat(p + "mlp.gate_proj.weight", d_gate), mat(p + "mlp.up_proj.weight", d_up)};
        df2_gemm(g, 2, d_xq[1], d_xd[1], H, B, st);
        df2_swiglu_quant(d_gate, d_up, B, INTER, d_xq[0], d_xd[0], st);
        const Df2Mat w = mat(p + "mlp.down_proj.weight", d_mlp);
        df2_gemm(&w, 1, d_xq[0], d_xd[0], INTER, B, st);
        const bool last = l + 1 == L;
        df2_conv_rms_quant(d_mlp, d_dyn + DYN / 2, DYN, bm + 2 * H, d_h, f32(last ? std::string("norm.weight") : "layers." + std::to_string(l + 1) + ".input_layernorm.weight"),
                           last ? d_fn : d_xn, B, H, GROUP, EPS, d_xq[0], d_xd[0], st);
    }
    df2n_to_bf16<<<dim3(H / 256, DRAFTS), 256, 0, (cudaStream_t)st>>>(d_fn + H, d_hrows);
    head(d_hrows, DRAFTS, d_logits);
    df2_topk(d_logits, head_rows, nullptr, DRAFTS, d_tscr, d_topv, d_topt, st);
    df2_quant_rows(d_fn + H, H, DRAFTS, d_xq[0], d_xd[0], st);
    const Df2Mat s = mat("candidate_selector.hidden_projection.weight", d_hsel);
    df2_gemm(&s, 1, d_xq[0], d_xd[0], H, DRAFTS, st);
    df2_select(d_hsel, d_topv, d_topt, (const uint16_t*)find("candidate_selector.predecessor_codebook").p, (const uint16_t*)find("candidate_selector.successor_codebook").p, RANK, DRAFTS,
               d_meta + 16, m_out, (float*)(m_out + 16), st);
}
