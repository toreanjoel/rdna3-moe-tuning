// ncx_dflash2.hpp - a DFlash2 block drafter for NemoChonk (tlwu/NemoChonk-Nano-95B-A7B-DFlash2, packed by tools/dflash2_pack.py), on the kernels of the Qwen4
// engine's drafter (src/kernels/cuda/dflash2.cu). One pass proposes 7 tokens: the block is causal, so 8 of the drafter's 16 rows give its first 7 drafts.
//
// The target's readouts (the normalized mixer inputs of blocks 3, 12, 22, 32 and the final hidden) of every committed row go through `fc` into a 2,048-token
// K/V ring; a draft reads the ring and the block. The output head and the embedding are the target's own. Everything runs on the caller's stream.
#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

struct NcxDflash2 {
    static constexpr int H = 3072, ROWS = 8, DRAFTS = 7, RING = 2064, NTAP = 5;
    // head(rows bf16 [n][H], n, logits [n][head_rows]) on the stream
    using HeadFn = std::function<void(const uint16_t* rows, int n, float* logits)>;

    bool load(const std::string& pack, int head_rows, HeadFn head, std::string& err);
    size_t vram_bytes() const { return vram; }
    int tap_of_block(int block) const { return block == 3 ? 0 : block == 12 ? 1 : block == 22 ? 2 : block == 32 ? 3 : -1; }

    void set_mask_embedding(const uint16_t* row);
    // the forward's hook: rows [T][H] bf16 of tap k (4 = the final hidden); of a long prompt chunk only the last `keep` rows are kept
    void tap(int k, const uint16_t* rows, int T, void* stream);
    // a request: `reused` positions of `ids` are already in the engine's state
    void begin(const std::vector<int>& ids, int reused);
    // the first n rows of the last forward (T rows, the first at position pos0) are committed: toks[0..n) are their tokens
    void commit(const int* toks, int n, int T, int pos0, void* stream);
    // drafts after `anchor`, the token at position pos (not fed yet); needs every position < pos committed. Waits for the stream
    void draft(int anchor, const uint16_t* anchor_emb, int pos, void* stream, int* toks, float* probs);

    // --- state ---
    struct Ten { std::string name; int64_t rows = 0, cols = 0; uint64_t off = 0, bytes = 0; bool q8 = false, host = false; uint8_t* p = nullptr; };
    std::vector<Ten> ten;
    size_t vram = 0;
    int keep = 2048, head_rows = 0, mask = 0, fmask = 11;
    HeadFn head;
    std::vector<int> seq;   // the tokens whose rows the ring holds (position = index)
    int floor_ = 0;         // rows below this position are not this session's
    uint64_t rounds = 0;
    const Ten& find(const std::string& n) const;
    const float* f32(const std::string& n) const { return (const float*)find(n).p; }
    void record_context(int n, void* st);
    void record_draft(int window, void* st);
    void* graph = nullptr;   // NCX_DF2_GRAPH=1: the draft as one captured graph
    double wait_ms = 0;      // NCX_DF2_TIME: time spent waiting for drafts (the rest of a draft is launching)

    uint16_t* d_tap = nullptr;   // [keep][NTAP][H] bf16
    float *d_tapf = nullptr, *d_fcy = nullptr, *d_kc = nullptr, *d_vc = nullptr, *d_h = nullptr, *d_xn = nullptr, *d_dyn = nullptr, *d_q = nullptr, *d_qn = nullptr, *d_k = nullptr,
          *d_v = nullptr, *d_kblk = nullptr, *d_o = nullptr, *d_gate = nullptr, *d_up = nullptr, *d_mlp = nullptr, *d_part = nullptr, *d_fn = nullptr, *d_logits = nullptr, *d_topv = nullptr,
          *d_hsel = nullptr, *d_xd[2] = {}, *d_rt = nullptr, *d_kring[8] = {}, *d_vring[8] = {};
    uint8_t* d_xq[2] = {};
    uint16_t* d_hrows = nullptr;
    int32_t *d_meta = nullptr, *d_topt = nullptr;   // meta: [0..7] context positions, [8..15] block positions, [16] anchor, [17] its position
    uint32_t *d_tscr = nullptr, *d_cnt = nullptr;
    uint16_t *h_emb = nullptr, *m_emb = nullptr;    // pinned: the anchor's and the mask's embedding rows
    int32_t *h_out = nullptr, *m_out = nullptr;     // pinned: 7 tokens, at +16 their probabilities
};
