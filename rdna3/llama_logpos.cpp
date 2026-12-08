// rdna3/llama_logpos.cpp - llama.cpp's side of a teacher-forced comparison with Strata (docs/UNSLOTH_Q4.md "Quality:
// against llama.cpp on the same file"): every segment of a quant_quality ids file through llama.cpp in one batch, and per
// position the row Strata's STRATA_LOGPOS writes (src/core/verify.cpp window_logprobs), so
//     tools/quant_quality.py compare LLAMA.tsv STRATA.tsv
// reports top-1 agreement, KL(llama.cpp || Strata) over llama.cpp's top 64 and both perplexities.
//
//   build: g++ -O2 -std=c++17 rdna3/llama_logpos.cpp -I$L/include -I$L/ggml/include -L$L/build/bin -lllama \
//              -Wl,-rpath,$L/build/bin -o rdna3/llama_logpos          (L = the llama.cpp checkout)
//   run:   rdna3/llama_logpos MODEL.gguf data/quant_quality/v1/set.ids.json OUT.tsv [topk 64] [extra 248046]
// Row: pos  target  logp(target)  argmax  logp(argmax)  argmax==target  logp(extra)  logp(target | not extra)  id:logp x K
// Position t scores the segment's token t + 1 (the last token has no target and is not written). Writes OUT.tsv.seg.json.
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

// the minimal JSON reading this needs: {"segments": [{"name": "...", "ids": [..]}, ...]}
static std::vector<std::pair<std::string, std::vector<int32_t>>> read_ids(const char* path) {
    std::ifstream f(path);
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string s = ss.str();
    std::vector<std::pair<std::string, std::vector<int32_t>>> out;
    size_t at = 0;
    while ((at = s.find("\"name\"", at)) != std::string::npos) {
        const size_t q0 = s.find('"', s.find(':', at) + 1), q1 = s.find('"', q0 + 1);
        const std::string name = s.substr(q0 + 1, q1 - q0 - 1);
        const size_t ids = s.find("\"ids\"", q1), b0 = s.find('[', ids), b1 = s.find(']', b0);
        std::vector<int32_t> v;
        std::stringstream list(s.substr(b0 + 1, b1 - b0 - 1));
        for (std::string tok; std::getline(list, tok, ',');) v.push_back((int32_t) std::stol(tok));
        out.emplace_back(name, v);
        at = b1;
    }
    return out;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s MODEL.gguf IDS.json OUT.tsv [topk] [extra_id]\n", argv[0]);
        return 2;
    }
    const int topk = argc > 4 ? std::atoi(argv[4]) : 64;
    const int32_t extra = argc > 5 ? (int32_t) std::atoi(argv[5]) : 248046;
    const auto segs = read_ids(argv[2]);
    size_t longest = 0;
    for (const auto& s : segs) longest = std::max(longest, s.second.size());
    if (segs.empty()) { std::fprintf(stderr, "no segments in %s\n", argv[2]); return 1; }

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    llama_model* model = llama_model_load_from_file(argv[1], mp);
    if (!model) { std::fprintf(stderr, "cannot load %s\n", argv[1]); return 1; }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) (longest + 64);
    cp.n_batch = cp.n_ubatch = (uint32_t) (longest + 64);
    llama_context* ctx = llama_init_from_model(model, cp);
    if (!ctx) { std::fprintf(stderr, "cannot create a context\n"); return 1; }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    std::FILE* out = std::fopen(argv[3], "w");
    std::string segjson = "{\"segments\": [";
    long line = 0;
    std::vector<int32_t> order((size_t) n_vocab);
    for (size_t si = 0; si < segs.size(); ++si) {
        const auto& [name, ids] = segs[si];
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_batch b = llama_batch_init((int32_t) ids.size(), 0, 1);
        for (size_t i = 0; i < ids.size(); ++i) {
            b.token[i] = ids[i];
            b.pos[i] = (llama_pos) i;
            b.n_seq_id[i] = 1;
            b.seq_id[i][0] = 0;
            b.logits[i] = 1;
        }
        b.n_tokens = (int32_t) ids.size();
        if (llama_decode(ctx, b) != 0) { std::fprintf(stderr, "%s: decode failed\n", name.c_str()); return 1; }
        const long first = line;
        for (size_t t = 0; t + 1 < ids.size(); ++t) {
            const float* row = llama_get_logits_ith(ctx, (int32_t) t);
            const int32_t tgt = ids[t + 1];
            int top = 0;
            for (int v = 1; v < n_vocab; ++v) if (row[v] > row[top]) top = v;
            const double maxv = row[top];
            double sum = 0.0, sum_without = 0.0;
            for (int v = 0; v < n_vocab; ++v) {
                const double e = std::exp((double) row[v] - maxv);
                sum += e;
                if (v != extra) sum_without += e;
            }
            const double lse = maxv + std::log(sum);
            const double ex = (double) row[extra] - lse;
            const double without = tgt != extra && sum_without > 0.0 ? (double) row[tgt] - (maxv + std::log(sum_without)) : NAN;
            std::fprintf(out, "%zu\t%d\t%.9f\t%d\t%.9f\t%d\t%.9f\t%.9f", t, (int) tgt, (double) row[tgt] - lse, top,
                         maxv - lse, (int) (top == tgt), ex, without);
            for (int v = 0; v < n_vocab; ++v) order[(size_t) v] = v;
            std::partial_sort(order.begin(), order.begin() + topk, order.end(),
                              [&](int32_t a, int32_t c) { return row[a] > row[c]; });
            for (int j = 0; j < topk; ++j) std::fprintf(out, "\t%d:%.6f", order[(size_t) j], (double) row[order[(size_t) j]] - lse);
            std::fprintf(out, "\n");
            ++line;
        }
        llama_batch_free(b);
        segjson += std::string(si ? ", " : "") + "{\"name\": \"" + name + "\", \"first_line\": " + std::to_string(first) +
                   ", \"end_line\": " + std::to_string(line) + "}";
        std::fprintf(stderr, "%s: %zu positions\n", name.c_str(), ids.size() - 1);
    }
    std::fclose(out);
    segjson += "], \"engine\": \"llama.cpp\"}\n";
    std::ofstream(std::string(argv[3]) + ".seg.json") << segjson;
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
