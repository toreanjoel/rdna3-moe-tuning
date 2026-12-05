// rdna3/dflash/taps.cpp - DFlash2 acceptance study, part 2: llama.cpp's greedy answers and the drafter's inputs.
// For every segment of a prompts.json (rdna3/dflash/prompts.py): greedy-decode up to N tokens (temperature 0, stops at
// end of generation), then run prompt + answer through the model again in one teacher-forced pass and keep, at every
// position, the attention hyper-connection mix ("hc_mixed", the first of the two per layer) of layers 20, 24, 28, 32
// and 36: the five taps DFlash2 reads (its target_layer_ids 19..35 + 1, as qwengine's dflash_capture_tap).
//
//   build: g++ -O2 -std=c++17 rdna3/dflash/taps.cpp -I$L/include -I$L/ggml/include -L$L/build/bin -lllama -lggml \
//              -lggml-base -Wl,-rpath,$L/build/bin -o rdna3/dflash/taps              (L = the llama.cpp checkout)
//   run:   rdna3/dflash/taps MODEL.gguf prompts.json OUTDIR [n_gen 512]
// Writes OUTDIR/<name>.tok (int32: prompt then answer), OUTDIR/<name>.taps (f16 [T][5][2048]), OUTDIR/index.json.
#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

struct Seg { std::string name, kind; std::vector<int32_t> ids; };

static std::vector<Seg> read_segments(const char* path) {
    std::ifstream f(path);
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string s = ss.str();
    std::vector<Seg> out;
    size_t at = 0;
    auto str_field = [&](const char* key, size_t from) {
        const size_t k = s.find(key, from), q0 = s.find('"', s.find(':', k) + 1), q1 = s.find('"', q0 + 1);
        return std::make_pair(s.substr(q0 + 1, q1 - q0 - 1), q1);
    };
    while ((at = s.find("\"name\"", at)) != std::string::npos) {
        Seg g;
        size_t end;
        std::tie(g.name, end) = str_field("\"name\"", at);
        std::tie(g.kind, end) = str_field("\"kind\"", at);
        const size_t ids = s.find("\"ids\"", at), b0 = s.find('[', ids), b1 = s.find(']', b0);
        std::stringstream list(s.substr(b0 + 1, b1 - b0 - 1));
        for (std::string tok; std::getline(list, tok, ',');) g.ids.push_back((int32_t) std::stol(tok));
        out.push_back(g);
        at = b1;
    }
    return out;
}

static const int kTapLayers[5] = {20, 24, 28, 32, 36};
static const int kEmbd = 2048;

struct Capture {
    bool on = false;
    std::map<int, int> seen;                   // layer -> hc_mixed tensors seen (even = attention mix, odd = ffn mix)
    std::vector<std::vector<float>> rows{5};  // per tap: [T][2048]
};

static int tap_slot(const char* name) {
    if (strncmp(name, "hc_mixed-", 9) != 0) return -1;
    char want[32];
    for (int s = 0; s < 5; ++s) {
        snprintf(want, sizeof want, "hc_mixed-%d", kTapLayers[s]);
        if (strcmp(name, want) == 0) return s;   // not the "(reshaped)" views
    }
    return -1;
}

static bool cb_eval(struct ggml_tensor* t, bool ask, void* user) {
    auto* c = (Capture*) user;
    const int slot = c->on ? tap_slot(t->name) : -1;
    if (ask) return slot >= 0;
    if (slot < 0) return true;
    const int il = kTapLayers[slot];
    if (c->seen[il]++ % 2 != 0) return true;   // the ffn mix of the same layer
    if (t->type != GGML_TYPE_F32 || t->ne[0] != kEmbd) {
        fprintf(stderr, "unexpected %s: type %d ne0 %lld\n", t->name, (int) t->type, (long long) t->ne[0]);
        exit(1);
    }
    const size_t n = ggml_nelements(t);
    std::vector<float> buf(n);
    ggml_backend_tensor_get(t, buf.data(), 0, n * sizeof(float));
    c->rows[slot].insert(c->rows[slot].end(), buf.begin(), buf.end());
    return true;
}

static int argmax(const float* v, int n) {
    int b = 0;
    for (int i = 1; i < n; ++i) if (v[i] > v[b]) b = i;
    return b;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s MODEL.gguf prompts.json OUTDIR [n_gen 512]\n", argv[0]);
        return 1;
    }
    const std::string outdir = argv[3];
    const int n_gen = argc > 4 ? atoi(argv[4]) : 512;
    auto segs = read_segments(argv[2]);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    llama_model* model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    const llama_vocab* vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    Capture cap;
    auto cp = llama_context_default_params();
    cp.n_ctx = 8192;
    cp.n_batch = 8192;
    cp.n_ubatch = 512;
    cp.cb_eval = cb_eval;
    cp.cb_eval_user_data = &cap;
    llama_context* ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    llama_batch batch = llama_batch_init(8192, 0, 1);
    auto run = [&](const std::vector<int32_t>& toks, int pos0, bool last_logits_only) {
        batch.n_tokens = 0;
        for (size_t i = 0; i < toks.size(); ++i) {
            batch.token[i] = toks[i];
            batch.pos[i] = pos0 + (int) i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = last_logits_only ? (i + 1 == toks.size()) : 1;
            batch.n_tokens++;
        }
        if (llama_decode(ctx, batch) != 0) { fprintf(stderr, "decode failed\n"); exit(1); }
    };
    std::string index = "{\"segments\": [";
    for (size_t si = 0; si < segs.size(); ++si) {
        const Seg& g = segs[si];
        // 1. greedy answer
        llama_memory_clear(llama_get_memory(ctx), true);
        cap.on = false;
        std::vector<int32_t> all = g.ids;
        run(g.ids, 0, true);
        for (int k = 0; k < n_gen; ++k) {
            const int t = argmax(llama_get_logits_ith(ctx, -1), n_vocab);
            all.push_back(t);
            if (llama_vocab_is_eog(vocab, t)) break;
            run({t}, (int) all.size() - 1, true);
        }
        // 2. teacher-forced pass over prompt + answer with the taps captured
        llama_memory_clear(llama_get_memory(ctx), true);
        cap.on = true;
        cap.seen.clear();
        for (auto& r : cap.rows) r.clear();
        run(all, 0, true);
        cap.on = false;
        const size_t T = all.size();
        for (int s = 0; s < 5; ++s) {
            if (cap.rows[s].size() != T * kEmbd) {
                fprintf(stderr, "%s: tap %d has %zu rows, expected %zu\n", g.name.c_str(), s, cap.rows[s].size() / kEmbd, T);
                return 1;
            }
        }
        std::vector<ggml_fp16_t> out(T * 5 * kEmbd);
        for (size_t t = 0; t < T; ++t)
            for (int s = 0; s < 5; ++s)
                ggml_fp32_to_fp16_row(cap.rows[s].data() + t * kEmbd, out.data() + (t * 5 + s) * kEmbd, kEmbd);
        FILE* f = fopen((outdir + "/" + g.name + ".taps").c_str(), "wb");
        fwrite(out.data(), sizeof(ggml_fp16_t), out.size(), f);
        fclose(f);
        f = fopen((outdir + "/" + g.name + ".tok").c_str(), "wb");
        fwrite(all.data(), sizeof(int32_t), all.size(), f);
        fclose(f);
        char line[512];
        snprintf(line, sizeof line, "%s{\"name\": \"%s\", \"kind\": \"%s\", \"n_prompt\": %zu, \"n_total\": %zu}",
                 si ? ", " : "", g.name.c_str(), g.kind.c_str(), g.ids.size(), T);
        index += line;
        fprintf(stderr, "%-28s prompt %5zu answer %4zu\n", g.name.c_str(), g.ids.size(), T - g.ids.size());
    }
    index += "]}\n";
    std::ofstream(outdir + "/index.json") << index;
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
