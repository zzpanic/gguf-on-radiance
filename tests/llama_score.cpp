/* llama_score -- llama.cpp's log-probabilities for given tokens at given steps, for tests/kld_decode.py.
 *   llama_score MODEL.gguf SEQS.txt SCORES.txt [CPU_EXPERT_LAYERS=6] [WARM_FILE]
 * MODEL.gguf,TABLE.gguf: a model whose lookup table is a file of its own (Hy4.1-flash; what llama.cpp calls --ple).
 * SCORE_STEPS=1: the reply one token at a time, as a server writes it. That is also the control for llama.cpp's own spread: in batches it
 *   copies experts kept in RAM to the card, so another CPU_EXPERT_LAYERS gives the same bits; a token at a time they run on the CPU.
 * SEQS.txt: "S n_prompt n_text", the tokens, then for each text token "n id..." . SCORES.txt: a line a text token, the likeliest token
 * and the log-probability of each id, over the whole vocabulary, given everything before it.
 * The n-gram table stays in mapped host memory, as do the experts of the first CPU_EXPERT_LAYERS layers (the rest must fit on the
 * card). WARM_FILE is read once after loading: the table's lookups are random, far too slow from a hard disk.
 * LLAMA_LIBS=the prebuilt llama.cpp's folder: its backends are found there. Build against a prebuilt llama.cpp and headers of the same version (docs/KL.md). */
#include "ggml-backend.h"
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: llama_score MODEL SEQS SCORES [CPU_EXPERT_LAYERS] [WARM_FILE]\n"); return 1; }
    const int cpu_layers = argc > 4 ? std::atoi(argv[4]) : 6;
    ggml_backend_load_all_from_path(std::getenv("LLAMA_LIBS"));      /* unset: beside this program */
    llama_backend_init();
    std::vector<std::string> pat = { "ngram", "per_layer_token_embd" };
    for (int i = 0; i < cpu_layers; ++i) pat.push_back("blk\\." + std::to_string(i) + "\\.ffn_.*_exps");
    std::vector<llama_model_tensor_buft_override> ov;
    for (auto& p : pat) ov.push_back({ p.c_str(), ggml_backend_cpu_buffer_type() });
    ov.push_back({ nullptr, nullptr });
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    mp.tensor_buft_overrides = ov.data();
    std::vector<std::string> files; std::string list = argv[1];
    for (size_t a = 0, b; a <= list.size(); a = b + 1) { b = std::min(list.find(',', a), list.size()); files.push_back(list.substr(a, b - a)); }
    std::vector<const char*> paths; for (auto& f : files) paths.push_back(f.c_str());
    llama_model* lm = files.size() > 1 ? llama_model_load_from_splits(paths.data(), paths.size(), mp) : llama_model_load_from_file(argv[1], mp);
    if (!lm) { std::fprintf(stderr, "cannot load %s\n", argv[1]); return 1; }
    if (argc > 5) {
        const time_t t = time(nullptr);
        FILE* f = std::fopen(argv[5], "rb");
        if (!f) { std::fprintf(stderr, "cannot read %s\n", argv[5]); return 1; }
        std::vector<char> b(16 << 20);
        while (std::fread(b.data(), 1, b.size(), f) == b.size()) {}
        std::fclose(f);
        std::fprintf(stderr, "warmed in %lld s\n", (long long)(time(nullptr) - t));
    }
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(lm));
    const int kBatch = 512;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 4096; cp.n_batch = kBatch; cp.n_ubatch = kBatch; cp.n_seq_max = 1;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    llama_context* ctx = llama_init_from_model(lm, cp);
    if (!ctx) { std::fprintf(stderr, "cannot create the context\n"); return 1; }
    std::ifstream in(argv[2]);
    FILE* out = std::fopen(argv[3], "w");
    if (!in || !out) { std::fprintf(stderr, "cannot open the sequences or the scores\n"); return 1; }
    llama_batch batch = llama_batch_init(kBatch, 0, 1);      /* deprecated for llama_batch_ext_init; still right */
    const bool steps = std::getenv("SCORE_STEPS") != nullptr;
    std::string s;
    int np, nt, seq = 0;
    long long done = 0;
    const time_t t0 = time(nullptr);
    while (in >> s >> np >> nt) {
        const int n = np + nt;
        if (s != "S" || np < 1 || nt < 1 || n > 4096) { std::fprintf(stderr, "bad sequence %d\n", seq); return 1; }
        std::vector<int> tok((size_t)n);
        for (int& t : tok) { in >> t; if (!in || t < 0 || t >= nv) { std::fprintf(stderr, "bad token in sequence %d\n", seq); return 1; } }
        std::vector<std::vector<int>> ids((size_t)nt);
        for (auto& v : ids) {
            size_t k = 0; in >> k; v.resize(in ? k : 0);
            for (int& t : v) { in >> t; if (!in || t < 0 || t >= nv) { std::fprintf(stderr, "bad id in sequence %d\n", seq); return 1; } }
        }
        llama_memory_clear(llama_get_memory(ctx), true);
        for (int p0 = 0, m; p0 < n - 1; p0 += m) {                 /* the last token predicts nothing we score */
            m = std::min(kBatch, n - 1 - p0);
            if (steps) m = p0 >= np ? 1 : std::min(m, np - p0);    /* the prompt in batches, then the reply a token at a time */
            batch.n_tokens = m;
            for (int j = 0; j < m; ++j) {
                batch.token[j] = tok[(size_t)(p0 + j)]; batch.pos[j] = p0 + j;
                batch.n_seq_id[j] = 1; batch.seq_id[j][0] = 0; batch.logits[j] = p0 + j >= np - 1;
            }
            if (llama_decode(ctx, batch)) { std::fprintf(stderr, "decode failed in sequence %d\n", seq); return 1; }
            for (int j = 0; j < m; ++j) {
                if (!batch.logits[j]) continue;
                const float* l = llama_get_logits_ith(ctx, j);
                int best = 0;
                for (int i = 1; i < nv; ++i) if (l[i] > l[best]) best = i;
                double sum = 0;
                for (int i = 0; i < nv; ++i) sum += std::exp((double)l[i] - l[best]);
                if (!std::isfinite(sum)) { std::fprintf(stderr, "logits not finite in sequence %d\n", seq); return 1; }
                const double lse = l[best] + std::log(sum);
                std::fprintf(out, "%d", best);
                for (int i : ids[(size_t)(p0 + j - np + 1)]) std::fprintf(out, " %.7g", l[i] - lse);
                std::fprintf(out, "\n");
            }
        }
        done += n;
        if (++seq % 5 == 0) { std::fflush(out); std::fprintf(stderr, "%d sequences, %lld tokens, %lld s\n", seq, done, (long long)(time(nullptr) - t0)); }
    }
    std::fclose(out);
    std::fprintf(stderr, "done: %d sequences, %lld tokens, %lld s\n", seq, done, (long long)(time(nullptr) - t0));
    llama_batch_free(batch); llama_free(ctx); llama_model_free(lm);
    return 0;
}
