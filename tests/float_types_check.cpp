/* float_types_check THREADS: what Radiance does at startup, where a declare for each smaller step size runs at the same time: every
 * thread loads the list of float types and then asks for each layer's tensors. Exit 0: every answer right; 7: a wrong type.
 * A shared list also crashes or never ends, so tests/float_types_check.sh runs it with a time limit. */
#include "g4r_float_types.h"

#include <atomic>
#include <thread>
#include <vector>

static const char* const kTypes =
    "attn_k_norm.weight=f32,attn_q_norm.weight=f32,ffn_gate_inp.weight=bf16,ffn_gate_inp_shexp.weight=bf16,hc_attn_down.weight=bf16,"
    "hc_attn_inject.weight=bf16,hc_attn_norm.weight=f32,hc_attn_up.weight=bf16,hc_ffn_down.weight=bf16,hc_ffn_inject.weight=bf16,"
    "hc_ffn_norm.weight=f32,hc_ffn_up.weight=bf16,indexer.k_norm.weight=f32,indexer.k_proj.weight=bf16,ple_conv1d.weight=f16,"
    "ple_key.weight=bf16,ple_norm_conv.weight=f32,ple_value.weight=bf16,ssm_a=f32,ssm_alpha.weight=bf16,ssm_beta.weight=bf16,"
    "ssm_conv1d.weight=f32,ssm_dt.bias=f32,ssm_norm.weight=f32";

int main(int argc, char** argv) {
    const int n = argc > 1 ? std::atoi(argv[1]) : 3;
    const RadModelMeta meta{ kTypes };
    std::vector<std::pair<std::string, uint32_t>> want;
    if (g4r::load_float_types(&meta, 48) != RAD_OK) return 2;
    for (int l = 0; l < 48; ++l)
        for (const auto& kv : g4r::float_types().leaf) want.emplace_back("blk." + std::to_string(l) + "." + kv.first, kv.second);
    if (want.size() != 48 * 24) return 2;
    std::atomic<int> wrong{0}, ready{0};
    std::vector<std::thread> threads;
    for (int i = 0; i < n; ++i)
        threads.emplace_back([&] {
            for (++ready; ready < n;) {}
            if (g4r::load_float_types(&meta, 48) != RAD_OK) ++wrong;
            for (const auto& w : want) wrong += g4r::float_type(w.first.c_str(), 99) != w.second;
        });
    for (auto& t : threads) t.join();
    return wrong ? 7 : 0;
}
