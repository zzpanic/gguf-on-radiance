/* g4r_float_types.h -- a GGUF's float tensors keep their GGUF type in the pack: weights are served as published (AGENTS.md).
 *
 * tools/skeleton.py records the type of each float tensor of the GGUF in the checkpoint's config, as
 * `qwen4exp.gguf_float_types` = "leaf=f32,leaf=bf16,..." (a leaf is the name less its `blk.N.`; every trunk layer has the
 * same). The arch declares such a weight with decl_wf, in that type in place of the one it would choose, so rad-convert
 * stores the GGUF's bytes, and the server reads them back in the same type. Where no kernel reads that type, Radiance
 * refuses the weight at load and names it, the noisy failure wanted, never a quiet conversion.
 *
 * Not from the GGUF, and so left as declared: the MTP head (layer n_layer and above, from the donor), what the skeleton
 * derives (ssm_a_log, the PLE tables), and any checkpoint without the key. */
#pragma once
#include <arch/rad_arch.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <utility>

namespace g4r {

struct FloatTypes {
    std::map<std::string, uint32_t> leaf;
    int64_t                         layers = 0;
};

/* One list a thread. Radiance runs a declare for each smaller step size at startup, all at once (Engine::probe_arena_levels), and
 * each declare loads the list and then reads it. One list shared by all was cleared by one thread while another read it, which can end
 * in "double free", an endless loop or a wrong type (tests/float_types_check.sh). */
inline FloatTypes& float_types() {
    static thread_local FloatTypes t;
    return t;
}

/* Reads the config's key; RAD_OK, or RAD_E_INVAL (with the reason) for a type it doesn't know. */
inline int load_float_types(const RadModelMeta* meta, int64_t layers) {
    FloatTypes& t = float_types();
    t = FloatTypes{};
    t.layers = layers;
    const char* s = rad_meta_gets(meta, "qwen4exp.gguf_float_types", nullptr);
    if (!s || !*s) return RAD_OK;
    std::string all(s);
    size_t at = 0;
    while (at < all.size()) {
        size_t end = all.find(',', at);
        if (end == std::string::npos) end = all.size();
        const std::string item = all.substr(at, end - at);
        at = end + 1;
        const size_t eq = item.find('=');
        const std::string leaf = item.substr(0, eq), ty = eq == std::string::npos ? "" : item.substr(eq + 1);
        const uint32_t dt = ty == "f32" ? (uint32_t)RAD_F32 : ty == "f16" ? (uint32_t)RAD_F16 : ty == "bf16" ? (uint32_t)RAD_BF16 : 0;
        if (leaf.empty() || !dt) {
            std::fprintf(stderr, "radiance: qwen4exp_gguf: qwen4exp.gguf_float_types: '%s' is not LEAF=f32|f16|bf16\n",
                         item.c_str());
            return RAD_E_INVAL;
        }
        t.leaf[leaf] = dt;
    }
    return RAD_OK;
}

/* The GGUF type of the float tensor behind engine weight NAME, or `dflt` where it isn't one. Three engine names read GGUF
 * tensors of another name: ssm_ab (ssm_alpha and ssm_beta, which must agree), the one-row ffn_gate_shexp
 * (ffn_gate_inp_shexp) and ple_conv (ple_conv1d). */
inline uint32_t float_type(const char* name, uint32_t dflt) {
    const FloatTypes& t = float_types();
    if (t.leaf.empty()) return dflt;
    std::string leaf(name);
    if (leaf.rfind("blk.", 0) == 0) {
        char* end = nullptr;
        const long l = std::strtol(leaf.c_str() + 4, &end, 10);
        if (!end || *end != '.' || l < 0 || l >= t.layers) return dflt;      /* the head, from the donor */
        leaf = end + 1;
    }
    auto find = [&](const std::string& k) -> uint32_t {
        auto it = t.leaf.find(k);
        return it == t.leaf.end() ? 0u : it->second;
    };
    uint32_t dt = 0;
    if (leaf == "ssm_ab.weight") {
        const uint32_t a = find("ssm_alpha.weight"), b = find("ssm_beta.weight");
        if (a != b) {
            std::fprintf(stderr, "radiance: qwen4exp_gguf: '%s' joins ssm_alpha and ssm_beta, of different GGUF types\n", name);
            std::abort();
        }
        dt = a;
    } else if (leaf == "ffn_gate_shexp.weight") {
        dt = find("ffn_gate_inp_shexp.weight");
    } else if (leaf == "ple_conv.weight") {
        dt = find("ple_conv1d.weight");
    } else {
        dt = find(leaf);
    }
    return dt ? dt : dflt;
}

}  // namespace g4r

/* decl_w, with a GGUF float tensor's own type in place of `dt` (g4r::float_type). The parameters are decl_w's own, not a
 * template pack: the call sites pass braced shape lists, which a pack cannot deduce, and decl_w lives in rad::arch, where
 * argument lookup does not reach (RadBuilder is global). */
inline rad_weight decl_wf(RadBuilder* b, const char* name, uint32_t dt,
                          std::initializer_list<int64_t> shape, int access, int shard, RadWeightGroup group,
                          int optional = 0, std::initializer_list<int64_t> row_parts = {}) {
    return rad::arch::decl_w(b, name, g4r::float_type(name, dt), shape, access, shard, group, optional, row_parts);
}
