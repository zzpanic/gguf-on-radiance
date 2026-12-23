/* pack_roundtrip_fake -- write a stand-in pack's block planes the way ggufimport does, for tests/pack_roundtrip_test.py.
 *
 *   pack_roundtrip_fake FILE.gguf PACK LIST PLANES < weights      (a weight: NAME ROWS COLS NPIECES (TENSOR FIRST ROWS VALUE_ROWS)...)
 *
 * Appends each weight's planes to PACK (unpacked with vendor/libquant, every plane 256-aligned), a `rad-info -v`-like line to
 * LIST and `offset bytes NAME:ROLE` lines to PLANES. mxfp4 blocks are written as q8_0, as ggufimport did before it refused them, with a made-up
 * scale: the check must refuse them before it reads one. Test-only; the real layout comes from rad-convert. */
#include <cstdio>
#include <iostream>
#include <sstream>
#include <vector>

#include "gguf_src.h"
#include "lq_ggml_planes.h"

using namespace ggufimp;

int main(int argc, char** argv) {
    if (argc != 5) { std::fprintf(stderr, "usage: pack_roundtrip_fake FILE.gguf PACK LIST PLANES < weights\n"); return 2; }
    const Source src(argv[1]);
    FILE* out = std::fopen(argv[2], "ab");
    FILE* lst = std::fopen(argv[3], "a");
    FILE* pls = std::fopen(argv[4], "a");
    if (!out || !lst || !pls) return 2;
    const int64_t hk = src.meta("qwen4exp.ssm.group_count", 0), hv = src.meta("qwen4exp.ssm.time_step_rank", 0);
    std::string text;
    while (std::getline(std::cin, text)) {
        std::istringstream in(text);
        std::string name;
        int64_t rows = 0, cols = 0, n = 0;
        in >> name >> rows >> cols >> n;
        struct P { const Tensor* t; int64_t first, rows, vr; };
        std::vector<P> ps;
        for (int64_t i = 0; i < n; ++i) {
            std::string tn;
            P p{};
            in >> tn >> p.first >> p.rows >> p.vr;
            if (!(p.t = src.find(tn))) { std::fprintf(stderr, "no tensor %s\n", tn.c_str()); return 2; }
            ps.push_back(p);
        }
        const uint32_t type = ps[0].t->type, outt = type == T_MXFP4 ? (uint32_t)T_Q8_0 : type;
        const TypeInfo& ti = *type_info(type);
        const TypeInfo& to = *type_info(outt);
        const RadEncoding e = lq::ggml::encoding_of((lq::ggml::ggml_type)outt);
        const lq::ggml::PlaneKind* kind = lq::ggml::plane_kind(outt);
        std::vector<std::vector<uint8_t>> pl((size_t)e.n_planes);
        std::vector<int64_t> rb((size_t)e.n_planes, 0);
        void* shared[RAD_ENC_MAX_PLANES] = {};
        for (int i = 0; i < e.n_planes; ++i) {
            int64_t pr = 0, pc = 0;
            rad_enc_plane_dims(&e.plane[i], rows, cols, &pr, &pc);
            const int64_t b = rad_enc_row_bytes(e.plane[i].dtype, pc);
            pl[(size_t)i].assign((size_t)(pr * b), 0);
            if (e.plane[i].kind == RAD_PLANE_TABLE || e.plane[i].block[0] <= 0) shared[i] = pl[(size_t)i].data();
            else rb[(size_t)i] = b;
        }
        lq::ggml::write_shared((lq::ggml::ggml_type)outt, e, shared);
        const int64_t nb = cols / ti.block;
        std::vector<uint8_t> conv((size_t)(nb * to.bytes));
        int64_t r = 0;
        for (const P& p : ps)
            for (int64_t i = 0; i < p.rows; ++i, ++r) {
                int64_t sr = i;
                const int64_t base = p.rows - p.vr;
                if (p.vr && i >= base) {   /* ggufimport's source_row */
                    const int64_t unit = p.vr / hv, ratio = hv / hk, v = i - base, g = v / unit;
                    sr = base + ((g % ratio) * hk + g / ratio) * unit + v % unit;
                }
                const uint8_t* blocks = p.t->data + (p.first + sr) * nb * ti.bytes;
                if (type == T_MXFP4) {
                    for (int64_t b = 0; b < nb; ++b) {
                        const uint16_t d = 0x3c00;
                        std::memcpy(&conv[(size_t)(b * 34)], &d, 2);
                        for (int j = 0; j < 16; ++j) {
                            conv[(size_t)(b * 34 + 2 + j)] = blocks[b * 17 + 1 + j] & 15;
                            conv[(size_t)(b * 34 + 18 + j)] = blocks[b * 17 + 1 + j] >> 4;
                        }
                    }
                    blocks = conv.data();
                }
                uint8_t* row[RAD_ENC_MAX_PLANES] = {};
                for (int k = 0; k < e.n_planes; ++k)
                    if (rb[(size_t)k]) row[k] = pl[(size_t)k].data() + r * rb[(size_t)k];
                kind->unpack(blocks, nb, row);
            }
        std::fprintf(lst, "  %s %s %lldx%lld 1.0 MiB  @%ld  ggufimport src=/m/model.gguf\n", name.c_str(), to.name, (long long)rows,
                     (long long)cols, std::ftell(out));
        for (int i = 0; i < e.n_planes; ++i) {
            static const char zero[256] = {};
            std::fwrite(zero, 1, (size_t)((256 - std::ftell(out) % 256) % 256), out);
            /* as rad-info 2.12.0 prints them: --planes gives no role, -v does */
            std::fprintf(pls, "%ld %zu %s\n", std::ftell(out), pl[(size_t)i].size(), name.c_str());
            std::fprintf(lst, "          plane %-12s x  1.0 KiB  @%ld\n", e.plane[i].role, std::ftell(out));
            std::fwrite(pl[(size_t)i].data(), 1, pl[(size_t)i].size(), out);
        }
    }
    return 0;
}
