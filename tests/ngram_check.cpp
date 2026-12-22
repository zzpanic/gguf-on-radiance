/* ngram_check: g4r_ngram.h's gather (G4R_NGRAM_SCALES, G4R_NGRAM_LOG) against embed_lookup_planes' definition, written out plainly here,
 * bit for bit, over a table in a mapped file: every code type and scale type it takes, padding ids, an id offset, both operand shapes,
 * and before and after the scales are in RAM. CPU only. Run by tests/ngram_check.sh. */
#include <fcntl.h>
#include <sys/stat.h>
#include <cmath>
#include <random>
#include "g4r_ngram.h"

static int bad = 0, n_ok = 0;
static void check(const char* what, bool ok) { ok ? ++n_ok : ++bad; if (!ok) std::printf("FAIL  %s\n", what); }
static RadTensor tensor(void* d, uint32_t dt, int64_t a, int64_t b) {
    RadTensor t{}; t.data = d; t.dtype = dt; t.rank = b ? 2 : 1; t.shape[0] = a; t.stride[0] = b ? b : 1;
    if (b) { t.shape[1] = b; t.stride[1] = 1; }
    return t;
}
static float at(uint32_t dt, const uint8_t* p, int64_t i) {
    uint16_t h; float f;
    if (dt == RAD_F32) { std::memcpy(&f, p + 4 * i, 4); return f; }
    std::memcpy(&h, p + 2 * i, 2);
    return dt == RAD_F16 ? rad_f16_to_f32(h) : rad_bf16_to_f32(h);
}

int main(int argc, char** argv) {
    const char* path = argc > 1 ? argv[1] : "ngram_check.bin";
    constexpr int64_t V = 60000, E = 160, G = 32, H = 16, T = 4, OFF = 7;
    std::mt19937_64 rng(3);
    const RadConstraint* c = g4r_ngram::kRow.constraints;
    check("the band ends at kRows", c[1].ival == g4r_ngram::kRows && g4r_ngram::kRow.domain == RAD_DOMAIN_HOST);
    check("both switches are read", g4r_ngram::row_on() && g4r_ngram::scales_on() && g4r_ngram::log_on());
    struct Form { const char* name; uint32_t code, scale; bool table; double mult; };
    const Form forms[] = { { "u4 with a table, f16 scales (iq4_nl)", RAD_U4, RAD_F16, true, 0 }, { "i4, f16 scales (q4_0)", RAD_I4, RAD_F16, false, 0 },
                           { "i8, f16 scales (q8_0)", RAD_I8, RAD_F16, false, 0 }, { "u8, bf16 scales, a mult", RAD_U8, RAD_BF16, false, 0.75 },
                           { "u4 with a table, f32 scales", RAD_U4, RAD_F32, true, 0 } };
    for (const Form& f : forms) {
        const int64_t rb = rad_dtype_bytes(f.code, E), sb = rad_dtype_bytes(f.scale, E / G), codes = V * rb, total = codes + V * sb;
        { std::vector<uint8_t> w((size_t)total);
          for (int64_t i = 0; i < codes; ++i) w[(size_t)i] = (uint8_t)rng();
          for (int64_t i = 0; i < V * (E / G); ++i) {
              const float v = std::ldexp(1.0f + (float)(rng() % 1024) / 1024.0f, -(int)(rng() % 9)) * ((rng() & 1) ? 1 : -1);
              const uint16_t h = f.scale == RAD_F16 ? rad_f32_to_f16(v) : rad_f32_to_bf16(v);
              std::memcpy(&w[(size_t)(codes + i * (f.scale == RAD_F32 ? 4 : 2))], f.scale == RAD_F32 ? (const void*)&v : (const void*)&h, f.scale == RAD_F32 ? 4 : 2);
          }
          FILE* o = std::fopen(path, "wb"); if (!o || std::fwrite(w.data(), 1, w.size(), o) != w.size()) { std::perror(path); return 2; } std::fclose(o); }
        const int fd = open(path, O_RDONLY);
        uint8_t* m = (uint8_t*)mmap(nullptr, (size_t)total, PROT_READ, MAP_SHARED, fd, 0);
        if (m == MAP_FAILED) { std::perror("mmap"); return 2; }
        madvise(m, (size_t)total, MADV_RANDOM);
        int8_t book[16]; for (int i = 0; i < 16; ++i) book[i] = (int8_t)(i * 15 - 127 + (i > 7) * 14);
        void* inst = nullptr; g4r_ngram::init(nullptr, 0, 0, 1, &inst);
        const g4r_ngram::State& st = *(const g4r_ngram::State*)inst;
        for (int round = 0; round < 6; ++round) {
            if (round == 3) for (int i = 0; i < 5000 && !st.ram.load(); ++i) usleep(1000);
            if (round >= 3) check("the scales are in RAM", st.ram.load() != nullptr && st.src == m + codes);
            const bool two = round & 1;                      /* [tokens, heads] ids and [tokens, heads * E] rows, or both flat */
            const int64_t M = T * H;
            std::vector<int32_t> id((size_t)M); std::vector<uint16_t> x((size_t)(M * E), 0x1234), want((size_t)(M * E));
            for (int64_t i = 0; i < M; ++i) id[(size_t)i] = (int32_t)(OFF + rng() % V);
            id[3] = OFF + V - 1; id[4] = OFF; id[5] = -1; id[6] = id[7];
            for (int64_t r = 0; r < M; ++r)
                for (int64_t i = 0; i < E; ++i) {
                    const int64_t k = id[(size_t)r] - OFF;
                    float v = 0;
                    if (k >= 0) {
                        const uint8_t* row = m + k * rb;
                        int q = rb == E ? row[i] : i % 2 ? row[i / 2] >> 4 : row[i / 2] & 15;
                        if (f.code == RAD_I8 && q > 127) q -= 256;
                        if (f.code == RAD_I4 && q > 7) q -= 16;
                        v = (f.table ? (float)book[q] : (float)q) * at(f.scale, m + codes, k * (E / G) + i / G) * (f.mult ? (float)f.mult : 1.0f);
                    }
                    want[(size_t)(r * E + i)] = rad_f32_to_bf16(v);
                }
            const RadTensor t[5] = { two ? tensor(id.data(), RAD_I32, T, H) : tensor(id.data(), RAD_I32, M, 0), tensor(m, f.code, V, E),
                                     tensor(m + codes, f.scale, V, E / G), f.table ? tensor(book, RAD_I8, 1, 16) : RadTensor{},
                                     two ? tensor(x.data(), RAD_BF16, T, H * E) : tensor(x.data(), RAD_BF16, M, E) };
            RadParam p[6] = { { "M", RAD_P_INT, M, 0, nullptr, 0 }, { "n_embd", RAD_P_INT, E, 0, nullptr, 0 }, { "n_vocab", RAD_P_INT, V, 0, nullptr, 0 },
                              { "group", RAD_P_INT, G, 0, nullptr, 0 }, { "vocab_offset", RAD_P_INT, OFF, 0, nullptr, 0 }, { "mult", RAD_P_F64, 0, 0, nullptr, f.mult } };
            RadArgs a{}; a.t = t; a.n_t = 5; a.p = p; a.n_p = f.mult ? 6 : 5; a.instance = inst; a.world_size = 1;
            const int rc = g4r_ngram::kRow.launch(&a, nullptr);
            check(f.name, rc == RAD_OK && std::memcmp(x.data(), want.data(), x.size() * 2) == 0);
            id[9] = (int32_t)(OFF + V);
            check("an id past the table is refused", g4r_ngram::kRow.launch(&a, nullptr) == RAD_E_INVAL);
        }
        g4r_ngram::fini(inst); munmap(m, (size_t)total); close(fd);
    }
    unlink(path);
    if (bad) { std::printf("%d FAILED\n", bad); return 1; }
    std::printf("all passed (%d)\n", n_ok);
    return 0;
}
