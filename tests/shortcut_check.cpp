/* tests/shortcut_check.cpp: the exact shortcuts of the switch-gated kernels, checked on the CPU against the forms they replace.
 *
 *   clang++ -O2 -std=c++20 -ffp-contract=off tests/shortcut_check.cpp -o /tmp/shortcut_check && /tmp/shortcut_check
 *
 * No card. The card instruction v_perm_b32 is emulated from its description; the emulator is checked first against values the
 * compiler's own constant folding gives for gfx1201 (tests/shortcut_count.sh prints them), so a wrong reading of the description fails
 * here and not on the card. Each check covers every input it names. Exit status 0 when all pass. */
#include <cstdint>
#include <cstdio>
#include <cstring>

/* v_perm_b32 (src0 a, src1 b, selector s): selector byte 0-3 picks a byte of b, 4-7 of a, 8-11 spreads a sign bit, 12 is 00, 13 and up FF. */
static uint32_t perm(uint32_t a, uint32_t b, uint32_t s) {
    const uint64_t d = ((uint64_t)a << 32) | b;
    uint32_t r = 0;
    for (int i = 0; i < 4; ++i) {
        const uint32_t q = (s >> (8 * i)) & 255u;
        uint32_t v;
        if (q < 8) v = (uint32_t)(d >> (8 * q)) & 255u;
        else if (q < 12) v = ((d >> (16 * (q - 8) + 15)) & 1u) ? 255u : 0u;
        else v = q == 12 ? 0u : 255u;
        r |= v << (8 * i);
    }
    return r;
}

static int bad = 0;
static void ok(const char* what, bool c, unsigned long long n) {
    std::printf("%-78s %s  (%llu cases)\n", what, c ? "PASS" : "FAIL", n);
    bad += !c;
}

/* ---- I8U<GG_IQ4_NL>: the served lookup (cv) and G4R_I8_NLP's (cvp), copied from plugins/g4r_kernels/g4r_kernels.hip. */
static constexpr uint32_t T0L = 0xBFAD9881u, T0H = 0xF6EADDCFu, T1L = 0x26190D01u, T1H = 0x71594535u;
static uint32_t cv(uint32_t idx4) {
    const uint32_t sel = idx4 & 0x07070707u;
    const uint32_t a = perm(T0H, T0L, sel), b = perm(T1H, T1L, sel);
    const uint32_t m = ((idx4 >> 3) & 0x01010101u) * 0xFFu;
    return (b & m) | (a & ~m);
}
static uint32_t cvp(uint32_t idx4) {
    const uint32_t s0 = idx4 + (idx4 & 0x08080808u);
    return perm(T0H, T0L, s0) & perm(T1H, T1L, s0 ^ 0x10101010u);
}

/* ---- gg_h2f (plugins/g4r_kernels/g4r_dev.h), copied, against the conversion instruction (here the host's own f16 to f32). */
static float u2f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static uint32_t f2u(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static float gg_h2f(uint32_t h) {
    const uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    const float sub = u2f(f2u((float)m * 0x1p-24f) | s);
    const uint32_t nb = e == 0x1fu ? (s | 0x7f800000u | (m << 13)) : (s | ((e + 112u) << 23) | (m << 13));
    return e == 0u ? sub : u2f(nb);
}

int main() {
    /* The emulator against gfx1201 constant folding (tests/shortcut_count.sh, part 1). */
    ok("v_perm_b32 emulator: 0x0D0C1310 gives FF 00 FF FF (12 is 00, 13 and 16-19 are FF)", perm(0x44332211u, 0x88776655u, 0x0D0C1310u) == 0xff00ffffu, 1);
    ok("v_perm_b32 emulator: 0x04030700 picks bytes of both sources", perm(0x44332211u, 0x88776655u, 0x04030700u) == 0x11884455u, 1);
    ok("v_perm_b32 emulator: 0xFF0E170C gives 00 FF FF FF", perm(0x44332211u, 0x88776655u, 0xFF0E170Cu) == 0xffffff00u, 1);

    /* Every value of every byte: four indices of 0..15, all 65,536 words. */
    {
        static const int8_t kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
        bool c = true, t = true;
        unsigned long long n = 0;
        for (uint32_t w = 0; w < 65536; ++w, ++n) {
            const uint32_t idx = (w & 15u) | ((w >> 4 & 15u) << 8) | ((w >> 8 & 15u) << 16) | ((w >> 12 & 15u) << 24);
            uint32_t want = 0;
            for (int i = 0; i < 4; ++i) want |= (uint32_t)(uint8_t)kv[(idx >> (8 * i)) & 15u] << (8 * i);
            c &= cvp(idx) == cv(idx);
            t &= cv(idx) == want;
        }
        ok("iq4_nl lookup: the served cv is llama.cpp's kvalues_iq4nl, byte for byte", t, n);
        ok("G4R_I8_NLP: cvp gives cv's bits for every four 4-bit indices", c, n);
    }

    /* G4R_I8_BITS' scale conversion, for the record: the same float for all 65,536 halves; a NaN stays a NaN. */
    {
        bool c = true;
        unsigned long long n = 0, nan = 0;
        for (uint32_t h = 0; h < 65536; ++h, ++n) {
            _Float16 x;
            const uint16_t hh = (uint16_t)h;
            std::memcpy(&x, &hh, 2);
            const float a = gg_h2f(h), b = (float)x;
            if (a != a) { c &= b != b; ++nan; continue; }
            c &= f2u(a) == f2u(b);
        }
        std::printf("    (%llu NaN inputs compared as NaN only: their payload may differ)\n", nan);
        ok("f16 scale: gg_h2f equals the conversion instruction for every half", c, n);
    }
    std::printf(bad ? "shortcut_check: %d FAILED\n" : "shortcut_check: all passed\n", bad);
    return bad ? 1 : 0;
}
