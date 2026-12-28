/* tests/hostcc only: a CPU stand-in for Radiance's rad_encoding.h, so tests/host_check.py's program and vendor/libquant compile and
 * run where no SDK is installed (a cloud container): tests/host_check.sh --local. Only what libquant and host_check use, with
 * Radiance's names; the layout is not Radiance's ABI, and the dtype numbers are arbitrary. The SDK build reads the real header. */
#pragma once
#include <cstdint>
#include <cstring>

enum : uint32_t {
    RAD_F32 = 1, RAD_F16, RAD_BF16, RAD_I8, RAD_U8, RAD_I3, RAD_I4, RAD_I5, RAD_I6, RAD_U1, RAD_U2, RAD_U4, RAD_U5, RAD_U6,
    RAD_U9, RAD_U10, RAD_U11,
};
enum { RAD_PLANE_TILED = 0, RAD_PLANE_TABLE = 1 };

struct RadEncPlane {
    char role[32];
    uint32_t dtype;
    int kind;
    int64_t block[2];
};
struct RadEncoding {
    char scheme[32];
    char fn[32];
    uint32_t type;
    int n_planes;
    RadEncPlane plane[16];
};

inline void rad_enc_clear(RadEncoding* e) { std::memset(e, 0, sizeof *e); }
inline void rad_enc_copy_str(char* dst, const char* s) { std::strncpy(dst, s, 31); dst[31] = 0; }
inline void rad_enc_add_plane(RadEncoding* e, const char* role, uint32_t dt, int64_t br, int64_t bc) {
    RadEncPlane& p = e->plane[e->n_planes++];
    rad_enc_copy_str(p.role, role);
    p.dtype = dt;
    p.kind = RAD_PLANE_TILED;
    p.block[0] = br;
    p.block[1] = bc;
}
inline void rad_enc_add_table(RadEncoding* e, const char* role, uint32_t dt, int64_t r, int64_t c) {
    rad_enc_add_plane(e, role, dt, r, c);
    e->plane[e->n_planes - 1].kind = RAD_PLANE_TABLE;
}
