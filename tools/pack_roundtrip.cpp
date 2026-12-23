/* pack_roundtrip -- rebuild a pack's GGUF-imported weights into GGUF blocks and compare them with the GGUF, byte for byte.
 *
 *   pack_roundtrip PACK.rad FILE.gguf < jobs > results        (tools/pack_roundtrip.py writes the jobs and reads the results)
 *
 * A job line is one engine weight that ggufimport wrote:
 *
 *   NAME ROWS COLS NPLANES (ROLE OFFSET BYTES)... NPIECES (TENSOR FIRST ROWS VALUE_ROWS)...
 *
 * the weight's planes where `rad-info --planes` puts them in the pack, and the GGUF rows it must hold, piece by piece, as
 * tools/pack_roundtrip.py worked them out (value rows: the delta net's value heads, regrouped by ggufimport). For each weight:
 *
 *   1. The GGUF type must have planes and a pack function in vendor/libquant. A type without them (mxfp4, which ggufimport
 *      now refuses and once wrote as q8_0) can't be held as published, so the weight fails.
 *   2. The pack's planes must be those of the type's encoding, role for role, each of the size the encoding gives.
 *   3. The planes every row shares (an IQ grid, IQ4's levels, the 1/8 or 1/4) must be write_shared's bytes.
 *   4. Every row: the planes rebuilt into blocks (pack_of) must equal the GGUF's blocks, and the GGUF's blocks unpacked must
 *      equal the pack's plane rows. The second catches bits that packing back ignores, such as iq2_xxs's eighth sign bit.
 *
 * One line out a job: `OK NAME TYPE ROWS BLOCKS` or `FAIL NAME TYPE REASON`. Exit 0 once every job has a line, 2 on bad input.
 *
 * Built in the SDK image against its Radiance headers, with RADIANCE_SRC's core/format/encoding.cpp where they declare the
 * encoding functions without defining them, as tests/run.sh builds p1_check (tools/pack_roundtrip.sh).
 * The value-row order is ggufimport's source_row, written again here; tests/p1_check.cpp inverts it the other way. */
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "gguf_src.h"
#include "lq_ggml_planes.h"

using namespace ggufimp;

namespace {

struct JobPlane { std::string role; int64_t offset = 0, bytes = 0; bool used = false; };
struct Piece { const Tensor* t = nullptr; std::string name; int64_t first = 0, rows = 0, value_rows = 0; };

struct Pack {
    const uint8_t* base = nullptr;
    size_t size = 0;
    explicit Pack(const char* path) {
        const int fd = ::open(path, O_RDONLY | O_CLOEXEC);
        struct stat st{};
        if (fd < 0 || fstat(fd, &st) != 0) throw std::runtime_error(std::string("cannot open ") + path);
        size = (size_t)st.st_size;
        void* m = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
        ::close(fd);
        if (m == MAP_FAILED) throw std::runtime_error(std::string("cannot map ") + path);
        base = (const uint8_t*)m;
    }
};

/* The GGUF row behind row r of a piece: ggufimport's source_row (grouped value heads <- llama.cpp's tiled order). */
int64_t source_row(const Piece& p, int64_t r, int64_t hk, int64_t hv) {
    const int64_t base = p.rows - p.value_rows;
    if (!p.value_rows || r < base) return r;
    const int64_t unit = p.value_rows / hv, ratio = hv / hk;
    const int64_t v = r - base, grouped = v / unit;
    return base + ((grouped % ratio) * hk + grouped / ratio) * unit + v % unit;
}

bool shared_plane(const RadEncPlane& p) { return p.kind == RAD_PLANE_TABLE || p.block[0] <= 0; }

/* Checks one weight. Returns "" when it passes, else the reason; *what gets the type name. */
std::string check(const Pack& pack, int64_t hk, int64_t hv, int64_t rows, int64_t cols,
                  std::vector<JobPlane>& jp, const std::vector<Piece>& pieces, std::string* what, int64_t* blocks_out) {
    const uint32_t type = pieces[0].t->type;
    const TypeInfo* ti = type_info(type);
    *what = ti ? ti->name : "type" + std::to_string(type);
    if (!ti) return "GGUF type " + std::to_string(type) + " is not handled";
    if (ti->block == 1) return "a float GGUF tensor listed as a quantised weight";
    int64_t sum = 0;
    for (const Piece& p : pieces) {
        if (p.t->type != type) return "its pieces are of different GGUF types";
        if (p.t->ne[0] != cols) return p.name + " has rows of " + std::to_string(p.t->ne[0]) + " values, not " + std::to_string(cols);
        const int64_t have = p.t->ne[1] * p.t->ne[2] * p.t->ne[3];
        if (p.first < 0 || p.rows <= 0 || p.first + p.rows > have) return p.name + ": rows out of range";
        if (p.value_rows && (hk <= 0 || hv % hk || p.value_rows > p.rows || p.value_rows % hv))
            return p.name + ": value rows that don't divide into heads";
        sum += p.rows;
    }
    if (sum != rows) return "the pieces hold " + std::to_string(sum) + " rows, the weight " + std::to_string(rows);
    if (cols % ti->block) return "a row is not a whole number of blocks";
    const lq::ggml::PlaneKind* kind = lq::ggml::plane_kind(type);
    if (!kind) return std::string("GGUF type ") + ti->name + " has no plane layout in vendor/libquant, so no pack holds its blocks "
                      "as published (an older ggufimport wrote mxfp4 as q8_0)";
    const lq::ggml::PackFn packfn = lq::ggml::pack_of(type);
    if (!packfn) return std::string("vendor/libquant has no pack function for ") + ti->name + ", so its blocks can't be rebuilt";
    if (kind->block != ti->block || (int64_t)kind->block_bytes != ti->bytes) return "libquant's block size disagrees with the GGUF's";
    const RadEncoding e = lq::ggml::encoding_of((lq::ggml::ggml_type)type);

    /* 2. the planes, role for role */
    std::vector<const JobPlane*> at((size_t)e.n_planes, nullptr);
    std::vector<int64_t> row_bytes((size_t)e.n_planes, 0), want((size_t)e.n_planes, 0);
    for (int i = 0; i < e.n_planes; ++i) {
        const RadEncPlane& pl = e.plane[i];
        int64_t pr = 0, pc = 0;
        rad_enc_plane_dims(&pl, rows, cols, &pr, &pc);
        const int64_t rb = rad_enc_row_bytes(pl.dtype, pc);
        want[(size_t)i] = pr * rb;
        if (!shared_plane(pl)) row_bytes[(size_t)i] = rb;
        for (JobPlane& j : jp)
            if (j.role == pl.role && !j.used) { j.used = true; at[(size_t)i] = &j; break; }
        if (!at[(size_t)i]) return std::string("the pack has no plane '") + pl.role + "' of " + ti->name + "'s encoding";
        if (at[(size_t)i]->bytes != want[(size_t)i])
            return std::string("plane '") + pl.role + "' is " + std::to_string(at[(size_t)i]->bytes) + " bytes, " + ti->name +
                   "'s encoding gives " + std::to_string(want[(size_t)i]);
        if (at[(size_t)i]->offset < 0 || (size_t)(at[(size_t)i]->offset + at[(size_t)i]->bytes) > pack.size)
            return std::string("plane '") + pl.role + "' lies past the end of the pack";
    }
    for (const JobPlane& j : jp)
        if (!j.used) return "the pack has a plane '" + j.role + "' that " + ti->name + "'s encoding doesn't";

    /* 3. shared planes: write_shared into two buffers filled differently, so a byte it leaves alone shows */
    {
        std::vector<std::vector<uint8_t>> a((size_t)e.n_planes), b((size_t)e.n_planes);
        void* pa[RAD_ENC_MAX_PLANES] = {};
        void* pb[RAD_ENC_MAX_PLANES] = {};
        bool any = false;
        for (int i = 0; i < e.n_planes; ++i)
            if (shared_plane(e.plane[i])) {
                const size_t n = (size_t)want[(size_t)i] + 64;      /* 64 guard bytes: write_shared must stay inside */
                a[(size_t)i].assign(n, 0x00);
                b[(size_t)i].assign(n, 0xff);
                pa[i] = a[(size_t)i].data();
                pb[i] = b[(size_t)i].data();
                any = true;
            }
        if (any) {
            lq::ggml::write_shared((lq::ggml::ggml_type)type, e, pa);
            lq::ggml::write_shared((lq::ggml::ggml_type)type, e, pb);
            for (int i = 0; i < e.n_planes; ++i) {
                if (!pa[i]) continue;
                const size_t n = (size_t)want[(size_t)i];
                for (size_t k = n; k < n + 64; ++k)
                    if (a[(size_t)i][k] != 0x00 || b[(size_t)i][k] != 0xff)
                        return std::string("write_shared wrote past plane '") + e.plane[i].role + "'";
                if (std::memcmp(a[(size_t)i].data(), b[(size_t)i].data(), n))
                    return std::string("write_shared leaves part of plane '") + e.plane[i].role + "' unwritten, so it can't be checked";
                if (std::memcmp(a[(size_t)i].data(), pack.base + at[(size_t)i]->offset, n))
                    return std::string("shared plane '") + e.plane[i].role + "' differs from libquant's";
            }
        }
    }

    /* 4. every row, both ways */
    const int64_t nb = cols / ti->block, src_bytes = nb * ti->bytes;
    std::vector<std::vector<uint8_t>> mine((size_t)e.n_planes);
    uint8_t* mrow[RAD_ENC_MAX_PLANES] = {};
    const uint8_t* prow[RAD_ENC_MAX_PLANES] = {};
    for (int i = 0; i < e.n_planes; ++i)
        if (row_bytes[(size_t)i]) {
            mine[(size_t)i].assign((size_t)row_bytes[(size_t)i], 0);
            mrow[i] = mine[(size_t)i].data();
        }
    std::vector<uint8_t> back((size_t)src_bytes);
    int64_t r = 0, bad_rows = 0;
    std::string first;
    for (const Piece& p : pieces) {
        for (int64_t i = 0; i < p.rows; ++i, ++r) {
            const int64_t sr = p.first + source_row(p, i, hk, hv);
            const uint8_t* blocks = p.t->data + sr * src_bytes;
            for (int k = 0; k < e.n_planes; ++k)
                if (row_bytes[(size_t)k]) prow[k] = pack.base + at[(size_t)k]->offset + r * row_bytes[(size_t)k];
            packfn(prow, nb, back.data());
            std::string why;
            if (std::memcmp(back.data(), blocks, (size_t)src_bytes)) {
                int64_t b = 0;
                while (!std::memcmp(&back[(size_t)(b * ti->bytes)], blocks + b * ti->bytes, (size_t)ti->bytes)) ++b;
                why = "rebuilt row " + std::to_string(r) + " (" + p.name + " row " + std::to_string(sr) + ") differs from block " +
                      std::to_string(b);
            } else {
                kind->unpack(blocks, nb, mrow);
                for (int k = 0; k < e.n_planes && why.empty(); ++k)
                    if (row_bytes[(size_t)k] && std::memcmp(mrow[k], prow[k], (size_t)row_bytes[(size_t)k]))
                        why = "row " + std::to_string(r) + " (" + p.name + " row " + std::to_string(sr) + ") rebuilds, but plane '" +
                              e.plane[k].role + "' holds bits the GGUF's blocks don't give";
            }
            if (!why.empty()) {
                if (first.empty()) first = why;
                ++bad_rows;
            }
        }
    }
    if (bad_rows) return first + "; " + std::to_string(bad_rows) + " of " + std::to_string(rows) + " rows differ";
    *blocks_out = rows * nb;
    return "";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: pack_roundtrip PACK.rad FILE.gguf < jobs\n");
        return 2;
    }
    try {
        const Pack pack(argv[1]);
        const Source src(argv[2]);
        const int64_t hk = src.meta("qwen4exp.ssm.group_count", 0);
        const int64_t hv = src.meta("qwen4exp.ssm.time_step_rank", 0);
        std::string text;
        int jobs = 0;
        while (std::getline(std::cin, text)) {
            if (text.empty()) continue;
            std::istringstream in(text);
            std::string name;
            int64_t rows = 0, cols = 0, np = 0, nq = 0;
            in >> name >> rows >> cols >> np;
            std::vector<JobPlane> jp((size_t)std::max<int64_t>(np, 0));
            for (JobPlane& j : jp) in >> j.role >> j.offset >> j.bytes;
            in >> nq;
            std::vector<Piece> pieces((size_t)std::max<int64_t>(nq, 0));
            for (Piece& p : pieces) in >> p.name >> p.first >> p.rows >> p.value_rows;
            if (!in || name.empty() || rows <= 0 || cols <= 0 || np <= 0 || nq <= 0) {
                std::fprintf(stderr, "pack_roundtrip: bad job line: %s\n", text.c_str());
                return 2;
            }
            std::string why, type = "?";
            int64_t nblocks = 0;
            for (Piece& p : pieces)
                if (!(p.t = src.find(p.name))) why = "the GGUF has no tensor " + p.name;
            if (why.empty()) why = check(pack, hk, hv, rows, cols, jp, pieces, &type, &nblocks);
            if (why.empty())
                std::printf("OK %s %s %lld %lld\n", name.c_str(), type.c_str(), (long long)rows, (long long)nblocks);
            else
                std::printf("FAIL %s %s %s\n", name.c_str(), type.c_str(), why.c_str());
            std::fflush(stdout);
            ++jobs;
        }
        std::fprintf(stderr, "pack_roundtrip: %d weights checked\n", jobs);
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "pack_roundtrip: %s\n", ex.what());
        return 2;
    }
    return 0;
}
