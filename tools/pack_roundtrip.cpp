/* pack_roundtrip -- rebuild a pack's GGUF-imported weights into GGUF blocks and compare them with the GGUF, byte for byte.
 *
 *   pack_roundtrip PACK.rad FILE.gguf [SUMS] < jobs > results        (tools/pack_roundtrip.py writes the jobs and reads the results)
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
 * With SUMS (lines of `sha256  tensor`, the published file's own, as tools/wstream.py leaves them) FILE.gguf's quantised data is never
 * read, only its header: a streamed build doesn't download the model again to check the pack. Step 4 is then: each GGUF tensor is put
 * together from the pack's rows, in the file's order, and must have the published sha256; and those blocks unpacked must equal the
 * pack's plane rows. Every row must be held exactly once. A tensor that fails fails every weight that holds a part of it.
 *
 * One line out a job: `OK NAME TYPE ROWS BLOCKS` or `FAIL NAME TYPE REASON`. Exit 0 once every job has a line, 2 on bad input.
 *
 * Built in the SDK image against its Radiance headers, with RADIANCE_SRC's core/format/encoding.cpp where they declare the
 * encoding functions without defining them, as tests/run.sh builds p1_check (tools/pack_roundtrip.sh).
 * The value-row order is ggufimport's source_row, written again here; tests/p1_check.cpp inverts it the other way. */
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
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

/* One weight of the pack: its job, and what steps 1 to 3 found. */
struct Weight {
    std::string name, type = "?", why;             /* why: "" while it passes, else the reason */
    int64_t rows = 0, cols = 0, blocks = 0;
    std::vector<JobPlane> jp;
    std::vector<Piece> pieces;
    const TypeInfo* ti = nullptr;
    const lq::ggml::PlaneKind* kind = nullptr;
    lq::ggml::PackFn packfn = nullptr;
    RadEncoding e{};
    std::vector<const JobPlane*> at;               /* the pack's plane for each of the encoding's */
    std::vector<int64_t> row_bytes;                /* 0 for a shared plane */
};

/* Steps 1 to 3. Returns "" when they pass, else the reason. */
std::string prepare(const Pack& pack, int64_t hk, int64_t hv, Weight& w) {
    const int64_t rows = w.rows, cols = w.cols;
    std::vector<JobPlane>& jp = w.jp;
    const std::vector<Piece>& pieces = w.pieces;
    std::string* what = &w.type;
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
    w.ti = ti;
    w.kind = kind;
    w.packfn = packfn;
    w.e = lq::ggml::encoding_of((lq::ggml::ggml_type)type);
    const RadEncoding& e = w.e;

    /* 2. the planes, role for role */
    std::vector<const JobPlane*>& at = w.at;
    std::vector<int64_t>& row_bytes = w.row_bytes;
    at.assign((size_t)e.n_planes, nullptr);
    row_bytes.assign((size_t)e.n_planes, 0);
    std::vector<int64_t> want((size_t)e.n_planes, 0);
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

    w.blocks = rows * (cols / ti->block);
    return "";
}

/* Step 4 against the file: every row, both ways. */
std::string against_file(const Pack& pack, int64_t hk, int64_t hv, const Weight& w) {
    const RadEncoding& e = w.e;
    const TypeInfo* ti = w.ti;
    const std::vector<int64_t>& row_bytes = w.row_bytes;
    const int64_t nb = w.cols / ti->block, src_bytes = nb * ti->bytes;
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
    for (const Piece& p : w.pieces) {
        for (int64_t i = 0; i < p.rows; ++i, ++r) {
            const int64_t sr = p.first + source_row(p, i, hk, hv);
            const uint8_t* blocks = p.t->data + sr * src_bytes;
            for (int k = 0; k < e.n_planes; ++k)
                if (row_bytes[(size_t)k]) prow[k] = pack.base + w.at[(size_t)k]->offset + r * row_bytes[(size_t)k];
            w.packfn(prow, nb, back.data());
            std::string why;
            if (std::memcmp(back.data(), blocks, (size_t)src_bytes)) {
                int64_t b = 0;
                while (!std::memcmp(&back[(size_t)(b * ti->bytes)], blocks + b * ti->bytes, (size_t)ti->bytes)) ++b;
                why = "rebuilt row " + std::to_string(r) + " (" + p.name + " row " + std::to_string(sr) + ") differs from block " +
                      std::to_string(b);
            } else {
                w.kind->unpack(blocks, nb, mrow);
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
    if (bad_rows) return first + "; " + std::to_string(bad_rows) + " of " + std::to_string(w.rows) + " rows differ";
    return "";
}

/* SHA-256 (FIPS 180-4), so that the SDK image needs no crypto headers. */
class Sha256 {
public:
    void update(const uint8_t* p, size_t n) {
        total_ += n;
        while (n) {
            if (!fill_ && n >= 64) { block(p); p += 64; n -= 64; continue; }
            const size_t k = std::min(n, 64 - fill_);
            std::memcpy(buf_ + fill_, p, k);
            fill_ += k; p += k; n -= k;
            if (fill_ == 64) { block(buf_); fill_ = 0; }
        }
    }
    std::string hex() {
        const uint64_t bits = total_ * 8;
        const uint8_t one = 0x80, zero = 0;
        update(&one, 1);
        while (fill_ != 56) update(&zero, 1);
        uint8_t len[8];
        for (int i = 0; i < 8; ++i) len[i] = (uint8_t)(bits >> (56 - 8 * i));
        update(len, 8);
        char out[65];
        for (int i = 0; i < 8; ++i) std::snprintf(out + 8 * i, 9, "%08x", h_[i]);
        return out;
    }
private:
    static uint32_t rr(uint32_t x, int n) { return x >> n | x << (32 - n); }
    void block(const uint8_t* p) {
        static const uint32_t K[64] = {
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be,
            0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa,
            0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85,
            0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3,
            0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f,
            0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2 };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) { uint32_t v; std::memcpy(&v, p + 4 * i, 4); w[i] = __builtin_bswap32(v); }
        for (int i = 16; i < 64; ++i)
            w[i] = w[i - 16] + (rr(w[i - 15], 7) ^ rr(w[i - 15], 18) ^ w[i - 15] >> 3) + w[i - 7] + (rr(w[i - 2], 17) ^ rr(w[i - 2], 19) ^ w[i - 2] >> 10);
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3], e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t t1 = h + (rr(e, 6) ^ rr(e, 11) ^ rr(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + w[i];
            const uint32_t t2 = (rr(a, 2) ^ rr(a, 13) ^ rr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
            h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d; h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
    }
    uint32_t h_[8] = { 0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19 };
    uint8_t  buf_[64] = {};
    size_t   fill_ = 0;
    uint64_t total_ = 0;
};

/* A piece of one weight, seen from the GGUF tensor whose rows it holds. */
struct Part { Weight* w; const Piece* p; int64_t row0; };      /* row0: the weight's row where the piece starts */

/* Step 4 against checksums, one GGUF tensor: "" when it has the published sha256 and its blocks unpack to the pack's planes. */
std::string against_sum(const Pack& pack, int64_t hk, int64_t hv, const Tensor& t, std::vector<Part>& parts, const std::string& sum) {
    std::sort(parts.begin(), parts.end(), [](const Part& a, const Part& b) { return a.p->first < b.p->first; });
    const int64_t rows = t.ne[1] * t.ne[2] * t.ne[3];
    int64_t at = 0;
    for (const Part& q : parts) {
        if (q.p->first != at) return t.name + ": rows " + std::to_string(std::min(at, q.p->first)) + " to " + std::to_string(std::max(at, q.p->first)) +
                                     (q.p->first > at ? " are in no pack weight" : " are in two pack weights") + ", so its sha256 can't be taken";
        at += q.p->rows;
    }
    if (at != rows) return t.name + ": rows from " + std::to_string(at) + " of " + std::to_string(rows) + " are in no pack weight";
    const TypeInfo* ti = parts[0].w->ti;
    const int64_t nb = t.ne[0] / ti->block, src_bytes = nb * ti->bytes;
    const int64_t batch = std::max<int64_t>(1, (1 << 20) / src_bytes);
    std::vector<uint8_t> back((size_t)(batch * src_bytes));
    int64_t held = 0;
    Sha256 sha;
    std::string bits;
    for (const Part& q : parts) {
        const Weight& w = *q.w;
        const RadEncoding& e = w.e;
        std::vector<int64_t> row_of;                    /* the file's row -> the piece's row, where value heads are regrouped */
        if (q.p->value_rows) {
            row_of.assign((size_t)q.p->rows, -1);
            for (int64_t i = 0; i < q.p->rows; ++i) row_of[(size_t)source_row(*q.p, i, hk, hv)] = i;
            if (std::count(row_of.begin(), row_of.end(), -1)) return t.name + ": its value rows aren't a reordering";
        }
        std::vector<std::vector<uint8_t>> mine((size_t)e.n_planes);
        uint8_t* mrow[RAD_ENC_MAX_PLANES] = {};
        const uint8_t* prow[RAD_ENC_MAX_PLANES] = {};
        for (int k = 0; k < e.n_planes; ++k)
            if (w.row_bytes[(size_t)k]) {
                mine[(size_t)k].assign((size_t)w.row_bytes[(size_t)k], 0);
                mrow[k] = mine[(size_t)k].data();
            }
        for (int64_t sr = 0; sr < q.p->rows; ++sr) {
            const int64_t r = q.row0 + (row_of.empty() ? sr : row_of[(size_t)sr]);
            for (int k = 0; k < e.n_planes; ++k)
                if (w.row_bytes[(size_t)k]) prow[k] = pack.base + w.at[(size_t)k]->offset + r * w.row_bytes[(size_t)k];
            uint8_t* blocks = back.data() + held * src_bytes;
            w.packfn(prow, nb, blocks);
            w.kind->unpack(blocks, nb, mrow);
            for (int k = 0; k < e.n_planes && bits.empty(); ++k)
                if (w.row_bytes[(size_t)k] && std::memcmp(mrow[k], prow[k], (size_t)w.row_bytes[(size_t)k]))
                    bits = w.name + " row " + std::to_string(r) + " (" + t.name + " row " + std::to_string(q.p->first + sr) + ") rebuilds, but plane '" +
                           e.plane[k].role + "' holds bits the GGUF's blocks don't give";
            if (++held == batch) { sha.update(back.data(), (size_t)(held * src_bytes)); held = 0; }
        }
    }
    sha.update(back.data(), (size_t)(held * src_bytes));
    const std::string got = sha.hex();
    if (got != sum) return t.name + ", rebuilt from the pack, has sha256 " + got.substr(0, 16) + "..., the published file's is " + sum.substr(0, 16) + "...";
    return bits;
}

/* Step 4 for every weight against the checksums in `sums`, a tensor a thread. */
void all_against_sums(const Pack& pack, int64_t hk, int64_t hv, std::vector<Weight>& ws, const std::map<std::string, std::string>& sums) {
    std::map<std::string, std::vector<Part>> by;
    for (Weight& w : ws) {
        int64_t row0 = 0;
        for (const Piece& p : w.pieces) {
            if (p.t) by[p.name].push_back({ &w, &p, row0 });
            row0 += p.rows;
        }
    }
    std::vector<std::vector<Part>*> todo;
    for (auto& it : by) todo.push_back(&it.second);
    auto bytes = [](const std::vector<Part>* v) { const Tensor& t = *(*v)[0].p->t; return t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3]; };
    std::sort(todo.begin(), todo.end(), [&](auto* a, auto* b) { return bytes(a) > bytes(b); });       /* the n-gram table alone is half of it */
    std::atomic<size_t> next{ 0 };
    std::mutex m;
    std::vector<std::pair<std::string, std::vector<Part>*>> bad;
    auto work = [&] {
        for (size_t i; (i = next++) < todo.size();) {
            std::vector<Part>& parts = *todo[i];
            const Tensor& t = *parts[0].p->t;
            std::string why;
            for (const Part& q : parts)
                if (!q.w->why.empty()) why = t.name + ": " + q.w->name + ": " + q.w->why;     /* steps 1 to 3 failed: no rows to take */
            const auto s = sums.find(t.name);
            if (why.empty() && s == sums.end()) why = "no sha256 was given for " + t.name;
            if (why.empty()) why = against_sum(pack, hk, hv, t, parts, s->second);
            if (!why.empty()) { std::lock_guard<std::mutex> l(m); bad.push_back({ why, &parts }); }
        }
    };
    std::vector<std::thread> pool;
    for (unsigned i = 0; i < std::max(1u, std::min(16u, std::thread::hardware_concurrency())); ++i) pool.emplace_back(work);
    for (std::thread& t : pool) t.join();
    for (auto& b : bad)
        for (Part& q : *b.second)
            if (q.w->why.empty()) q.w->why = b.first;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3 && argc != 4) {
        std::fprintf(stderr, "usage: pack_roundtrip PACK.rad FILE.gguf [SUMS] < jobs\n");
        return 2;
    }
    try {
        const Pack pack(argv[1]);
        const Source src(argv[2]);
        const int64_t hk = src.meta("qwen4exp.ssm.group_count", 0);
        const int64_t hv = src.meta("qwen4exp.ssm.time_step_rank", 0);
        std::map<std::string, std::string> sums;
        if (argc == 4) {
            std::ifstream f(argv[3]);
            for (std::string sum, name; f >> sum >> name;) sums[name] = sum;
            if (sums.empty()) throw std::runtime_error(std::string("no checksums in ") + argv[3]);
        }
        const auto print = [](const Weight& w) {
            if (w.why.empty())
                std::printf("OK %s %s %lld %lld\n", w.name.c_str(), w.type.c_str(), (long long)w.rows, (long long)w.blocks);
            else
                std::printf("FAIL %s %s %s\n", w.name.c_str(), w.type.c_str(), w.why.c_str());
            std::fflush(stdout);
        };
        std::vector<Weight> all;
        std::string text;
        int jobs = 0;
        while (std::getline(std::cin, text)) {
            if (text.empty()) continue;
            std::istringstream in(text);
            Weight w;
            int64_t np = 0, nq = 0;
            in >> w.name >> w.rows >> w.cols >> np;
            w.jp.resize((size_t)std::max<int64_t>(np, 0));
            for (JobPlane& j : w.jp) in >> j.role >> j.offset >> j.bytes;
            in >> nq;
            w.pieces.resize((size_t)std::max<int64_t>(nq, 0));
            for (Piece& p : w.pieces) in >> p.name >> p.first >> p.rows >> p.value_rows;
            if (!in || w.name.empty() || w.rows <= 0 || w.cols <= 0 || np <= 0 || nq <= 0) {
                std::fprintf(stderr, "pack_roundtrip: bad job line: %s\n", text.c_str());
                return 2;
            }
            for (Piece& p : w.pieces)
                if (!(p.t = src.find(p.name))) w.why = "the GGUF has no tensor " + p.name;
            if (w.why.empty()) w.why = prepare(pack, hk, hv, w);
            ++jobs;
            if (argc == 4) { all.push_back(std::move(w)); continue; }
            if (w.why.empty()) w.why = against_file(pack, hk, hv, w);
            print(w);
        }
        if (argc == 4) {
            all_against_sums(pack, hk, hv, all, sums);
            for (const Weight& w : all) print(w);
        }
        std::fprintf(stderr, "pack_roundtrip: %d weights checked\n", jobs);
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "pack_roundtrip: %s\n", ex.what());
        return 2;
    }
    return 0;
}
