/* Just enough of Radiance's header for tests/float_types_check.cpp to include plugins/qwen4exp_gguf/g4r_float_types.h without the SDK. */
#pragma once
#include <cstdint>
#include <initializer_list>
enum { RAD_OK = 0, RAD_E_INVAL = -1, RAD_F32 = 1, RAD_F16 = 2, RAD_BF16 = 3 };
struct RadModelMeta { const char* types; };
struct RadBuilder;
struct RadWeightGroup {};
using rad_weight = int;
inline const char* rad_meta_gets(const RadModelMeta* m, const char*, const char*) { return m->types; }
namespace rad::arch {
inline rad_weight decl_w(RadBuilder*, const char*, uint32_t dt, std::initializer_list<int64_t>, int, int, RadWeightGroup, int,
                         std::initializer_list<int64_t>) { return (int)dt; }
}
