/* tools/devcc.sh only: the CPU stand-in (tests/inject_emu/rad_abi.h) and the few more names the plugin's host code needs to parse.
 * Nothing here is laid out as Radiance's ABI: a device-only compile reads the kernels, never these types. The card build reads the
 * real header from the SDK. */
#pragma once
#include "../inject_emu/rad_abi.h"
struct RadEncoding;
struct RadOpdDesc;
struct RadLayout;
struct RadFuseStep;
typedef int (*RadInitFn)(void*);
#define RAD_CHAIN_MAGIC 0x52434831u
#define RAD_CHAIN_KARG_OFF 0
#define RAD_CHAIN_CHECK 0
/* Dtype names the hc rows' host checks use; the numbers mean nothing here. */
enum { RAD_I8 = 201, RAD_F8E4M3 = 202 };
/* g4r_gdn_ru.hip's counter block refusal. */
enum { RAD_E_NOMEM = -60 };
