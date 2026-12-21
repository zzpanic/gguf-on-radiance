/* The op core's vocabulary does not have, declared identically by every library that has a row for it:
 * g4r_ssm_regroup. (G3's folded forms, B5, B4, B3 and B13, lost and are gone: docs/attempts.) */
#pragma once
#include "rad_abi.h"

static const RadParamSpec kG4rRegroupP[] = {
    { "M", RAD_P_INT, RAD_REQUIRED, 0 },        { "head_v", RAD_P_INT, RAD_REQUIRED, 0 },
    { "n_head_v", RAD_P_INT, RAD_REQUIRED, 0 }, { "n_group", RAD_P_INT, RAD_REQUIRED, 0 },
    { "dtype", RAD_P_STR, RAD_REQUIRED, 0 },
};
static const RadOperandSpec kG4rRegroupO[] = { { "x", RAD_OPD_IN, 0 }, { "y", RAD_OPD_OUT, 0 } };
static const RadOpSchema kG4rRegroupSchema = {
    "g4r_ssm_regroup", kG4rRegroupP, 5, kG4rRegroupO, 2,
    "y[M, n_head_v * head_v]: head p = r * n_group + k takes x's head k * (n_head_v / n_group) + r",
};

