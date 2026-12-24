/* The ops core's vocabulary does not have, declared identically by every library that has a row for them:
 * g4r_ssm_regroup, and g4r_ple_conv (ple_conv with an f16 weight).
 * And g4r_inject, G4R_INJ's test op (at the end). (G3's folded forms, B5, B4, B3 and B13, lost and are gone: docs/attempts.) */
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
static const RadParamSpec kG4rPleConvP[] = {
    { "M", RAD_P_INT, RAD_REQUIRED, 0 },        { "n", RAD_P_INT, RAD_REQUIRED, 0 },
    { "width", RAD_P_INT, RAD_REQUIRED, 0 },    { "dilation", RAD_P_INT, RAD_REQUIRED, 0 },
    { "dtype", RAD_P_STR, RAD_REQUIRED, 0 },
};
static const RadOperandSpec kG4rPleConvO[] = {
    { "x", RAD_OPD_IN, 0 },            { "w", RAD_OPD_WEIGHT, 0 },     { "conv_state", RAD_OPD_INOUT, 0 }, { "cu", RAD_OPD_IN, 0 },
    { "resid", RAD_OPD_IN, 1 },        { "cache_idx", RAD_OPD_IN, 1 }, { "has_init", RAD_OPD_IN, 1 },
    { "num_accepted", RAD_OPD_IN, 1 }, { "y", RAD_OPD_OUT, 0 },
};
static const RadOpSchema kG4rPleConvSchema = {
    "g4r_ple_conv", kG4rPleConvP, 5, kG4rPleConvO, 9, "Radiance's ple_conv, operand for operand, with `w` in f16",
};
/* G4R_INJ's op (g4r_inject.hip): x [M, n] changed in place by the rule G4R_INJ gives for (site, layer). Only issued when a rule
 * names the site, so a model plugin without rules declares none. */
static const RadParamSpec kG4rInjectP[] = {
    { "M", RAD_P_INT, RAD_REQUIRED, 0 },    { "n", RAD_P_INT, RAD_REQUIRED, 0 },
    { "site", RAD_P_INT, RAD_REQUIRED, 0 }, { "layer", RAD_P_INT, RAD_REQUIRED, 0 },
    { "dtype", RAD_P_STR, RAD_REQUIRED, 0 },
};
static const RadOperandSpec kG4rInjectO[] = { { "x", RAD_OPD_INOUT, 0 } };
static const RadOpSchema kG4rInjectSchema = {
    "g4r_inject", kG4rInjectP, 5, kG4rInjectO, 1, "x[M, n] in place: a known error by the rule for (site, layer), for accuracy tests",
};
