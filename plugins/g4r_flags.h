/* g4r_flags.h -- the compile switches are named -DG4R_X; before the rename to g4r they were -DQ4G_X, and the old name still
 * works when the new one isn't given. CMakeLists.txt includes this ahead of every source file. */
#pragma once
#if defined(Q4G_I8) && !defined(G4R_I8)
#define G4R_I8 Q4G_I8
#endif
#if defined(Q4G_I8_MAXM) && !defined(G4R_I8_MAXM)
#define G4R_I8_MAXM Q4G_I8_MAXM
#endif
#if defined(Q4G_HC_MAXM) && !defined(G4R_HC_MAXM)
#define G4R_HC_MAXM Q4G_HC_MAXM
#endif
#if defined(Q4G_I8_SKIPQ) && !defined(G4R_I8_SKIPQ)
#define G4R_I8_SKIPQ Q4G_I8_SKIPQ
#endif
#if defined(Q4G_I8_XXS_ALLM) && !defined(G4R_I8_XXS_ALLM)
#define G4R_I8_XXS_ALLM Q4G_I8_XXS_ALLM
#endif
#if defined(Q4G_W64_BENCH) && !defined(G4R_W64_BENCH)
#define G4R_W64_BENCH Q4G_W64_BENCH
#endif
#if defined(Q4G_FMA) && !defined(G4R_FMA)
#define G4R_FMA Q4G_FMA
#endif
