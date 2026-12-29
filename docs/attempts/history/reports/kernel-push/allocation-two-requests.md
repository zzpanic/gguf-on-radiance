Calculated, not measured: gains are each candidate's best estimate with two requests, KL is the error model's (r x 0.0007). zero = the same bits; order = only the order of exact sums changes (paid in the floor, once).

| Candidate | Class | ms saved a step (range) | r | mean KL | KL range | ms per 0.001 KL |
|---|---|---|---|---|---|---|
| 16-wave dense blocks from two token rows (G4R_GV_W16=2) | zero | 0.67 (0.4-0.8) | 0 | 0 | 0-0 | free |
| n-gram rows: scales in RAM and a row cache (G4R_NGRAM_SCALES, then G4R_NGRAM_CACHE if the simulator says so) | zero | 0.4 (0.1-0.8) | 0 | 0 | 0-0 | free |
| hyper-connections in one launch with the up loads before the wait (aiter #9307) | zero | 0.4 (0-0.9) | 0 | 0 | 0-0 | free |
| dense token values held in registers (G4R_GV_HOLD, same bits) | zero | 0.2 (-0.1-0.5) | 0 | 0 | 0-0 | free |
| uniform wave number in the dense pair rows (G4R_GV_UNI) | zero | 0.2 (0-0.5) | 0 | 0 | 0-0 | free |
| expert decode with no barrier (same sums, candidate) | zero | 0.1 (0-0.3) | 0 | 0 | 0-0 | free |
| one launch for dense matrices sharing an input (candidate) | order | 0.1 (0-0.45) | 0 | 0 | 0-1.32e-10 | free |
| router, top-k and plan in one launch (Strata 10818) | zero | 0.1 (0-0.2) | 0 | 0 | 0-0 | free |
| shared expert inside the routed launch, at its own type (other order, candidate) | order | 0.3 (0.1-0.5) | 1.1e-07 | 7.7e-11 | 9.55e-12-8.17e-10 | 3.9e+06 |
| SWMMAC bf16 dense rows at 3-8 token rows (other order, candidate) | order | 0.2 (0-1) | 1.1e-07 | 7.7e-11 | 9.55e-12-8.17e-10 | 2.6e+06 |
| f16 linear-attention state (candidate) | lossy | 0.1 (-0.2-0.2) | 0.0127 | 8.88e-06 | 1.22e-06-5.71e-05 | 11 |
| SWMMAC int8 dense rows (G4R_GV_I8's rounding, other order, candidate) | lossy | 1.25 (1-1.6) | 0.235 | 0.000164 | 5.87e-05-0.000563 | 7.6 |
| int8 dense rows (G4R_GV_I8) | lossy | 1.2 (1-1.4) | 0.235 | 0.000164 | 5.87e-05-0.000563 | 7.3 |
| fewer experts, top 9 of 10 (G4R_TOPK=9) | lossy | 0.35 (0.25-0.45) | 2.39 | 0.00168 | 0.000557-0.00557 | 0.21 |
| fewer experts, top 8 of 10 (G4R_TOPK=8) | lossy | 0.7 (0.5-0.9) | 7.41 | 0.00519 | 0.00172-0.0172 | 0.13 |
| int8 prompt experts (candidate) | lossy | 0 (0-0) | 0.14 | 9.78e-05 | 3.35e-05-0.000335 | 0 |

**Budget 0.004 above today's build:** 12 candidates, 4.17 ms a step (1.55-7.20), KL 0.00185 of it new (total 0.00185); a 23.7 ms step becomes 19.53: 190 tok/s from 156.2, if acceptance holds.
- 16-wave dense blocks from two token rows (G4R_GV_W16=2): 0.67 ms, KL 0
- n-gram rows: scales in RAM and a row cache (G4R_NGRAM_SCALES, then G4R_NGRAM_CACHE if the simulator says so): 0.4 ms, KL 0
- hyper-connections in one launch with the up loads before the wait (aiter #9307): 0.4 ms, KL 0
- dense token values held in registers (G4R_GV_HOLD, same bits): 0.2 ms, KL 0
- uniform wave number in the dense pair rows (G4R_GV_UNI): 0.2 ms, KL 0
- expert decode with no barrier (same sums, candidate): 0.1 ms, KL 0
- one launch for dense matrices sharing an input (candidate): 0.1 ms, KL 0
- router, top-k and plan in one launch (Strata 10818): 0.1 ms, KL 0
- shared expert inside the routed launch, at its own type (other order, candidate): 0.3 ms, KL 7.7e-11
- SWMMAC int8 dense rows (G4R_GV_I8's rounding, other order, candidate): 1.25 ms, KL 0.000164
- f16 linear-attention state (candidate): 0.1 ms, KL 8.88e-06
- fewer experts, top 9 of 10 (G4R_TOPK=9): 0.35 ms, KL 0.00168

**Budget 0.015 from zero (the served shortcuts' 0.000103 taken off):** 12 candidates, 4.52 ms a step (1.80-7.65), KL 0.00536 of it new (total 0.00546); a 23.7 ms step becomes 19.18: 193 tok/s from 156.2, if acceptance holds.
- 16-wave dense blocks from two token rows (G4R_GV_W16=2): 0.67 ms, KL 0
- n-gram rows: scales in RAM and a row cache (G4R_NGRAM_SCALES, then G4R_NGRAM_CACHE if the simulator says so): 0.4 ms, KL 0
- hyper-connections in one launch with the up loads before the wait (aiter #9307): 0.4 ms, KL 0
- dense token values held in registers (G4R_GV_HOLD, same bits): 0.2 ms, KL 0
- uniform wave number in the dense pair rows (G4R_GV_UNI): 0.2 ms, KL 0
- expert decode with no barrier (same sums, candidate): 0.1 ms, KL 0
- one launch for dense matrices sharing an input (candidate): 0.1 ms, KL 0
- router, top-k and plan in one launch (Strata 10818): 0.1 ms, KL 0
- shared expert inside the routed launch, at its own type (other order, candidate): 0.3 ms, KL 7.7e-11
- SWMMAC int8 dense rows (G4R_GV_I8's rounding, other order, candidate): 1.25 ms, KL 0.000164
- f16 linear-attention state (candidate): 0.1 ms, KL 8.88e-06
- fewer experts, top 8 of 10 (G4R_TOPK=8): 0.7 ms, KL 0.00519
