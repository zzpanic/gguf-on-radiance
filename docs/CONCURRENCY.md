# Serving several requests at once

The default serves **two requests at once**, each with up to 256K tokens of context. Totals for Flash-Next Coder:

| requests at once | tok/s in total | tok/s each |
|---|---|---|
| 1 | 93-100 | the same |
| 2 (default) | 127-142 | 65-70 |
| 3 | 148-154 | about 50 |
| 4 | 158-160 | 40 |

Three and four were measured with 128K of context each; more than four was never tried. Hy4.1-flash also serves two, of 128K each: 54.0 tok/s in total against 43.8 with one.

## To serve three or four

Set `max-num-seqs`, and `checkpoint-slots` and `host-pool-mib` with it ([SERVE.md](SERVE.md#how-much-system-ram) has the amounts). The fast
int8 expert kernels cover four requests in a build from this branch. v0.1.4's cover two, and it needs the `i8m16` build of
`tests/build_variants.sh` with `G4R_I8_ROWS=8`.

A step works on requests x (1 + draft depth) token rows: 2, 4, 6 or 8 at the default depth of 1. Past `G4R_I8_ROWS` the experts fall to
the exact kernels, which are slower and give slightly different numbers. Past 16 rows no decode kernel applies.

## How memory is shared

One pool of 128K to 512K tokens serves both requests. What they don't use holds experts, so a long context pushes experts out to system
RAM and decode slows. A finished conversation's cache moves to system RAM (`prefix-cache-mib: 7168`, two full sessions), which gives the
card back to the experts and makes the next turn quick: 5.5 s for a 246K-token prompt sent again.

Two 251,000-token requests sent together both start answering after about 167 s, then run at 29-34 tok/s each.

## When a request's text can change

At temperature 0 a request gives the same text as it would alone, except when:

- it shares steps with another request: which steps they share varies, and so can the text;
- a prompt arrives while it is decoding, since those steps use the prompt kernels;
- it runs beside one much longer, since attention picks one kernel for the whole step.

How this was worked out and measured: [attempts/2026-12-16-concurrency.md](attempts/2026-12-16-concurrency.md).
