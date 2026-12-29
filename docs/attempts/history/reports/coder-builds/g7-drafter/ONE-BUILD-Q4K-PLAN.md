# One build step with a q4_K drafter (plan, 2026-12-14)

The maintainer's direction: the model can't be served from the GGUF directly, so the weights, the mmproj
and the drafter all go into the .rad in one build step (tools/convert.sh). No separate GGUF loader
for the drafter. This plans what that step needs so that a public q4_K drafter goes in with it and
its experts run on the plugin's q4_K kernels. Own branch only, nothing pushed, built on the finished
main once llama has pushed it.

## Where things stand

- convert.sh already does one step: skeleton.py (trunk + `--mmproj`) then rad-convert with the
  ggufimport recipe. The drafter rides along only from a Radiance donor container
  (`--mtp-list/--mtp-donor`, tools/drafter.py), re-encoded to Radiance's rotated int8 / 2-bit.
- On a GGUF trunk the MTP block forces rotated int8 for its linears and experts
  (qwen4exp_gguf.cpp, "the head's linears and experts read rotated int8": gh.w_bf16 = false,
  hhc.quant = 1). Only its token and head rows know GGUF types.
- The trunk's GGUF experts already run on the plugin's rows: MoeQ::probe sees expert_ggml and the
  trunk sets g.w_bf16. The head's probe (MoeQ::probe on mtp.layers.0.mlp.experts) is the same call.
- Plugin rows: MoE q4_K, iq4_xs, iq4_nl, iq3_s, iq3_xxs, iq2_s, q2_0. Dense q4_K, iq4_xs, iq2_s,
  iq3_s, iq4_nl, q2_0. Rescoring rows q6_K, q8_0. No q5_K, q6_K or q8_0 GEMM rows.

## Changes

1. convert.sh / skeleton.py: `--mtp-gguf FILE` beside `--mmproj`.
   - Reads the MTP GGUF's tensor list with gguflib and maps it onto the engine names with
     drafter.py's existing blk.48 -> mtp.layers.0.* tables (shared, not copied).
   - Writes the config keys (mtp_num_hidden_layers 1, mtp_num_experts from ffn_gate_inp) and stub
     rows for the quantised tensors; float tensors (norms, hyper-connection mixers, fc) go in as
     real data, with drafter.add_one's gain rule checked against the file.
   - Adds the recipe lines `mtp.*  ggufimport src=/m/<mtp>.gguf` and `blk.48.*` likewise, ahead of
     the trunk's rules, and mounts the file's folder read-only like the trunk's.
   - Skips the file's copy of token_embd / output (the trunk's are shared).
2. ggufimport.cpp: the head's engine names (mtp.layers.0.mlp.experts.E.gate_up / down,
   shared_expert) to the file's ffn_*_exps / ffn_*_shexp slices, the same splits the trunk uses.
   Refuse, never guess, a name with no source.
3. qwen4exp_gguf.cpp: when the head's experts probe as GGUF blocks (hc.expert_ggml), keep the head
   on the trunk's bf16-activation path (no rotation, gh.w_bf16 = true) so its MoE and linears take
   the plugin's GGUF rows. The int8 path stays for a donor head. A rad_note says which one ran.
4. Quant of the file:
   - Public Q4_K_M heads mix in q6_K (usually ffn_down and attn_v). Those have no GEMM row here.
     Either add q6_K GEMM rows (bigger job), or make a pure q4_K head once with llama.cpp's
     `llama-quantize --pure` from the public bf16 head (drluoto, 7.78 GB) on llama, if llama.cpp is
     already there. That keeps "a plain Hugging Face download" as the source and the build exact.
   - The 65k FR-Spec vocab heads need a token map in the draft head; leave for a second pass.

## Checks

- Host: a test that the skeleton lists every head tensor once and ggufimport finds a source for
  each, on a tiny made-up MTP GGUF (no download needed).
- llama: build, then output byte-identical to the depth-1 reference (the drafter only changes
  speed); acceptance with accept_sweep (R vs the q4_K head); a kernel trace to see the head's
  cost against the current donor head.

## Costs

- Download 1.9-2.8 GB (Q4_K_M) or 7.8 GB (bf16).
- Any rebuild writes a new .rad: the same 26 GiB disk question on llama as B11.
- Base file unchanged (sha256 b3877a7d...f3ba).

## The build is also a test of the build script (the maintainer, 14 Dec)

The new drafter build runs tools/convert.sh end to end (GGUF -> .rad: weights, mmproj, drafter in
one step) and checks its output against the current model file.

- A. Rebuild with today's drafter (the donor head, same recipe). Expect the same file as the one
  served now: compare sha256 first; if only the header or order differs, compare every tensor's
  name, encoding, shape and bytes (rad-info -v listings plus a hash of each tensor's byte range).
  Any difference is a finding about the build script, reported before going on.
- B. Build with the q4_K drafter. Every trunk and mmproj tensor must match A byte for byte; only
  the mtp.* and blk.48.* tensors may differ. A small script reports anything else that changed.
- Then serve B: output byte-identical to the depth-1 reference, acceptance sweep, kernel trace.
- Disk: A and B are each a full .rad (about 26 GiB). Run them one after the other, and keep only
  what the maintainer wants kept; nothing is deleted without his yes.

## Are there public q4-only heads? (checked 14 Dec)

None found. Every public 4-bit MTP head for the Flash-Next is a Q4_K_M mix:
- aiconjured (Ollama) Q4_K_M head, per-tensor types from its blob page: Q4_K 13 (attn q/k/o,
  gate/up experts and shared, eh_proj), Q8_0 2 (ffn_down_exps, ffn_down_shexp), Q6_K 3 (attn_v,
  hc_ffn_down, output), Q5_0 3 (hc up mixers), BF16 2 (indexer projections), F32 11 (norms, router).
  Names are llama.cpp's blk.48.* / blk.48.nextn.* (useful for the name map).
- drluoto Q4_K_M 2.79 GB and Unsloth Q4_K_M (1.91 GB shared): per-tensor types not shown; Q4_K_M
  normally keeps ffn_down and attn_v above q4, as above.
- No Q4_0, Q4_K_S or pure-q4 MTP head published. MLX 4-bit heads exist but Radiance can't load MLX.
Our plugin has no q4_K quantiser (ggufimport only copies blocks), so the fallback stays a one-off
`llama-quantize --pure Q4_K` (with --allow-requantize from a Q8_0 head, or from the bf16 head).

## Is it worth it against today's drafter? (14 Dec, estimate, unmeasured)

Today's drafter came out of the Radiance build: rotated int8 layer, 2-bit draft head. Of the
~4.4 ms drafting costs a step, the drafter's quant only touches the MTP block's own weight reads
(part of the unsplit 1.5-2 ms) and the 0.29 ms head. The biggest part, the second verify row's
experts (~2.1 ms), is the trunk and doesn't change. One MTP layer reads about one trunk layer's
weights (~0.3 ms at the trunk's speed); int8 -> q4_K halves those bytes, so roughly 0.1-0.3 ms a
step, +0.5 to +1.7 %. q4_K is coarser than int8, so acceptance may drop a point or two (-0.55 %
each). Net: about 0 to +1 %, could be negative. Not worth a rebuild and 26 GiB by itself.
Any other drafter, including one picked from another RAD build, needs the same rebuild.
Better next: the D0 profile (what the 1.5-2 ms actually is), then D1 / D3 / D4 / S1.
