# DFlash2 drafter on the Coder: what was checked, and the tap patch

Checked against gguf-on-radiance at b4fdbf7 (read-only clone), llama.cpp master a48159c, and the
incoai/Qwen3.8-Flash-Next-DFlash2 repo (config.json and patches/qwen38-dflash2-capture.patch).
Nothing was built or run on a GPU.

## The three conversion guesses (tools/dflash_gguf.py): all right, no converter patch

1. Norm names. Right. llama.cpp gguf-py tensor_mapping.py maps HF `model.hidden_norm` to
   `enc.output_norm` (ENC_OUTPUT_NORM, commented "dflash") and `model.norm` to `output_norm`.
2. Layer ids = GGUF `dflash.target_layers` minus one. Right. llama.cpp conversion/qwen.py
   (DFlashModel) writes `target_layers = [i + 1 for i in target_layer_ids]`; incoai config.json
   has `target_layer_ids: [5, 15, 25, 35, 45]`.
3. Conv axis order. Right. The llama.cpp converter transposes neither `attention_conv.base_kernel`
   nor `kernel_projection`; src/models/dflash2.cpp reads base ne {n_embd, kernel, 2}, i.e. HF
   shape (2, 2, 2560), which is what gguflib's reversed `shape` gives.

## The tap: wrong for this drafter

The plugin taps `a_x.x`, the normed block input of layer i + 1 after the hyper-connection read.
That choice was measured on RadixArk's Qwen4 drafter (56 % vs 45 % first-position acceptance).
incoai's own capture patch says the Flash-Next drafter was trained on the completed output of layer i
(zero-based), averaged over the four hyper-connection streams:
`hidden_states.unflatten(-1, (hc_count, hidden_size)).mean(dim=-2)`, asserted for layers
[5,15,25,35,45]. llama.cpp's DFlash2 support feeds the same stream mean (hc_stream_mean).

`qwen4exp-df2-tap-mean.patch` (applies with `git apply` at b4fdbf7) adds RADIANCE_DF2_TAP=mean:
the tap becomes `pool_rows` at k = hc over `b_h` (h_wide), issued at the same points, where b_h holds
layer i's completed output. Unset, behaviour is unchanged, so one build gives a straight A/B.
The server log prints "DFlash2 taps: ..." to show which tap is on.

Syntax: the patch applies cleanly, brackets balance, and the changed declaration and issue_taps
compile with g++ and clang++ against stubs. A real build needs Radiance's core headers, which are not
in the repo, so it has not been compiled for real.

Assumptions to confirm on the first run:
- `pool_rows` with k = hc averages k consecutive n-wide groups (stream-major, like the reference's
  unflatten). Inferred from the plugin's own comments (declare_dflash2 still calls the taps
  "the wide stream's sub-stream means", which looks like an earlier version of this op).
- The fused write-read (hc_write_read) leaves layer i's write applied in b_h by the time the read
  returns. One run with RADIANCE_HC_WRITE_READ=0 should give the same acceptance.
- If the PLE layer sits right after a tap layer, the mean includes the PLE injection; unknown whether
  SGLang's capture does.

## The rerank with a q6_K head: most likely skipped, not proven

- declare_dflash2 passes `o.head_w = m.w_lm_head`, and that weight is declared at the GGUF
  codes' dtype (`weight_codes_dtype(..., "output.weight", ...)`; skeleton.py passes output.weight
  through), so the head is q6_K, not int8. The comment there calling it "this model's int8 one" is
  out of date for this plugin.
- The plugin's own MTP head never reranks over a GGUF lm_head: rad_block_mtp_hc.h passes
  `rad_weight(0)` to declare_rerank when the head is a llama.cpp type, and the plugin logs
  "--draft-coupling is off: the head is not reranked over a GGUF lm_head".
- The DFlash2 side lives in Radiance core (arch/common/rad_block_dflash2.h), which is not in the
  repo, so what it does with a q6_K head_w is unread. If it skips, the drafter's tokens come straight
  from its 2-bit head. Grep the serve log for "rerank" to settle it.

## What to rerun locally

No re-convert and no re-append: the converter is right and the taps live in the plugin.
1. Apply the patch, rebuild (tests/build_variants.sh, or only the int8 serve build).
2. For tap in read, mean and draft length 3, 7:
   Q4G_HOME=build/serve-i8-5/radiance_home Q4G_ENV="-e Q4G_I8=1 -e RADIANCE_DF2_TAP=$tap" \
     SERVE_LOG=build/df2-$tap-$n.log tests/start_server.sh serve/coder-dflash2-$n.yaml
   python3 -I tests/mtp_sweep.py df2-$tap-$n 1 build/df2-$tap-$n.json
3. Once at mean, 3 tokens, add `-e RADIANCE_HC_WRITE_READ=0` to check the fused write-read.
4. Compare with MTP depth 1 at 82.5 tok/s, check greedy output matches depth 0, and grep the logs for
   "DFlash2 taps" and "rerank".
