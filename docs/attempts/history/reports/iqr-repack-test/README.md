# One-layer test: GGUF experts re-encoded as IQR at the same bits

The question: can one layer of the Coder GGUF's routed experts be re-encoded in Radiance's own formats
(trellis `uK` for gate_up, the w4nl codebook for down), at no more bits than the GGUF spends, so that
the layer's outputs stay close to what the GGUF model computes? Nothing from ISTA-DASLab beyond the GGUF
is needed:

- the target is the GGUF's own weights, decoded exactly (`dec.so`, built from this checkout's kernels);
- the fit uses the inputs the GGUF model itself feeds that layer, recorded by Radiance's calibration tap
  while it runs the served `.rad` over a corpus (the layer's input Hessian, RADGRAM2);
- the converter is stock `rad-convert` (libquant's GPTQ with the trellis and codebook rules IQR-V4 uses).

The fitted error is measured on a second, held-out corpus, so it is not measured on the inputs the fit saw.

## Why a stand-in checkpoint

Radiance chooses the expert format once for the whole model, so one trellis layer among GGUF layers
cannot be served, and an end-to-end KL is not possible until every layer is converted. This test
measures the layer instead: relative output error `tr(D H D') / tr(W H W')`, D = GGUF weight minus the
re-encoded one, H the held-out input Hessian (per expert for down when it was routed enough rows).

libquant quantises one weight at a time, so the experts are handed to it inside a small stock qwen3
checkpoint (one layer an expert, no plugin needed). The `gptqsim` quantiser stores what the trellis
decodes to as plain bf16, which `measure` reads back.

## Variants

| variant | gate_up | down | what it shows |
|---|---|---|---|
| exact | int8 | int8 | the pipeline is lossless (error about 0.6 %) |
| rtn | trellis at the GGUF's bits | w4nl (iq4_nl) or trellis | re-rounding alone, no fit |
| fit | same, GPTQ against the recorded inputs | same, fitted | the output-matched repack |
| fit1 | one bit more, fitted | one bit more | what an extra bit buys |

Bits: iq2_s 2.56 → u2 (2.01); iq3_xxs 3.06 and iq3_s 3.44 → u3 (3.01); q2_0 down 2.25 → u2 (2.05);
iq4_nl down 4.5 → w4nl64 (4.125). The new form is never larger.

## Run (on the machine with the model and the card)

```
cd ~/gguf-on-radiance
GGUF=/path/to/...IQ1_M-00001-of-00002.gguf bash /path/to/iqr-repack-test/repack.sh check
GGUF=... bash /path/to/iqr-repack-test/repack.sh all
```

`all` = check, dec, census, corpus, calib (GPU, two runs over about 190k tokens each), proxy,
then convert + measure for each variant (CPU by default, about 140 core-seconds an expert for trellis
gate_up; `GPU=1` converts on the card), then report. Everything goes under `build/iqr-repack`;
delete it to undo. The calibration run needs the card to itself and refuses if any container runs.

## Reading the result

`report` prints, for each variant, the routing-weighted mean, plain mean and worst expert of the
relative output RMS error on the held-out corpus. For scale, the same table's `exact` row is the
floor, and `rtn` is what simple re-rounding costs. If `fit` comes out close to `exact` at the same
bits, a whole-model conversion (all 48 layers, then KL and speed against the GGUF pack) is worth it.

## Checked in the cloud

- `dec.so` matches gguf-py bit for bit on random blocks of every type here, and llama.cpp's q2_0 vectors.
- On a synthetic GGUF shaped like the Coder's experts, every step runs; `exact` reproduces rad-convert's
  own error figure, and the fit cuts output error several-fold on synthetic Hessians.
- Not checkable without the card: that the calibration tap records over GGUF-format experts. `calib`
  stops with a clear message if the files are missing.
