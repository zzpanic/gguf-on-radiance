# Measurement science and error injection for attributing a model's output error to individual kernels

Scope: a GUM-style uncertainty budget for a whole model, how one kernel's rounding reaches output KL, how contributions combine, how to
attribute the total, how to design injection runs that really test a theoretical error model, and how uncertain the measurement itself
is. Builds on the first pass (00-first-pass-and-brief.md: Higham-Mary 2019, bias-aware analysis 2404.12556, Beyond atol/rtol, GUM S1,
Verificarlo, Widrow, 2611.12634, 2607.12266). General for any model; Flash-Next / R9700 numbers appear only as the worked example.

Reading status (honest): GUM JCGM 100 read in full up to clause 7 (an Oxford-hosted copy; Annex F and G not reached). JCGM 101 read
through clause 7.9.2 (OIML copy; clause 8 and 9 not reached: the fetch tool stops at 120k characters). JCGM 102 and NIST TN 1297 not
read. Connolly-Higham-Mary read in full (author's preprint). Croci et al. review read (first 100k characters). "Quantization Error Is
Spectrally Flat" (2609.33923): **summary only** (alphaXiv abstract page; the arXiv HTML was rate-limited twice by the fetch service,
not refused by the site; the alphaXiv PDF viewer did not load). KBBQ (2609.08135) and the signal-noise paper (2608.08188) read via
full-PDF extraction. Shapley/Sobol paper, Campolongo Morris paper, CESTAC/MCA confidence paper, Davidson stable-law bootstrap read in part.

---

## 1. What does the GUM framework say, and how does each part map onto a model's error budget?

### Takeaway
The GUM's law of propagation (first-order Taylor, variances times squared sensitivity coefficients, plus covariance terms) is the right
skeleton for a per-kernel budget, but KL is a quadratic (not linear) function of the logit error, so the GUM's own "nonlinear, use higher
terms or Monte Carlo" clauses apply: the budget must be built on the logit/hidden-state error, then mapped to KL, and validated by a
Supplement-1-style Monte Carlo (injection) run. Known systematic effects (biases) are meant to be corrected, not folded into the
uncertainty; where one cannot correct them (a kernel's deterministic rounding bias), they must be carried as a separate bias term.

### Cited Findings
- **Law of propagation, uncorrelated inputs (GUM 5.1.2, eq. 10):** u_c²(y) = Σᵢ (∂f/∂xᵢ)² u²(xᵢ); the GUM calls it "based on a first-order
  Taylor series approximation." **Sensitivity coefficients (5.1.3, eq. 11):** cᵢ ≡ ∂f/∂xᵢ, contribution uᵢ(y) ≡ |cᵢ| u(xᵢ). **5.1.2 NOTE:**
  "When the nonlinearity of f is significant, higher-order terms in the Taylor series expansion must be included." — [JCGM 100:2008 (GUM), Oxford-hosted copy](https://users.physics.ox.ac.uk/~palmerc/Datafiles/BIPM.pdf); [BIPM DOI page](https://www.bipm.org/en/doi/10.59161/jcgm100-2008e)
- **Correlated inputs (GUM 5.2):** eq. (10) is valid only for independent/uncorrelated inputs (5.2.1). Eq. (13): u_c²(y) = Σᵢ cᵢ² u²(xᵢ) +
  2 Σᵢ Σ_{j>i} cᵢ cⱼ u(xᵢ,xⱼ). Eq. (14): r(xᵢ,xⱼ) = u(xᵢ,xⱼ)/[u(xᵢ)u(xⱼ)], −1 ≤ r ≤ +1. Eq. (16): u_c² = Σ cᵢ²u²(xᵢ) + 2 ΣΣ cᵢcⱼ u(xᵢ)u(xⱼ) r(xᵢ,xⱼ). —
  [GUM](https://users.physics.ox.ac.uk/~palmerc/Datafiles/BIPM.pdf)
- **Fully correlated case (GUM 5.2.2 NOTE 1):** when every pair has r = +1, "The combined standard uncertainty uc(y) is thus simply a linear
  sum of terms" (u_c = Σ |cᵢ| u(xᵢ)); the GUM's resistor example shows the uncorrelated formula then gives a wrong (too small) result. —
  [GUM](https://users.physics.ox.ac.uk/~palmerc/Datafiles/BIPM.pdf)
- **Type A (4.2):** variance of the mean s²(q̄) = s²(q)/n (eq. 5), with ν = n − 1 degrees of freedom, which "should always be given."
  Relative uncertainty of a standard deviation (4.3.2 NOTE / Table E.1): σ[s(q̄)]/σ(q̄) ≈ [2(n−1)]^(−1/2) for normal q (so n = 10 runs
  gives a ~24 % uncertain s; n = 50 gives ~10 %). — [GUM](https://users.physics.ox.ac.uk/~palmerc/Datafiles/BIPM.pdf)
- **Type B (4.3):** rectangular of half-width a: u² = a²/3 (eq. 7); triangular: a²/6 (eq. 9b); normal with 99.73 % limits a: a²/9. —
  [GUM](https://users.physics.ox.ac.uk/~palmerc/Datafiles/BIPM.pdf)
- **Systematic effects (3.2.3-3.2.4):** "It is assumed that the result of a measurement has been corrected for all recognized significant
  systematic effects"; the uncertainty of a correction is not the bias itself. 6.3.1 NOTE (pointing to F.2.4.5): "only in very special
  circumstances should corrections for known significant systematic effects not be applied." — [GUM](https://users.physics.ox.ac.uk/~palmerc/Datafiles/BIPM.pdf)
- **Expanded uncertainty (6.2.1 eq. 18, 6.3.3):** U = k·u_c; k = 2 ≈ 95 % and k = 3 ≈ 99 % for approximately normal output with enough
  effective degrees of freedom (G.4 / Table G.2 for checking). — [GUM](https://users.physics.ox.ac.uk/~palmerc/Datafiles/BIPM.pdf)
- **Welch-Satterthwaite** is the GUM's way to get effective degrees of freedom (G.4.1), and it "relies on several assumptions that are hard
  to verify." Monte Carlo practice typically uses K ≈ 10⁶ draws. — [Stoudt, Pintar & Possolo, "Coverage Intervals", J. Res. NIST 126 (2021)](https://nvlpubs.nist.gov/nistpubs/jres/126/jres.126.004.pdf)
- **When the GUM framework may fail (JCGM 101 5.7-5.8, Introduction):** linearisation "an inadequate representation"; output PDF departs
  appreciably from Gaussian/t (marked asymmetry → "unrealistic coverage intervals"); a dominant non-Gaussian input (5.7.2 Note 4); LPU
  needs f "continuously differentiable ... in the neighbourhood of the best estimates" and negligible omitted terms (5.8.1). For linear
  models with Gaussian inputs MCM "yields results consistent with the GUM uncertainty framework" (5.4.2). — [JCGM 101:2008 / OIML G 1-101](https://www.oiml.org/en/files/pdf_g/g001-101-e08.pdf)
- **Monte Carlo sample size (JCGM 101 7.2):** M should be at least 10⁴ times 1/(1−p) for a 100p % coverage interval (p = 0.95 → M ≥ 2×10⁵);
  NOTE: M = 10⁶ often gives a 95 % interval length correct to one or two significant digits. Agreement improves like M^(−1/2) (5.9.6 Note 2). —
  [JCGM 101](https://www.oiml.org/en/files/pdf_g/g001-101-e08.pdf)
- **Adaptive MCM and numerical tolerance (JCGM 101 7.9, 3.20, eq. 18):** write a result with n_dig meaningful digits as z = c × 10^ℓ (c an
  n_dig-digit integer); tolerance δ = ½ × 10^ℓ (e.g. u(y) = 0.000 35 g → δ = ½ × 10⁻⁵ g). Trials are added until twice the standard
  deviation of each result of interest is below δ. — [JCGM 101](https://www.oiml.org/en/files/pdf_g/g001-101-e08.pdf)
- **Coverage intervals (JCGM 101 5.3):** probabilistically symmetric (α = (1−p)/2 tails) vs shortest; they coincide for symmetric PDFs;
  in the 5.3.6 example the 95 % symmetric interval is 1.76 units, the shortest 1.69. — [JCGM 101](https://www.oiml.org/en/files/pdf_g/g001-101-e08.pdf)

### Inferences
- **Mapping the maintainer's classes onto GUM inputs.** Output quantity Y = KL(p_ref ‖ p_served) on a fixed text (or the logit error vector).
  Inputs Xᵢ: (1) weight error of the pack (fixed for a given pack: a *systematic*, deterministic input, not random), (2) each kernel's
  arithmetic error (deterministic for a fixed kernel, input and reduction order; behaves "random" only across tokens/positions), (3) the
  reference (an fp32/fp64 "ideal" implementation; its own residual is a Type B input — e.g. 2611.12634 found fp32 vs bf16 references
  disagree on 12 % of routing decisions, first pass), (4) KV-cache quantisation. The GUM notion that a known bias is *corrected* maps to
  "subtract the measured bias of a kernel class from the budget only if you actually remove it in the kernel"; otherwise it stays a
  bias term (see §2), not a variance.
- **Type A vs Type B in this setting.** Type A: KL measured over many tokens/prompts, seed repeats, batch-1-vs-batch-N repeats. Type B:
  per-kernel analytic bounds (Higham γ_n, Widrow q²/12, uniform-rounding a²/3 with a = ½ulp → u² = ulp²/12), vendor/format specs.
- **Because KL is a quadratic form in the logit error (§3), the GUM law cannot be applied to KL directly**: at the reference point the
  first derivative of KL is zero, so eq. (10) would give u_c(KL) = 0. This is exactly the "nonlinearity significant" case of 5.1.2 NOTE.
  Propagate variances/covariances to the *logit (or final hidden state) error*, then compute E[KL] ≈ ½ tr(F Σ_δ) + ½ m'Fm (§3). Validate
  that step with a Supplement-1 Monte Carlo: injection runs are MCM draws.
- **Degrees of freedom matter for kernels with few repeats:** a 10-run spread estimate is ±24 % uncertain (GUM 4.3.2 NOTE), so a
  "kernel A contributes 1.2× of the harmless-change level" claim needs ~50 paired runs before the second digit means anything.

### Gaps
- JCGM 101 clause 8 (validating the GUM framework against MCM) was not reached. From recollection only, **unverified**: compute
  d_low = |y − U_p − y_low| and d_high = |y + U_p − y_high| (GUM interval vs MCM interval endpoints) and accept the GUM framework if both are
  ≤ δ (the numerical tolerance above). Check against the PDF before quoting.
- JCGM 102 (Supplement 2, multivariate: vector outputs, covariance matrices U_y = C_x U_x C_xᵀ) and NIST TN 1297 not read in this pass.
- GUM Annex G (Welch-Satterthwaite formula ν_eff = u_c⁴ / Σ (uᵢ⁴/νᵢ), Type B degrees of freedom νᵢ ≈ ½ (Δu/u)⁻²) and F.2.4.5 were not reached
  in the text read; the formulas are standard but were not read from the source this pass.

---

## 2. Root-sum-square or linear sum? How do biased versus random rounding errors accumulate?

### Takeaway
RSS (variances add) is right only for independent (or at least uncorrelated / mean-independent) zero-mean contributions; any common sign
(bias) or positive correlation pushes towards the linear sum. In numerical terms, zero-mean independent errors grow like √n·u, biased ones
like n·u (or n·|μ|), and round-to-nearest in long low-precision sums is not mean-independent (stagnation makes a negative bias). A budget
must therefore carry, for each kernel, both a variance term (RSS-combinable) and a mean/bias term (linearly combinable).

### Cited Findings
- GUM: r = +1 for all pairs turns RSS into a linear sum (5.2.2 NOTE 1), and using the uncorrelated formula there gives a wrong result. —
  [GUM](https://users.physics.ox.ac.uk/~palmerc/Datafiles/BIPM.pdf)
- **Deterministic RN bound:** γ_n = nu/(1 − nu), worst case of order nu. Higham-Mary (2019) √n bound requires errors "independent with mean
  zero"; for RN "the rounding errors are clearly not mean independent" (Connolly-Higham-Mary §7). — [Connolly, Higham & Mary, "Stochastic Rounding and its Probabilistic Backward Error Analysis" (SISC 2021; preprint)](https://www-pequan.lip6.fr/~tmary/doc/StochRound.pdf); [Manchester eprint](https://eprints.maths.manchester.ac.uk/2763)
- **Stochastic rounding makes the √n rule hold unconditionally:** mode-1 SR errors are mean-independent (E(δ_{k+1}|δ_1..δ_k) = 0), a martingale;
  Azuma-Hoeffding gives inner-product backward error ≤ γ̃_n(λ) = exp(2λ√(nu) + 4nu²/(1−2u)) − 1 ≈ 2λ√(nu) with probability ≥ 1 − 2n·exp(−λ²/2)
  (Theorem 4.8; u replaced by 2u for SR). E(ŷ) = y for inner products whatever the summation order (Theorem 6.2). — [Connolly-Higham-Mary](https://www-pequan.lip6.fr/~tmary/doc/StochRound.pdf)
- **Stagnation numbers:** inner products of U[0,1] vectors: RN stagnates for n ≳ 10⁶ in fp32 and n ≳ 10⁴ in fp16; SR keeps growth at √(nu)
  (Fig. 7.2). Mechanism: addends below half the spacing near the partial sum are absorbed → negative errors growing like nu. — [Connolly-Higham-Mary](https://www-pequan.lip6.fr/~tmary/doc/StochRound.pdf)
- **Caveats of SR:** mode 2 (p = ½) is not zero-mean; SR is not monotone; expectation results do not extend to factorizations/solves
  (E(1/X) ≠ 1/E(X)); the probability statement is vacuous for λ = 1. — [Connolly-Higham-Mary](https://www-pequan.lip6.fr/~tmary/doc/StochRound.pdf)
- SR worst-case bounds are "a factor 2 larger than those for RN"; in the ε/4-increment example RN returns 1 while SR's expected result is
  1 + 10·(¼)·ε_M; SR with k random bits: choosing k "one of the main open questions" and k = 1 is mode 2 (biased); "before replacing RN with
  SR it is vital to consider whether a certain computation relies on properties of RN." — [Croci et al., "Stochastic rounding: implementation, error analysis and applications", R. Soc. Open Sci. 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC8905452/)
- Bias-and-variance-aware analysis: the bias term grows as n|μ| (linear), the random term as √n σ; small-into-large accumulation gives a
  negative bias, worse in low precision (first pass). — [arXiv 2404.12556](https://arxiv.org/pdf/2404.12556)
- KBBQ (FP4/FP8 GEMMs): the noise law E[δS²] = (σ_w² + σ_x²)·Σ_k E[(w_k x_k)²] assumes unbiased rounding (A1); the paper states A1 "can fail"
  under deterministic RN on structured operands, and the cross term then becomes "the coherent-bias channel" (not measured). Prediction of
  per-GEMM SNR: E4M3 median measured 28.42 dB (SD 0.10) vs parameter-free 28.51 dB; per-cell scatter 0.97 dB median, up to 1.29-1.67 dB;
  E4M3-vs-E2M1 spacing predicted 12.04 dB, measured 13.24 dB (excess attributed to scaling granularity). Slopes ~9.2-10.6 dB per decade of
  participation factor κ, i.e. close to the predicted unit slope (10 dB/decade). — [KBBQ, arXiv 2609.08135](https://arxiv.org/pdf/2609.08135)
- Coherent error inside one tensor (last-layer down_proj) broke the block-diagonal approximation by 32× in 2611.12634 (first pass); cross-tensor
  terms otherwise negligible (block/diagonal 1.00-1.05). — [arXiv 2611.12634](https://arxiv.org/abs/2611.12634)

### Inferences
- **Two-number record per kernel:** for each kernel k, measure on the model's own activations (shadow fp64): the mean error vector mₖ
  (or its projection on downstream directions) and covariance Σₖ. RSS the Σₖ across independent kernels; add the mₖ linearly before
  squaring. Over n similar launches (e.g. 48 layers of the same kernel), random part grows √n, bias part grows n: a bias that is 5 % of the
  per-launch spread overtakes the random part at n ≈ 400 launches (when n·0.05σ = √n·σ → n = 400). For a 48-layer model with ~10 kernel
  calls per layer per token that is reached within a single token.
- **Kernel features that create bias** (so RSS will understate): long fp16/bf16 accumulators (stagnation), truncation instead of RN in
  conversions, one-sided scale rounding in int8 activation quantisation, flush-to-zero, approximate exp/rsqrt with one-sided error, and
  fused-scale reuse across a block. Features that keep it near zero-mean: fp32 accumulation with RN, pairwise/tree reduction, per-row scales.
- **Same kernel, many layers, same rounding pattern** = positive correlation across layers only if the *inputs* are correlated in the
  directions that matter; for different weights per layer the errors are near-independent (2611.12634's diagonal finding), except where one
  tensor's error is coherent.

### Gaps
- No source found that measures the mean (bias) of real GPU GEMV/GEMM rounding error in LLM inference kernels per kernel; KBBQ assumes it.
- Higham's book chapters (Accuracy and Stability, 2nd ed.) not read this pass; cited via the papers above.

---

## 3. KL is locally quadratic in the logit error: what does that imply for combining kernel contributions, and how to attribute (Sobol, Morris, Shapley)?

### Takeaway
With δ the total logit perturbation, KL ≈ ½ δᵀFδ (F = diag(p) − ppᵀ, the softmax Fisher). Hence expected KL = ½[tr(FΣ) + mᵀFm]: the
variance parts of independent kernels add (a clean additive budget in KL units), the bias parts add as vectors before the quadratic, and
correlated kernels add cross terms 2 tr(F Σ_jk). Variance-based attribution (Shapley effects on the KL, or on the quadratic form) is the
principled split when interactions or correlations exist; Morris screening is the cheap first pass. But measured MoE and whole-model
data show departures: sub-quadratic dose response in MoE (routing), and sub-additive combination in loss terms.

### Cited Findings
- On dense models the second-order Fisher expansion KL ≈ ½ dᵀFd predicts relative KL well; on Qwen3-30B-A3B int8 KL scales as α^0.63 (not α²);
  routing flips on (layer, token) pairs grow as α^0.41 (6.6 % at α = ¼, 11.7 % at α = 1); reduction-order floor 0.17-0.22 nats per
  sequence (first pass). — [arXiv 2611.12634](https://arxiv.org/abs/2611.12634)
- Whole-model combination is **sub-additive**: isolate-and-sum overstates combined loss by 71-376 %; marginal damage per extra quantized
  block falls as more are quantized (Qwen3-30B-A3B 0.060 → ~0.022); order-1 share 85-99 % (gpt-oss-120B 90.7 %); a cliff above ~0.45 nats
  calibration KL (first pass). — [Saturation Makes Quantization Error Additive, arXiv 2607.12266](https://huggingface.co/papers/2607.12266.md)
- Exact error recurrence across blocks: NSR R_{l+1} = G_l·R_l + Q_l + D_l, with G_l the propagation gain, Q_l the new (source) NSR and D_l
  the signed cross terms (which "can be negative"). Dropping D_l and unrolling: R̂_L = Σ_l (Π_{j>l} G_j)·Q_l — source errors add, each scaled
  by later gains. Reconstruction on Qwen3 GPTQ-W3: log-scale R² = 0.98, Spearman 0.99 (HellaSwag); R² = 0.92, Spearman 0.98 (GSM8K); D_l "can
  remain relevant locally" (Qwen3-8B GSM8K). Weight-only PTQ; no injection test; activations taken clean. — [Quantization Degradation in LLMs: A Signal-Noise Perspective, arXiv 2608.08188](https://arxiv.org/pdf/2608.08188)
- Same source: source SNR decomposes exactly as SNR = M + S − N dB, with M = 10log₁₀(‖w‖²/‖δw‖²), S = 10log₁₀(wᵀΣ̄w/‖w‖²),
  N = 10log₁₀(δwᵀΣ̄δw/‖δw‖²) (Σ̄ the trace-normalised activation second moment); ordinal agreement with real retention 98.3 % across bit
  widths (n = 177), 86.8-89.4 % across methods. — [arXiv 2608.08188](https://arxiv.org/pdf/2608.08188)
- Older CNN precedent: quantization as additive weight noise w_q = w + r_w, E‖r_w‖² = p′_w e^{−αb} with α = ln 4 (×4 per bit, 6 dB/bit),
  propagated output noise E‖r_Zi‖² = p_i e^{−α b_i}, per-layer robustness t_i fitted by injection at a fixed accuracy drop, equal-effect
  condition ‖r_Zi‖²/t_i = ‖r_Zj‖²/t_j; claimed 20-40 % better compression than equal bit width. (Experimental section not read.) — [Zhou et al., Adaptive Quantization for Deep Neural Network (AAAI 2018)](https://ar5iv.arxiv.org/html/1712.01048)
- **Sobol indices:** closed index S_u = Var(E[Y|X_u])/Var(Y); total index S_Ti = E[Var(Y|X_−i)]/Var(Y). With dependent inputs they "present a
  difficult interpretation." **Shapley effects** (Owen 2014): Sh_i = Σ_{u ⊆ −{i}} [(d−|u|−1)!|u|!/d!]·[c(u∪{i}) − c(u)], c(u) = Var(E[Y|X_u])/Var(Y);
  non-negative, sum to one (unnormalised: sum to Var(Y)); interaction effects are split equally among the inputs involved and dependence is
  allocated too. Estimation by exact or random permutations with inner (N_i) and outer (N_o) loops; kriging metamodels to cut cost. —
  [Iooss & Prieur, Shapley effects for sensitivity analysis with correlated inputs (arXiv 1707.01334)](https://ar5iv.labs.arxiv.org/html/1707.01334)
- **Morris elementary effects:** d_i(X) = [y(X + Δeᵢ) − y(X)]/Δ; μ (mean, can cancel), μ* (mean of |d_i|), σ (spread = nonlinearity and/or
  interactions); cost r(k+1) runs (e.g. k = 56, r = 10 → 570 runs); r = 10-20 usual; p = 4 levels, Δ = p/[2(p−1)] = 2/3; μ* is an
  "acceptable and convenient" proxy for the total index S_T (on test functions, e.g. μ* at N = 130 vs S_T at N = 6,656). —
  [Campolongo, Cariboni & Saltelli 2007](https://www.asc.ohio-state.edu/statistics/comp_exp/jour.club/CamCarSal_EngModellingSoftware-2007.pdf)
- RouteLens: in bf16 the downstream compute creates a ~1e-4 nat KL floor that hides pairwise interactions; in fp32, 14 of 28 expert pairs
  super-additive, measured/predicted 0.80-1.52× (first pass). — first-pass notes (alphaxiv 2612.routelens)

### Inferences
- **Derivation (own algebra, standard):** for logits z, p = softmax(z), KL(p ‖ softmax(z+δ)) = ½ δᵀ(diag p − ppᵀ)δ + O(‖δ‖³). With
  δ = Σₖ Jₖ eₖ (Jₖ the Jacobian from kernel k's output to the logits, eₖ its rounding error with mean mₖ and covariance Σₖ):
  E[KL] ≈ ½ Σₖ tr(Jₖᵀ F Jₖ Σₖ) + ½ (Σₖ Jₖmₖ)ᵀ F (Σₖ Jₖmₖ) + Σ_{j<k} tr(Jⱼᵀ F Jₖ Σ_{jk}).
  Term 1 is an additive per-kernel budget ("variance in Fisher units"); term 2 is the bias, combined linearly then squared (n coherent equal
  biases → n²); term 3 vanishes for independent kernels. This is GUM eq. (13) applied to δ, then a quadratic map.
- **Per-kernel contribution in KL units** = ½ tr(JₖᵀFJₖΣₖ) averaged over tokens; can be estimated without Jacobians by injection: inject
  noise with covariance Σₖ at kernel k only and measure KL (the injection *is* the sensitivity measurement). Then additivity is a testable
  prediction: KL(all kernels injected together) ≈ Σₖ KL(k alone) if term 2 and 3 are small; a ratio below 1 means saturation/sub-additivity
  (2607.12266 pattern), above 1 means bias or correlation.
- **Attribution choice:** if the sum of single-kernel KLs matches the joint KL within its uncertainty, a plain share KLₖ/ΣKL is fine (Sobol
  first-order = total). If not, use Shapley on the d kernel classes (d small, e.g. 6-10 classes: dense GEMV, expert GEMV, attention/linear
  attention, norms, KV cache, routing/gating, output layer): 2^d on/off configurations (64-1024 served KL runs) give exact Shapley values;
  otherwise random permutations. Morris (r(k+1) runs, k kernels, levels = injection doses) is the cheap screen to drop kernels with
  μ* ≈ 0 before the Shapley run.
- **MoE caveat:** routing makes the map from δ to KL non-smooth (top-k switches), so the quadratic budget will over-predict KL at small doses
  relative to α² scaling, and per-kernel contributions upstream of a router carry a discrete-flip component. Budget router-feeding kernels
  separately and check their dose exponent.

### Gaps
- No ML paper found that computes Shapley effects over kernel/precision classes for an LLM's KL; this would be new.
- JCGM 102's multivariate propagation (for δ as a vector output) not read.

---

## 4. How should error-injection experiments be designed so they actually test the theoretical model?

### Takeaway
An injection run is a Monte Carlo draw in the JCGM 101 sense: it tests the theory only if the injected error matches the real error's
distribution, its scale *and* its bias, at the place it really enters, and if several doses (not one) are run so the scaling exponent is
measured. Stochastic rounding / Monte Carlo arithmetic is a good stand-in for the *variance* of round-to-nearest but by construction removes
its bias, so a sham-matched bias arm is needed. Agreement should be judged as a ratio band with its own uncertainty, plus coverage.

### Cited Findings
- **One random probe (summary only):** "A single random Gaussian probe gives an unbiased estimate of the squared Frobenius norm of a layer's
  quantization error"; effective dimensionality of RTN error is 0.93-0.96× that of i.i.d. noise of the same shape across 1,683 tensors
  (Qwen3.5-35B-A3B MoE, Qwen3.5-9B dense), the MoE median unchanged from 2 to 8 bits ("spectrally flat"). Against exact closed-form values
  at 4 bits: 1 probe relative MAE 6.2 % / 5.5 %; 20 probes 1.4 % / 1.3 %; rank correlation at 20 probes 0.938 / 0.957; probe CV "predictable
  from tensor shape". Isolated (weight-only) and propagated (through the network, cosine of layer output, 50 Gaussian sequences) scores rank
  tensors nearly independently (Spearman −0.01); propagated probe correlates 0.81-0.83 with GPTQ's real-activation objective, the isolated
  one does not. 50-sequence propagated estimate median 19 % error vs a 200-sequence reference but rank correlation 0.967 (Qwen3-8B).
  Matched-bytes Qwen3.8-27B PPL: vendor IQ3_M 12.58 GB 6.336 ± 0.073; block cosine 12.72 GB 6.041 ± 0.071; + CKA 12.79 GB 5.991 ± 0.071;
  real-objective oracle 6.087 ± 0.073. Flatness is claimed for isolated RTN error; propagated scores are noisier. — [Kennedy & Kennedy, arXiv 2609.33923 (alphaXiv abstract page; full text not read)](https://alphaxiv.org/abs/2609.33923v2)
- **MCA / CESTAC significance estimates:** CESTAC: ŝ = −log₂(τₙ σ̂ /(√n |μ̂|)) with τₙ the Student quantile (n−1 dof); CADNA uses n = 3;
  assumes the samples are normal and centred on the exact value, hypotheses that "do not always hold" (n = 10,000 example: estimate 34.2
  bits vs true 31.0 — an overestimate). MCA (Verificarlo): ŝ = −log₂|σ̂/μ̂|, distribution-free but with no confidence interval. —
  [Sohier, Castro, Févotte et al., Confidence Intervals for Stochastic Arithmetic (arXiv 1807.09655)](https://ar5iv.labs.arxiv.org/html/1807.09655)
- Verificarlo implements Monte Carlo arithmetic (random perturbation of each operation at virtual precision t), ~100-1000 runs; MCA models
  rounding, it is not the real rounding (first pass). — [Verificarlo, arXiv 1509.01347](https://arxiv.org/pdf/1509.01347)
- **Emulation tools:** chop and FLOATP_Toolbox implement SR via random comparisons; QPyTorch adds random integer bits to the truncated
  significand then masks; CPFloat analogous for binary32/64; Verificarlo uses extended precision; Verrou (mcaquad, double-double);
  StochasticRounding.jl. — [Croci et al. 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC8905452/)
- SR is unbiased: E[ŷ] = y for any summation order — so SR injection reproduces RN's variance scale but *not* RN's stagnation bias. —
  [Connolly-Higham-Mary](https://www-pequan.lip6.fr/~tmary/doc/StochRound.pdf)
- Widrow additive-uniform model (variance q²/12) holds when the step is fine relative to the signal spread (σ > q) and fails for coarse
  quantisation; float relative noise variance ~0.180·2^(−2p)·E[x²] (first pass). — first-pass notes
- Expected dose scaling: KL ∝ α² in the smooth (dense) regime per the Fisher expansion; measured α^0.63 for KL and α^0.41 for routing flips
  on an MoE (first pass). — [arXiv 2611.12634](https://arxiv.org/abs/2611.12634)
- Gaussian noise can keep perplexity unchanged (5.70) while KL rises 0.00 → 5.67 and correct tokens fall 61 → 21 %: score injection with KL
  and flips, never perplexity alone (first pass). — [Accuracy is Not All You Need, arXiv 2407.09141](https://arxiv.org/abs/2407.09141)
- Jacobian-guided noise injection (2608.20988) runs no test that Gaussian noise predicts real rounding damage; KBBQ and 2608.08188 also
  validate against real rounding only, without an injection arm (above). — [arXiv 2608.20988](https://arxiv.org/html/2608.20988v1); [arXiv 2609.08135](https://arxiv.org/pdf/2609.08135); [arXiv 2608.08188](https://arxiv.org/pdf/2608.08188)

### Inferences
Design that tests (rather than merely illustrates) a per-kernel error model:
1. **State the prediction before running.** For kernel k: predicted logit-error covariance (or Fisher-weighted variance) and predicted
   KLₖ at dose 1, and the predicted exponent (2 for smooth parts).
2. **Match the injected error to the real one, at its real site.** Measure the real kernel's error on the model's own activations against a
   shadow fp64 (or fp32 with exact accumulation) kernel: per-element relative error distribution, mean (bias, signed and per output
   channel), correlation across outputs of one call, correlation across calls. Inject at the kernel's output with the same per-element
   relative std and the same mean; two arms: (a) zero-mean noise with matched variance (tests the variance/RSS part); (b) matched variance
   plus the measured bias (tests the bias part). If (b) ≫ (a), the kernel's contribution is bias-dominated and RSS combination will fail.
   Check flatness of the measured error (2609.33923 says RTN weight error is near i.i.d.-flat; arithmetic error with shared scales may
   not be): if its effective dimension is well below i.i.d., inject structured (low-rank) noise instead of white.
3. **Positive control: the real thing.** Swap the real kernel (or the real lower-precision path) in as the "dose 1, real" arm. The model is
   validated when injected-dose-1 KL ≈ real-kernel KL within the combined uncertainty.
4. **Dose-response.** Run doses 0, ¼, ½, 1, 2, 4 (×error std). Fit log KL_excess vs log dose. Dense/smooth: slope ≈ 2; MoE around routers:
   expect lower (0.6-ish per 2611.12634). A slope near 0 at small doses means the injection is below the floor (reduction-order/bf16
   floor ~1e-4 nats per RouteLens; 0.001-0.002 for batch-1-vs-N on dense, 0.006-0.023 on recurrent/hyper-connection models per fitq). Use
   the high doses to measure the slope and extrapolate down, rather than trying to resolve dose 1 when it sits in the floor.
5. **Negative controls.** Sham injection (the same code path with zero noise, so overheads/fusion changes are caught); seed repeats of the
   same dose (spread = Type A input); harmless-change control (the repo's ledger unit, "movement vs a harmless change = 1.0"); batch-1-vs-N
   floor. Every result is "excess over the sham", with the sham's spread.
6. **Additivity test.** Inject all kernels together at dose 1 and compare with Σ single-kernel KLs: ratio < 1 → saturation (expected at
   large doses per 2607.12266), ratio > 1 → bias/correlation. Repeat at dose ¼ where the quadratic regime should hold best (for dense).
7. **Agreement criterion.** Predicted/measured ratio with an interval from paired bootstrap over prompts (§5). A pragmatic band: within
   0.8-1.25× for a per-kernel variance model is "agrees" (comparable bands: RouteLens 0.80-1.52× for pairwise; 2609.33923 single-probe
   5.5-6.2 % error); coverage check: across kernels/doses, ~95 % of measured values should fall inside predicted ± 2u (GUM k = 2). This band
   is my proposal, not a published standard.
8. **Use SR/MCA tools with care.** They estimate variance-driven loss of digits well and are bias-free by design; RN in low-precision
   accumulators can stagnate (negative bias), so an SR-based injection will under-predict a stagnating kernel. Mode-2 SR or few random
   bits re-introduce bias of the wrong kind.

### Gaps
- Full text of 2609.33923 (variance formula of the probe vs shape, its own injection checks if any) not read; summary only.
- No ML paper found that validates a per-kernel *arithmetic* (not weight) error model by injection against the real kernel; papers found
  validate either weight-quantization sensitivity against real quantization (2609.33923, 2608.08188, KBBQ), or inject noise without a
  real-kernel comparison (2608.20988). qtorch/mptorch/chop are emulation tools, not validation studies.
- mptorch docs not read.

---

## 5. How uncertain is the measurement itself (sample counts, pairing, bootstrap, heavy tails)?

### Takeaway
Per-token KL is heavy-tailed (tail index ~1.7-2.4 on MoE per the first pass), so a plain mean has huge variance and the ordinary bootstrap
can fail when the tail index is below 2. Measure paired (same text, same positions, reference vs arm), resample over prompts/sequences not
tokens, report a trimmed mean and quantiles beside the mean, and size the run by the GUM rule on the uncertainty of a spread estimate.

### Cited Findings
- Heavy tails: top 5 % of sequences carry up to 24 % of KL; tail index 1.7-2.4; trimmed means recommended (first pass). — [arXiv 2611.12634](https://arxiv.org/abs/2611.12634)
- **Ordinary bootstrap of a mean is invalid for tail index α < 2** (Athreya 1987): "the bootstrap distribution of the sample mean does not
  converge to a deterministic distribution." m-out-of-n bootstrap is consistent if m/n → 0 but can be poor; subsampling "does not always
  provide reliable inference if the sample size is not very large"; ERP up to 0.7 for m-out-of-n at α = 1.1, n = 1000; parametric (stable-law)
  bootstrap "performs very well for samples as small as 100" at α = 1.5; reliable inference may be impossible for α near 1. Estimate α with
  Hill's estimator. — [Cornea-Madeira & Davidson, A Parametric Bootstrap for Heavy-Tailed Distributions](https://russell-davidson.research.mcgill.ca/articles/stable.pdf)
- GUM: uncertainty of a standard deviation estimate ≈ [2(n−1)]^(−1/2) relative; degrees of freedom must be reported. — [GUM](https://users.physics.ox.ac.uk/~palmerc/Datafiles/BIPM.pdf)
- MCM: precision of results ∝ M^(−1/2); adaptive stopping when 2s < δ. — [JCGM 101](https://www.oiml.org/en/files/pdf_g/g001-101-e08.pdf)
- CADNA's n = 3 relies on normality and centring; with large n it can overestimate digits; MCA's σ/μ has no confidence interval. — [arXiv 1807.09655](https://ar5iv.labs.arxiv.org/html/1807.09655)
- Score depends on mask and text: the same Flash-Next pack scored 0.0224 on model-written tokens vs 0.0680 on all positions (first pass);
  the repo's own figure 0.0110 ± 0.0019 KL vs llama.cpp with median 0.0003 shows a mean ≈ 37× the median (repo context in the brief). — first-pass notes
- Sampling seeds at T = 0.7 vary hugely in agentic pass counts (8, 49, 48 of 67) (first pass). — [arXiv 2609.32042](https://arxiv.org/abs/2609.32042)

### Inferences
- **Paired design:** for each prompt, KL is already a paired quantity (same position, reference vs arm). For A/B between two kernel arms,
  take per-sequence differences ΔKL_s = KL_s(A) − KL_s(B) and resample sequences (block bootstrap); this cancels the large between-prompt
  spread. Seeds/batch composition enter as a separate Type A input (repeat runs).
- **Unit of resampling:** sequences (or chunks of e.g. 512-2048 tokens), not tokens: tokens within a sequence are correlated (state carried
  in KV/linear-attention recurrence), so token-level bootstrap understates the interval.
- **Report:** mean KL with a sequence-bootstrap 95 % interval; 10 %-trimmed mean with its interval; median; 99th/99.9th percentile; top-1
  agreement / flip rate; Hill tail index. If α̂ < 2, do not trust the mean's bootstrap interval: use the trimmed mean (bootstrap valid) or a
  parametric/m-out-of-n interval.
- **Sizing:** to resolve a kernel contribution of size c against an arm-to-arm spread s per sequence, need n ≳ (2·2s/c)² sequences for a 2σ
  distinction (paired); e.g. if per-sequence ΔKL spread equals the effect, ~16 sequences; if 3× the effect, ~144. For spread estimates good to
  ±10 % (GUM rule) need ~50 independent repeats.
- **Floor first:** measure the reference-vs-itself floor (fp32 reference vs fp32 at another batch/order) with the same protocol; every kernel
  contribution is reported as excess over that floor, with the floor's own interval.

### Gaps
- No source found on the tail index of per-token KL for low-bit GGUF MoE packs specifically; 1.7-2.4 is from one MoE study.
- llama.cpp's own KLD uncertainty formula (how its "±" is computed) was not checked this pass.

---

## 6. Putting it together: a model-agnostic per-kernel error budget and validation protocol

### Takeaway
Build the budget in the GUM shape but on the logit (or final-hidden-state) error, with a separate bias column; map to KL with the Fisher
quadratic; validate with a Supplement-1-style Monte Carlo (injection at several doses plus the real kernel as positive control); attribute
with plain shares if additivity holds and Shapley values over kernel classes if it does not; report everything as excess over a measured
floor with paired, sequence-level intervals.

### Cited Findings
- GUM structure (sensitivity coefficients, correlation, systematic effects corrected), MCM validation, adaptive M: — [GUM](https://users.physics.ox.ac.uk/~palmerc/Datafiles/BIPM.pdf); [JCGM 101](https://www.oiml.org/en/files/pdf_g/g001-101-e08.pdf)
- Additivity with saturation and a cliff (~0.45 nats): — [arXiv 2607.12266](https://huggingface.co/papers/2607.12266.md)
- Error recurrence with propagation gains R̂_L = Σ_l (Π_{j>l} G_j) Q_l: — [arXiv 2608.08188](https://arxiv.org/pdf/2608.08188)
- Shapley effects sum to the total variance and handle interactions/dependence: — [arXiv 1707.01334](https://ar5iv.labs.arxiv.org/html/1707.01334)
- Probe-based sensitivity is cheap (one or twenty Gaussian probes per tensor), but isolated and propagated scores disagree (Spearman −0.01), so
  sensitivity must be propagated through the network: — [arXiv 2609.33923 (summary only)](https://alphaxiv.org/abs/2609.33923v2)

### Inferences
Budget table, one row per kernel class (columns are the record to keep; applies to any model, dense or MoE):

| Column | How measured | Combines as |
|---|---|---|
| per-call error std σₖ (relative) | shadow-fp64 on model's own activations, Type A | — |
| per-call mean mₖ (signed, per channel) | same | — |
| calls per token nₖ, layers | from the graph | random √nₖ, bias nₖ |
| KL at dose 1, zero-mean injection | injection, paired, sham-subtracted | additive (variance) |
| KL at dose 1, matched bias | injection | linear in bias, then squared |
| dose exponent (¼ to 4) | log-log fit | 2 expected if smooth; < 2 near routers |
| KL of real kernel swap | positive control | must match row above within ±2u |
| Shapley share | 2^d on/off runs over classes | sums to joint KL |

Rules the skill can carry (each names what it depends on):
- **Weight error is fixed per pack** (a systematic input); arithmetic error is the only part a speed change can move. Express a calculation
  budget as a fraction of the pack's own KL vs BF16 (e.g. Flash-Next IQ1_M ~0.3 KL vs Unsloth's BF16 reference, from the first pass), with
  the reference's own floor (Q8_0 ~0.027 there) subtracted from both, and check total stays far from the ~0.45 nats cliff. Depends on pack bit
  width; re-measure per pack.
- **RSS only for zero-mean independent kernels.** Any kernel with measurable bias, long low-precision accumulations, or shared scales goes in
  the linear column. Depends on accumulator precision and reduction length (n = hidden size, expert width).
- **Expect sub-additivity in MoE and at large total error,** super-additivity when biases align. Test with the joint-vs-sum ratio at two doses.
- **Validate the model of error, not just the number:** dose-response slope plus real-kernel positive control; a single-dose agreement can
  be a coincidence.
- **Measure in KL and flips on the model's own generated text and on full context,** never perplexity alone. Report mean, trimmed mean,
  median, high quantiles, sequence-bootstrap interval, floor.

### Gaps
- No published end-to-end example of a GUM-style per-kernel budget for LLM inference was found; this method is assembled from metrology,
  numerical analysis and quantization papers, and its acceptance band (0.8-1.25×) is a proposal.
- How KV-cache int8 error (a per-token, persistent input reused by every later step) should be modelled: it is correlated across later
  positions by construction (the same stored error read many times), so it belongs in the correlated column; no source measured this.
