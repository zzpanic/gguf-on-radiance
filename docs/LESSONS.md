# Lessons

What the work has taught, a line each: read at the start of every session. A new one goes in with the round that taught it, and gets a check
that stops the mistake where one is possible. How each was learned: `tools/attempts.py find WORDS`.

## Measuring

- **Check the card's memory speed first** (`tests/vram_bw.sh`). Writing `manual` back after `profile_standard` leaves it at a quarter, for days.
- **A difference counts only beyond its own spread,** with the text the same or the change explained. Measure the spread each time.
- **A kernel bench needs every served switch** (`serve/coder-default.env`): without `G4R_I8=1` it times the plain expert kernels, and without `G4R_I8_LEAN=1` a slower int8 one.
- **An "exact" arm is a list of switches turned off,** so a new served switch stays on in it unless a check classes every one (`accuracy.sh` now does).
- **Read the log for the switch** before believing an arm: a switch that didn't reach the server looks like "no gain".
- Compare times only within one build and one power level, with nothing else compiling, copying or downloading.
- **A bench on random data can't clear a kernel that rounds.** Score the served model's own text (KL) before accepting one; scoring each
  switch alone against the build before takes minutes.
- Two requests at once share different steps each boot, so only a single request's text is a gate.
- GPU counters read 0 at the `manual` level and work at `profile_*`. Use them on a bench: a served model hangs under them.
- **Read the instructions before the card:** `tools/devcc.sh` compiles the plugin for gfx1201 with no SDK, and `isa_rules.py` counts multiplies, waits and exec regions.
  Half the cheap ideas from others' pull requests were answered by one listing.
- **Try an idea in one weight type first:** `tests/quick.sh` and `tests/form_bench.sh` answer in minutes what a full build answers in 40.
- **Bracket a pack before its kernels:** a pack larger than the card is slow for its copies, not its kernels (IQ3_S: 8.5 ms of copies a step against 5.8 ms of every kernel gap).
- **A figure above the possible maximum means the maximum is wrong,** and so are its neighbours: repeated or cached reads make a bench look better than the card.
- **A bench gain of 1-4 % on some launches is 0-2 % served,** and the first arm of a cycle pays the drive: clear the page cache for each boot (`FRESH=1`).
- **The first boot of a round is 2-6 % slow** (n-gram rows from the drive): `ORDER=rotate` gives each arm that place once.
- **The machine's notes are typed, so an old checkout describes the old machine:** v0.1.5's rerun said "no resizable BAR" with it on. Pass the newest file (`HOST_NOTES=`), and believe the server log.
- **Compare versions within one day.** v0.1.5 scored 5 % above its own published figure after a firmware setting changed.
- **Watch what a long job has produced, not what it has consumed:** a streamed build was called on time for two hours from its download count, with 4 of 42 layers written.
- **An empty search proves nothing until it finds a case you know:** a scan of the logs for crashes missed the crash just read.
- **Time a new prompt, not a repeated one,** even with `prefix-cache-mib: 0`: 4,096 of 4,224 tokens came from the cache and turned a 2 s gain into a 1.5 s loss. Read `prefill_tokens_total` beside the time.
- A median hides rare waits. Look at how the steps differ, too.
- **Lock the memory of a pack larger than the card.** An ordinary shell can't (`ulimit -Hl`), podman says nothing, and at each swap the driver stops the card: 134 s in four minutes on IQ3_S, 2 s with the limit lifted.
  `evicted_ms` under `/sys/class/kfd/kfd/proc/` counts it. `ab.sh` now says UNLOCKED MEMORY and FROZE.
- **Read 20 bytes when you need 20.** A script that copied whole tensors to look at their first row pushed gigabytes through memory beside a running test, and stopped it.
- **Compare kernel time, not the whole step,** in a trace: the time with nothing running moved 0.7 ms between traces that differed in no kernel that waits. Two traces of one set agree to 0.1 ms a step.
- **Time a rounding form over the best no-cost form,** not over the exact kernels: pair sums gave 1.6 of the 2.4 ms that 8-bit dense rows seemed to save.
- **A stand-in for the engine must copy the engine's habits,** not what the tool expects. The recorder passed its CPU test and failed three times on the card: servers never close their plugins, a weight's last size is values and not bytes, and the down step has ten input rows a token.
- **A benchmark can finish in 44 seconds with every request refused.** Hy4.1-flash's template has no `low` effort: count the answers before reading a speed (`tools/measure.sh` now stops after a failed warm-up).
- **Random test blocks need their scales set where that type keeps them** (`tests/block_scales.h`): left random, they are "not a number" and a right kernel fails. `q2_K` keeps them last.
- **A test that no release check runs stops working unnoticed:** the CPU emulator of whole kernels hadn't compiled since three helpers moved (found 28 Dec). A test worth keeping is in `checks.toml`.
- **Read registers with clang 20** (`tools/devcc.sh`): clang 18 spills 576-608 bytes on prompt kernels that ship without spills (Q3_K, IQ4_XS).
- **Hold another project's figure against its own floor before taking it as a target:** RadianceDARTree's 1.16 ms an extra row is two cards each reading half the experts, its floor plus 0.2; ours on one card has a floor near 2.
- **Work out the rough answer by hand first** (`tools/inject/budget.py brackets`). A model's figure or a measurement outside it is a warning to look into, not a result.

## Accuracy

- **In the speed track, time before score** (where error may go at all is settled first: [two tracks](OPTIMISING.md#two-tracks-accuracy-first-then-speed)): a shortcut that can't save time when served needs no accuracy test. `G4R_I8_BITS` promised 0.16 ms on the bench and gave 0.01.
- **Weights and KV are data, kernels are calculation.** Never add the two, or read one as room for the other.
- **A harmless change moves the text too:** KL about 0.003, and other words in 4 texts of 10. Use several as the yardstick, not one, **of different kinds, and count their own spread in every error:**
  left out, one int8 kernel read 0.0001 and 0.0008 to 0.0010 on the same text, each with an error of 0.0002 to 0.0003.
- **An explanation found in the data is a guess until it predicts a run it wasn't built from.** "Prompt or decode" split seven harmless runs neatly; a stored run disproved it.
- **A tolerance belongs to a place in the calculation, not to a kernel.** One dense kernel runs at nine places and an error costs up to four times as much at one as at another. Write the most exact form first; faster ones go where they fit.
- **Price real options, not steps.** A step under its time floor can still pay (fewer bytes lower the floor), and one yardstick rejects a step whose option rounds 30 times less.
- **One form can pay at three steps and be pointless at five:** 8-bit inputs to the dense rows save time at qkv, gate and q, nothing seen elsewhere, and err most (0.9 and 1.9 %) at the two outputs. Exact where the fast form saves nothing is free accuracy.
- **Theory gives the shape, experiment the size.** Measured over predicted ran from 0.03 (output layer) to 2 (router): correct each group before ranking places across groups.
- **A place that chooses has no size of error:** count how often the choice changes.
- **Follow the order of the calculation:** experts of a layer are blended and forgive most, the output layer forgives nothing.
- **Parts add up well above the noise floor, not near it:** 5 % errors in two parts came to 0.0117 for 0.0122 expected, but five tiny ones to half their sum. The run with everything on decides.
- **Score a model with its own chat template too.** On raw text Hy4.1-flash jumps at a few steps in every engine: KL 0.0125 there, 0.0023 on chat.
- **A switch that did nothing looks perfectly safe,** and so does a control that did nothing. Check that an arm's scores differ from the exact one's.
- **Work out how many samples a question needs before the run,** and count texts, not steps: 132 show 0.002 in the mean KL, 0.001 takes 500 or more. "No difference seen" is worth only the
  smallest difference the run could have shown.
- **A harmless control must touch what the change touches.** One that left the prompt's bits alone made settings that change them look dearer than they may be.
- **Give a test something it must catch.** A version with a 5 % error passed our long-reply test, so its passes meant little. A limit holds only for the kind of text it was set on.
- **Short replies can't show an error that builds up,** and texts drop out as they part. Test at the length in use.
- **Ask which part of the step an error is in** before chasing it: the largest one found, 9 %, was in the drafter, where it can't reach the text.
- **Measure before charging an error extra for leaning one way or for being kept:** both did less than random ones of their size on WikiText-2, and the model had them 20 times too dear.
- **Zero added error means each output rounded once from the true sum** (`G4R_CR`): then the order of the sum stops mattering, and no form of a kernel can move the text.
  The plain f32 kernel already gets 99.98 % of outputs right on random rows; the rest is what "harmless" changes shuffle.
- **Add excesses, never ratios:** a typical step "times the harmless change" carries the floor's 1. Five int8 types at 0.7-1.1 times seemed not to add up to 1.2; their excesses add to 0.04 +- 0.18.
- **Only the same bits cost nothing.** Any other change pays the floor; at a budget of 0, say how small a cost the run could have seen, not that there was none.

## Kernels

- **An idea is probably not new.** Search before you build, test what you find on our own trace, and record who had it and what it means here in
  [REFERENCES.md](REFERENCES.md).
- **Ask what the stored bits already say.** `v_perm_b32` picking each byte from a value or its negative beat two multiplies by 9-21 %, with the same bits.
- **Count a part's bytes before calling its gap:** stock's hyper-connections trace at 1.46 ms against 2.0 ms of weights, because they load before each wait. What
  is left there is launches, and only fewer bytes (a lossy format) goes below.
- **Radiance's source for a tag can come from a fork's merge commit** whose parent is the tag (TP4-Lab `eab4949` for 2.13.0); `tools/manifest.py check --radiance` proves it.
- **At every new Radiance, re-time each kernel of ours that outranks a stock one.** Stock's hyper-connections were faster for three versions.
- The dense rows wait for memory, not arithmetic; the table-type expert rows wait for arithmetic: time follows the instructions, not the bytes. A launch costs 5-6 us before it moves a byte.
- A trick that won in another kernel of the same card is a guess here: signs by arithmetic won in stock's `iq2_xxs`, lost 7 % in our `iq2_s`.
- **Long prompts run at the 300 W power limit,** so less arithmetic there may pay twice. Look at power before calling a saving useless.
- A form that needs more registers usually loses, unless it halves the memory reads. A fold loses when its added work repeats in every block of a costly launch.
- **Bench a change of grid at one token row too:** half-size blocks gained 3 % at two to four rows and lost 36 % at one.
- `amdgpu_waves_per_eu` ignores a range such as `(1, 10)`; `(10, 10)` works.
- **Radiance declares a model several times at once at startup** (one thread for each smaller step size), so nothing a declare writes may be shared: `thread_local`, or a lock. One shared list ended servers with "double free" (`tests/float_types_check.sh`).
- **clang gives the startup lambdas of a reopened `namespace {` block the names of the block before's,** and keeps one body: `G4R_GV_W16` turned on `G4R_CR`. Use a named function there (`tests/lambda_scope_check.py`).
- **A listing scan that counts loads in loops overcounts:** a backward jump of the block layout looks like a loop. Read the loop itself before writing a fix.
- **The compiler folds a shift and a subtract back into a multiply.** An integer trick to avoid `v_mul_lo_u32` needs an empty asm on its middle value, and a look at the listing.
- **A wave number from `tid >> 5` is a vector register,** so every test on it becomes an exec-mask region; `readfirstlane` makes it scalar (`G4R_GV_UNI`).
- A new type needs all five places: `kGgTypes`, `gg_tab_bytes`, the dispatch switches, its row in `g4r_plugin.cpp`, and the tests'
  `block_scales.h`. One missing fails quietly.
- **A decoder can be proven bit for bit in the cloud** against gguf-py's dequantisers (`tests/decoder_gguf_py.py`), where no llama.cpp library is at hand; `decoder_check.sh` stays the check that counts.
- Checksums can't show which operations the plugin takes from Radiance: `tests/claims_check.sh` does.
- Radiance and this plugin both have a `gg_gemv_kernel` with different type numbers. Match a traced kernel to the pack by its count and size.

## Working

- **A branch that isn't merged is work nobody can find.** On 29 December five records and a bench sat on branches, and three of them read as never done. Merge the record even when the code stays behind.
- **Find the cause before the fix,** and leave a guard.
- **Before an idea goes on the list, look for it in our own records** (`tools/attempts.py find WORDS`), then in the sources.
- Finish every edit before a build starts, and never edit a script while it runs. Neither gives a warning.
- Try a new script without the card before it takes a turn on it.
- A test that makes its own git repository must drop the `GIT_*` variables: in a commit hook they name the real one.
- **Test the settings that ship together, together.** A bigger prompt chunk was tested with the faster path on and committed for a pack that had it off; there the copy buffer didn't fit and prompts took three times as long.
- **A mark's baseline holds only the form compared with.** One for bigger prompt chunks was set from the slowest boot of either size, so it could not have caught the bigger size writing slower.
- **Let the script print the table that goes into a record.** A row typed by hand had its two sizes swapped, and read as a slowdown that wasn't there.
- Settings kept in two places drift: have one check compare them.
- **Try a script the way a newcomer runs it: from a fresh clone.** v0.1.9's streamed builder had passed whole builds, all in a clone with folders left by earlier ones; in a new one every Flash-Next build stopped at once.
- **A pin read through a stored copy of a web page is a guess until checked at its source:** the cloud reads Hugging Face only through a fetch tool's copies, some days old. `tools/wstream.py check` compares streams.toml with the repositories, and a wrong pin can only stop a build.
