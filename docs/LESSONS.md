# Lessons

What the work has taught, a line each: read at the start of every session. A new one goes in with the round that taught it, and gets a check
that stops the mistake where one is possible. How each was learned: `tools/attempts.py find WORDS`.

## Measuring

- **Check the card's memory speed first** (`tests/vram_bw.sh`). Writing `manual` back after `profile_standard` leaves it at a quarter, for days.
- **A difference counts only beyond its own spread,** with the text the same or the change explained. Measure the spread each time.
- **A kernel bench needs every served switch** (`serve/coder-default.env`): without `G4R_I8=1` it times the plain expert kernels, and without `G4R_I8_LEAN=1` a slower int8 one.
- **Read the log for the switch** before believing an arm: a switch that didn't reach the server looks like "no gain".
- Compare times only within one build and one power level, with nothing else compiling, copying or downloading.
- **A bench on random data can't clear a kernel that rounds.** Score the served model's own text (KL) before accepting one; scoring each
  switch alone against the build before takes minutes.
- Two requests at once share different steps each boot, so only a single request's text is a gate.
- GPU counters read 0 at the `manual` level and work at `profile_*`. Use them on a bench: a served model hangs under them.
- **Try an idea in one weight type first:** `tests/quick.sh` and `tests/form_bench.sh` answer in minutes what a full build answers in 40.
- **A figure above the possible maximum means the maximum is wrong,** and so are its neighbours: repeated or cached reads make a bench look better than the card.
- A median hides rare waits. Look at how the steps differ, too.

## Accuracy

- **A harmless change moves the text too:** other last bits in one kernel give KL 0.003, and other words in 4 texts of 10. Measure that floor first; a shortcut at
  the floor is free.
- **What is stored matters more than how it is calculated.** A typical step moves 1.1 to 1.2 times as far as with a harmless change for the dense pair forms
  and int8 experts, 3.8 times for the `i8` KV cache.
- **Work out how many samples a question needs before the run.** Steps of one text aren't independent, so count texts: 132 show 0.002 in the mean KL, 0.001 takes 500 or more. "No
  difference seen" is worth only the smallest difference the run could have shown. The typical step (a ratio on a log scale) needs far fewer.
- **Short texts can't show an error that builds up.** A rounded cache is read again by every later token: test it at depth.
- Errors that lean one way do more harm than larger ones that cancel.

## Kernels

- **An idea is probably not new.** Search before you build, test what you find on our own trace, and record who had it and what it means here in
  [REFERENCES.md](REFERENCES.md).
- **Ask what the stored bits already say.** `v_perm_b32` picking each byte from a value or its negative beat two multiplies by 9-21 %, with the same bits.
- **At every new Radiance, re-time each kernel of ours that outranks a stock one.** Stock's hyper-connections were faster for three versions.
- The dense rows wait for memory, not arithmetic; the table-type expert rows wait for arithmetic: time follows the instructions, not the bytes. A launch costs 5-6 us before it moves a byte.
- A trick that won in another kernel of the same card is a guess here: signs by arithmetic won in stock's `iq2_xxs`, lost 7 % in our `iq2_s`.
- **Long prompts run at the 300 W power limit,** so less arithmetic there may pay twice. Look at power before calling a saving useless.
- A form that needs more registers usually loses, unless it halves the memory reads.
- A new type needs all five places: `kGgTypes`, `gg_tab_bytes`, the dispatch switches, its row in `g4r_plugin.cpp`, and the tests'
  `block_scales.h`. One missing fails quietly.
- Checksums can't show which operations the plugin takes from Radiance: `tests/claims_check.sh` does.
- Radiance and this plugin both have a `gg_gemv_kernel` with different type numbers. Match a traced kernel to the pack by its count and size.

## Working

- **Find the cause before the fix,** and leave a guard.
- **Before an idea goes on the list, look for it in our own records** (`tools/attempts.py find WORDS`), then in the sources.
- Finish every edit before a build starts, and never edit a script while it runs. Neither gives a warning.
- Try a new script without the card before it takes a turn on it.
- A test that makes its own git repository must drop the `GIT_*` variables: in a commit hook they name the real one.
- Settings kept in two places drift: have one check compare them.
