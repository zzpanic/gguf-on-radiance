---
name: score-accuracy
description: Find out what a rounding shortcut costs in quality - a kernel form with other last bits, int8 arithmetic, a KV cache format - against the model's own noise floor, one change at a time and by context length. Use for "does this lose accuracy", "which step loses most", or before making a form that rounds the default.
---

# Score what a shortcut costs

This scores one shortcut: in `accuracy-budget` after its time is shown, in `map-accuracy` whatever its time. The yardstick is several harmless changes on the same texts.

**Both arms run `i8` KV** (`kv-cache-dtype: i8` in BASEYAML): it is the input we serve, the same for both, so the difference is the calculation's alone.
Never add its loss to a kernel's or read it as room for one (`docs/KL.md`, data and calculation). bf16 KV only to study the KV cache itself, and for the reference in `map-accuracy`.

1. **Say what kind of error it is.** Fresh rounding at each step mostly cancels. A stored value (the KV cache) is read again by every later token and can build
   up. The pack's own weights are off by the same amount every time. The second kind needs the depth run.
2. **Look for errors that lean one way** in the source: cutting off, clamping, a tie rule. Size matters less than lean.
3. **Run it:** `tools/ab/accuracy.sh STEP PLUGINS` for short texts, `... depth` for 1K, 8K and 28K tokens. A new shortcut is one more line in `ARMS=FILE`.
   Its script says what else it needs. Timing doesn't matter here, so a build can run beside it.
4. **Check before believing:** `again` must score 0 with every text identical, and each switch must show in its server's log.
5. **Read it against the harmless changes,** checked to have changed the output's bytes, **of different kinds, with their own spread in the error**: on WikiText-2 seven of them ranged from 0.0067 to 0.0079, so
   nothing under about 0.0013 is told apart there. Inside that, say "not told apart, at most ...", never "free". Report a measurement; a pass limit needs a basis (`docs/KL.md`). The *mean KL* decides, and 132 texts show 0.002 of it. The *typical step* ranks shortcuts and doesn't pass or
   fail one. Don't call two arms equal because the mean didn't tell them apart: the tool prints the smallest difference it could have seen. Separate scores don't add up, so a run with
   everything on (`served`) decides for the whole. Texts drop out when they part, so this says nothing about long replies (`docs/KL.md`, What a score can and can't say).
6. **KL says how far the text moves, not whether it gets worse.** Before a default changes on a score above the floor, run tasks too.
7. Results go in `docs/attempts/`, with build, pack, texts and token counts.
