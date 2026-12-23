---
name: score-accuracy
description: Find out what a rounding shortcut costs in quality - a kernel form with other last bits, int8 arithmetic, a KV cache format - against the model's own noise floor, one change at a time and by context length. Use for "does this lose accuracy", "which step loses most", or before making a form that rounds the default.
---

**Both arms run `i8` KV** (`kv-cache-dtype: i8` in BASEYAML): it is the input we serve, the same for both, so the difference is the calculation's alone.
Never add its loss to a kernel's or read it as room for one (`docs/KL.md`, data and calculation). bf16 KV only to study the KV cache itself.

# Score what a shortcut costs

The rule is in `docs/KL.md` (How much may a faster kernel cost?). There is no fixed limit: the yardstick is a harmless change on the same texts.

1. **Say what kind of error it is.** Fresh rounding at each step mostly cancels. A stored value (the KV cache) is read again by every later token and can build
   up. The pack's own weights are off by the same amount every time. The second kind needs the depth run.
2. **Look for errors that lean one way** in the source: cutting off, clamping, a tie rule. Size matters less than lean.
3. **Run it:** `tools/ab/accuracy.sh STEP PLUGINS` for short texts, `... depth` for 1K, 8K and 28K tokens. A new shortcut is one more line in `ARMS=FILE`.
   Its script says what else it needs. Timing doesn't matter here, so a build can run beside it.
4. **Check before believing:** `again` must score 0 with every text identical, and each switch must show in its server's log.
5. **Read it against `harmless`:** no worse than that is free. Above it, compare KL added with ms saved. Read the *typical step* line first: with 132 texts it shows a
   difference of a fifth, where the mean needs 500 to 1,700 texts to show 0.001, as a few texts make up most of it. Don't call two arms equal because the mean didn't tell them
   apart: the tool prints the smallest difference it could have seen. Decide the number of texts before the run, and use more than one harmless change. Separate scores added up overstate the total, so `served` decides.
6. **KL says how far the text moves, not whether it gets worse.** Before a default changes on a score above the floor, run tasks too.
7. Results go in `docs/attempts/`, with build, pack, texts and token counts.
