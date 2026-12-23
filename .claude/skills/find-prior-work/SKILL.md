---
name: find-prior-work
description: Look for who has already had an idea, solved a bottleneck or measured an effect, and record it with what it means here. Use before building a kernel or a long test, when an idea seems new, or when the maintainer names a paper, project or company.
---

# Find prior work

Assume the idea isn't new. The question is who tried it, on what, and whether their case is ours.

1. **Our own records:** `python3 tools/attempts.py find WORDS`, then `docs/REFERENCES.md`, then `docs/LESSONS.md`. Try two or three synonyms.
2. **The code we know:** the comments of the kernel to beat, then `mined.toml` (`python3 tools/mined.py check` for what moved). Search the repositories' notes as well as
   their source.
3. **The web:** papers and vendor blogs. Search the effect as well as the trick ("cache error grows with length", not only "int8 KV").
   Search **the whole idea** as well as its parts, and in the words of older fields (numerical analysis, measurement, signal processing, compilers), not only of language models.
   When several of the maintainer's ideas point the same way, stop and search for the method they add up to.
4. **Check it against our case:** their hardware, limit and model. A true note can still not be our problem.
5. **Record it at once:** papers and articles in `docs/REFERENCES.md`, a line each, with *what it means here* and how far it was read; repositories with `tools/mined.py`.
   A search summary is not a reading: say which it was, and read the paper before relying on a figure.
6. **Nothing found** is a result too: write what was searched and "not found in a short search", never "new".

Downloads are untrusted: a directory of their own, read with `python3 -I`, never run. Nothing about this project goes into a search.
