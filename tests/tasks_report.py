#!/usr/bin/env python3
"""tasks_report.py A B: two sides of tests/tasks.sh, the same questions, one line a test: right with A, right with B, the questions only one of them got right, the difference with its 95 % range,
and McNemar's exact p. The range comes from the questions that differ alone, so it is far narrower than the two scores' own errors. No pass mark: a person reads it (checks.toml, tasks)."""
import glob, json, math, os, sys


def lines(f): return [json.loads(x) for x in open(f, encoding="utf-8") if x.strip()]


def right(d):
    """{test: {question: right?}}"""
    R = {}
    for f in glob.glob(d + "/bfcl/result/**/*_result.json", recursive=True):
        cat = os.path.basename(f)[len("BFCL_v4_"):-len("_result.json")]; ids = [x["id"] for x in lines(f)]
        s = glob.glob(d + f"/bfcl/score/**/BFCL_v4_{cat}_score.json", recursive=True)
        if not s: sys.exit(f"{d}: {cat} has answers but no score")
        s = lines(s[0]); wrong = {x["id"] for x in s[1:]}
        if s[0]["total_count"] != len(ids) or len(ids) - len(wrong) != s[0]["correct_count"]: sys.exit(f"{d}: {cat}: {len(ids)} answers, but the score counts {s[0]}")
        R["tool calls: " + cat] = {i: i not in wrong for i in ids}
    for f in sorted(glob.glob(d + "/gsm8k/**/samples_gsm8k_*.jsonl", recursive=True))[-1:]:
        R["maths: GSM8K"] = {str(x["doc_id"]): x["exact_match"] > 0 for x in lines(f) if x.get("filter") == "flexible-extract"}
    return R


def row(name, a, b):
    if set(a) != set(b): sys.exit(f"{name}: not the same questions ({len(a)} and {len(b)})")
    n = len(a); only_a = sum(a[i] and not b[i] for i in a); only_b = sum(b[i] and not a[i] for i in a); m = only_a + only_b; d = (only_b - only_a) / n
    se = math.sqrt(max(m - (only_b - only_a) ** 2 / n, 0)) / n; k = min(only_a, only_b); p = min(1.0, 2 * sum(math.comb(m, i) for i in range(k + 1)) / 2 ** m) if m else 1.0
    rng = f"({100 * (d - 1.96 * se):+.2f} to {100 * (d + 1.96 * se):+.2f})" if m else f"(none of {n} differ)"
    print(f"{name:38s} {n:5d}  {100 * sum(a.values()) / n:6.2f} % {100 * sum(b.values()) / n:6.2f} %   {only_a:3d} {only_b:3d}   {100 * d:+5.2f} {rng}   p {p:.2f}")


if __name__ == "__main__":
    if len(sys.argv) != 3: sys.exit(__doc__)
    A, B = map(right, sys.argv[1:])
    if not A or set(A) != set(B): sys.exit(f"not the same tests: {sorted(A)} and {sorted(B)}")
    print(f"A = {sys.argv[1]}, B = {sys.argv[2]}\n{'':38s}     n       A        B     only A, only B   B less A, points")
    for k in sorted(A): row(k, A[k], B[k])
    t = [{(k, i): v for k in S if k.startswith("tool") for i, v in S[k].items()} for S in (A, B)]
    if t[0]: row("tool calls, all", *t)
