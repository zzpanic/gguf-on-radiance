"""tools/kld_import.py on a small made-up set: sizes, order, the KL's parts against a direct sum, and a wrong checksum refused."""
import hashlib, json, os, subprocess, sys, tempfile
import numpy as np
tool = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "kld_import.py")
rng, W = np.random.default_rng(1), 700
with tempfile.TemporaryDirectory() as d:
    for s in ("corpus", "reference"): os.mkdir(f"{d}/{s}")
    valid = np.sort(rng.choice(W, 650, replace=False))
    cases, shapes, sums, raw = [], [], {}, {}
    for name, n in (("a_40", 40), ("wiki2_r0", 90)):
        x = (rng.standard_normal((n, W)) * 4).astype("<f4"); x.tofile(f"{d}/reference/{name}.f32"); raw[name] = x
        cases.append({"id": name, "token_ids": rng.choice(valid, n).tolist()}); shapes.append({"id": name, "shape": [n, W]})
        sums[name] = hashlib.sha256(x.tobytes()).hexdigest()
    for p, v in (("corpus/all-cases.json", {"cases": cases}), ("reference/manifest.json", {"cases": shapes}), ("vocab.json", {"valid_token_ids": valid.tolist()}), ("manifest.json", sums)):
        json.dump(v, open(f"{d}/{p}", "w"))
    run = lambda out: subprocess.run([sys.executable, tool, out, "--dir", d, "--top", "64"], capture_output=True, text=True)
    r = run(d + "/out"); assert r.returncode == 0, r.stderr
    m = json.load(open(d + "/out/kld.json")); assert m["rows"] == 39 + 34 and [x["row0"] for x in m["docs"]] == [0, 39]
    e = np.fromfile(d + "/out/top.bin", [("id", "<i4"), ("lp", "<f4")]).reshape(73, 64); q = np.fromfile(d + "/out/rows.f32", "<f4").reshape(73, 3)
    assert len(np.fromfile(d + "/out/tokens.i32", "<i4")) == 130
    for row, (c, p) in {0: (0, 0), 38: (0, 38), 39: (1, 55), 72: (1, 88)}.items():
        lp = np.full(W, -np.inf); v = raw[cases[c]["id"]][p, valid].astype(float); lp[valid] = v - np.log(np.exp(v).sum())
        o = np.argsort(-lp)[:64]; assert (e["id"][row] == o).all() and np.allclose(e["lp"][row], lp[o], atol=1e-5)
        k = lp[valid]; assert np.allclose(q[row], [-lp[cases[c]["token_ids"][p + 1]], -(np.exp(k) * k).sum(), 1 - np.exp(lp[o]).sum()], atol=1e-5)
    with open(f"{d}/reference/a_40.f32", "r+b") as f: f.write(b"\0\0\0\0")
    assert run(d + "/bad").returncode != 0 and not os.path.exists(d + "/bad/kld.json")
print("kld_import: ok")
