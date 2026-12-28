#!/usr/bin/env python3
"""The Hy4.1-flash GGUF as a "skeleton" checkpoint that rad-convert can read (tools/skeleton.py's idea, for hy_v4_flash).

    tools/skeleton_hy41.py MODEL.gguf HFDIR OUT --src-path /m/MODEL.gguf --engram-path /e/ENGRAM.gguf [--draft DFLY.gguf] [--vision MMPROJ.gguf]

The names are the original checkpoint's, which plugins/hyv4flash_gguf maps. Block tensors and the lookup tables are holes: the
ggufimport quantiser reads them from the GGUFs (recipe.txt). Float tensors are the GGUF's own, moved and never rounded, undoing what
llama.cpp's conversion/hy_v4_flash.py (b13562) rearranged:
  attn_k_b, attn_v_b   back into one kv_b_proj: a head's key rows, then its value rows, head after head
  engram_kv, _kv_b     back into the four key projections and the value projection
  engram_gate          llama.cpp stores norm_key x norm_query, one product. It goes in as norm_key with norm_query 1: the plugin multiplies
                       both into the same dot product
  ple.head_offsets     rows of one joined table there, of each layer's own table here
HFDIR holds the original model's config.json, tokenizer files and chat template.
--draft adds the DFly2.1 draft model, all floats, under model.dfly_layers. Its seven slot scales become seven weights of one number, as the plugin reads them.
--vision adds the image tower and its projector under vit., from the BF16 mmproj file. Its F32 tensors hold 16-bit values and go in as BF16, checked bit for bit.
llama.cpp dropped the position table's row 0, which the tower never reads: it goes back in as zeros."""
import argparse, array, itertools, json, os, re, shutil, struct, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguflib  # noqa: E402

A = "hy_v4_flash"
LAYER = {  # GGUF leaf: the checkpoint's leaf, under model.layers.N.
    "attn_norm.weight": "input_layernorm.weight", "ffn_norm.weight": "post_attention_layernorm.weight",
    "attn_q_a.weight": "self_attn.q_a_proj.weight", "attn_q_a_norm.weight": "self_attn.q_a_layernorm.weight",
    "attn_q_b.weight": "self_attn.q_b_proj.weight", "attn_kv_a_mqa.weight": "self_attn.kv_a_proj_with_mqa.weight",
    "attn_kv_a_norm.weight": "self_attn.kv_a_layernorm.weight", "attn_gate.weight": "self_attn.linear_gate.weight",
    "attn_output.weight": "self_attn.o_proj.weight", "post_attention_norm.weight": "self_attn.post_proj_norm.weight",
    "attn_sinks.weight": "self_attn.learnable_sink_param",
    "indexer.attn_k.weight": "self_attn.compressed_indexer.token_key_projection.weight",
    "indexer.k_norm.weight": "self_attn.compressed_indexer.token_key_norm.weight",
    "indexer.attn_q_b.weight": "self_attn.compressed_indexer.query_projection.weight",
    "indexer.proj.weight": "self_attn.compressed_indexer.head_weight_projection.weight",
    "indexer_compressor_value.weight": "self_attn.compressed_indexer.key_value_projection.weight",
    "indexer_compressor_gate.weight": "self_attn.compressed_indexer.key_gate_projection.weight",
    "indexer_compressor_ape.weight": "self_attn.compressed_indexer.intra_group_ape",
    "indexer_compressor_norm.weight": "self_attn.compressed_indexer.key_norm.weight",
    "ffn_gate.weight": "mlp.gate_proj.weight", "ffn_up.weight": "mlp.up_proj.weight", "ffn_down.weight": "mlp.down_proj.weight",
    "ffn_gate_shexp.weight": "mlp.shared_experts.gate_proj.weight", "ffn_up_shexp.weight": "mlp.shared_experts.up_proj.weight",
    "ffn_down_shexp.weight": "mlp.shared_experts.down_proj.weight", "ffn_gate_inp.weight": "mlp.gate.weight",
    "exp_probs_b.bias": "mlp.gate.e_score_correction_bias", "ffn_routed_down.weight": "mlp.routed_expert_down_proj.weight",
    "ffn_routed_up.weight": "mlp.routed_expert_up_proj.weight",
    "hc_attn_fn.weight": "hc_attn_layer.hc_pre.hc_fn", "hc_attn_base.weight": "hc_attn_layer.hc_pre.hc_base",
    "hc_attn_scale.weight": "hc_attn_layer.hc_pre.hc_scale", "hc_ffn_fn.weight": "hc_mlp_layer.hc_pre.hc_fn",
    "hc_ffn_base.weight": "hc_mlp_layer.hc_pre.hc_base", "hc_ffn_scale.weight": "hc_mlp_layer.hc_pre.hc_scale",
    "engram_pre_gamma.weight": "engram_layer.unified_pre_gamma"}
MODEL = {"token_embd.weight": "model.embed_tokens.weight", "output.weight": "lm_head.weight", "output_norm.weight": "model.norm.weight",
         "output_hc_fn.weight": "model.hc_head.hc_head_fn", "output_hc_base.weight": "model.hc_head.hc_head_base",
         "output_hc_scale.weight": "model.hc_head.hc_head_scale"}
DRAFT = "hy_v4_next_dfly"
DFLY = {  # the draft GGUF's own names, under model.dfly_layers.
    "output_norm.weight": "final_norm.weight", "dfly_confidence.weight": "confidence_head.proj.weight", "dfly_confidence.bias": "confidence_head.proj.bias",
    "dfly_fusion_eh.weight": "mtp_fusion.eh_proj.weight", "dfly_fusion_enorm.weight": "mtp_fusion.enorm.weight", "dfly_fusion_hnorm.weight": "mtp_fusion.hnorm.weight",
    "dfly_fusion_gate.weight": "mtp_fusion.gate", "dfly_fusion_gate1.weight": "mtp_fusion.gate1", "dfly_fusion_gate2.weight": "mtp_fusion.gate2",
    "dfly_correction_enorm.weight": "logit_correction.embed_norm.weight", "dfly_correction_hnorm.weight": "logit_correction.hidden_norm.weight",
    "dfly_correction_gate.weight": "logit_correction.gate_proj.weight", "dfly_correction_up.weight": "logit_correction.up_proj.weight",
    "dfly_correction_down.weight": "logit_correction.down_proj.weight", "dfly_correction_out.weight": "logit_correction.out_proj.weight"}
VIT = {  # the mmproj's names, under vit.
    "v.patch_embd.weight": "embeddings.patch_embedding.weight", "v.patch_embd.bias": "embeddings.patch_embedding.bias",
    "v.position_embd.weight": "embeddings.position_embedding.weight", "v.image_newline": "perceive.image_newline", "mm.pre_norm.weight": "perceive.norm.weight",
    "mm.0.weight": "perceive.proj.0.weight", "mm.0.bias": "perceive.proj.0.bias", "mm.2.weight": "perceive.proj.2.weight", "mm.2.bias": "perceive.proj.2.bias"}
VIT_LAYER = {"ln1": "input_layernorm", "ln2": "post_attention_layernorm", "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj",
             "attn_out": "self_attn.o_proj", "ffn_up": "mlp.dense_h_to_4h", "ffn_down": "mlp.dense_4h_to_h"}
SIZE = {"F32": 4, "BF16": 2, "I8": 1, "I32": 4, "I64": 8}
BLOCKS = ("*ffn_gate_up_exps*", "*ffn_down_exps*", "*shexp*", "blk.*attn_gate.weight", "blk.*attn_output.weight", "*attn_q_nope*", "*attn_q_rope*", "output.weight")


def join_kv(k, v, heads, nope, val, lora):
    """k: [heads][lora][nope] and v: [heads][val][lora], 16-bit values -> [heads x (nope + val)][lora]."""
    k, v = memoryview(k).cast("H"), array.array("H", v)
    out = bytearray()
    for h in range(heads):
        base = h * lora * nope
        head = array.array("H", k[base:base + lora * nope])
        for n in range(nope):
            out += head[n::nope].tobytes()
        out += v[h * val * lora:(h + 1) * val * lora].tobytes()
    return bytes(out)


def split(name, data, dtype, shape, names):
    """One tensor's rows as len(names) equal tensors."""
    n, step = len(names), len(data) // len(names)
    for i, leaf in enumerate(names):
        yield name + leaf, dtype, shape, data[i * step:(i + 1) * step]


def tables(g):
    """{layer: (first row in the joined table, rows, offsets, moduli, multipliers)}"""
    layers, vocab = g.get(f"{A}.ple.layers"), g.get(f"{A}.ple.head_vocab_sizes")
    offs, mult, n = g.get(f"{A}.ple.head_offsets"), g.get(f"{A}.ple.layer_multipliers"), int(g.get(f"{A}.ple.ngram_size"))
    h, out = len(vocab) // len(layers), {}
    for i, l in enumerate(layers):
        o, v = offs[i * h:(i + 1) * h], vocab[i * h:(i + 1) * h]
        if any(o[j] + v[j] != o[j + 1] for j in range(h - 1)):
            raise SystemExit(f"skeleton: layer {l}'s lookup heads don't follow each other in the table")
        out[l] = (o[0], sum(v), [x - o[0] for x in o], v, mult[i * n:(i + 1) * n])
    return out


def tensors(g):
    """(name, dtype, shape, bytes, or None for a hole)"""
    nope = int(g.get(f"{A}.attention.key_length_mla")) - int(g.get(f"{A}.rope.dimension_count"))
    val, lora, hc = (int(g.get(f"{A}.{k}")) for k in ("attention.value_length_mla", "attention.kv_lora_rank", "hyper_connection.count"))
    token_map = struct.pack(f"<{len(g.get(f'{A}.engram.token_map'))}i", *g.get(f"{A}.engram.token_map"))
    done = set()
    for name, t in g.tensors.items():
        dtype, m = gguflib.FLOAT_TYPES.get(t.type, "I8"), re.match(r"blk\.(\d+)\.(.*)", name)
        data = g.data(name) if dtype != "I8" else None
        if not m:
            yield MODEL[name], dtype, t.shape, data
            continue
        l, leaf = int(m[1]), m[2]
        p, e = f"model.layers.{l}.", f"model.layers.{l}.engram_layer."
        if leaf in LAYER:
            yield p + LAYER[leaf], dtype, t.shape, data
        elif leaf in ("ffn_gate_exps.weight", "ffn_up_exps.weight"):      # one stacked tensor, gate rows first
            other = g.tensors[f"blk.{l}.ffn_up_exps.weight"]
            if leaf.startswith("ffn_gate"):
                if other.type != t.type or other.ne != t.ne:
                    raise SystemExit(f"skeleton: layer {l}'s gate and up experts differ in type or shape")
                yield p + "mlp.experts.gate_up_proj", "I8", [t.ne[2], 2 * t.ne[1], t.ne[0]], None
        elif leaf == "ffn_down_exps.weight":
            yield p + "mlp.experts.down_proj", "I8", t.shape, None
        elif leaf in ("post_ffw_norm.weight",):
            yield p + ("mlp.combine_output_norm.weight" if f"blk.{l}.ffn_gate_inp.weight" in g.tensors else "mlp.post_fc2_norm.weight"), dtype, t.shape, data
        elif leaf == "attn_k_b.weight":
            v = g.tensors[f"blk.{l}.attn_v_b.weight"]
            if t.type != 30 or v.type != 30 or t.ne[:2] != [nope, lora] or v.ne[:2] != [lora, val] or t.ne[2] != v.ne[2]:
                raise SystemExit(f"skeleton: layer {l}'s attn_k_b / attn_v_b are not the shapes this joins")
            yield p + "self_attn.kv_b_proj.weight", "BF16", [t.ne[2] * (nope + val), lora], join_kv(data, g.data(v.name), t.ne[2], nope, val, lora)
        elif leaf == "attn_v_b.weight":
            pass
        elif leaf == "engram_kv.weight":
            yield from split(e, data, dtype, [t.ne[1] // (hc + 1), t.ne[0]], [f"key_projs.{c}.weight" for c in range(hc)] + ["value_proj.weight"])
        elif leaf == "engram_kv_b.weight":
            yield from split(e, data, dtype, [t.ne[0]], [f"key_projs.{c}.bias" for c in range(hc)] + ["value_proj.bias"])
        elif leaf == "engram_gate.weight":
            yield from split(e, data, dtype, [t.ne[0]], [f"norm_key.{c}.weight" for c in range(hc)])
            for c in range(hc):
                yield e + f"norm_query.{c}.weight", "F32", [t.ne[0]], struct.pack("<f", 1.0) * t.ne[0]
        elif leaf == "engram_hc_scale.weight":
            yield from split(e, data, dtype, [t.ne[0]], [f"unified_per_hc_scales.{c}" for c in range(hc)])
        elif leaf == "engram_lookup_norm.weight":
            yield from split(e, data, dtype, [t.ne[0]], [f"lookup_per_head_norms.{c}.weight" for c in range(t.ne[1])])
        else:
            raise SystemExit(f"skeleton: '{name}' has no place in the checkpoint")
        done.add(leaf)
    for l, (_, rows, offs, vocab, mult) in tables(g).items():
        yield f"model.layers.{l}.engram_layer.multi_head_embedding.embedding.weight", "BF16", [rows, int(g.get(f"{A}.embedding_length_per_layer_input"))], None
        yield f"model.layers.{l}.engram_layer.lookup_table", "I32", [len(token_map) // 4], token_map
        for leaf, v in (("hash_multipliers", mult), ("head_vocab_sizes", vocab), ("head_offsets", offs)):
            yield f"engram.{l}.{leaf}", "I64", [len(v)], struct.pack(f"<{len(v)}q", *v)


def draft_tensors(d):
    """The draft model's tensors, as tensors() gives the model's."""
    nope = int(d.get(f"{DRAFT}.attention.key_length_mla")) - int(d.get(f"{DRAFT}.rope.dimension_count"))
    val, lora = (int(d.get(f"{DRAFT}.{k}")) for k in ("attention.value_length_mla", "attention.kv_lora_rank"))
    top = "model.dfly_layers."
    for name, t in d.tensors.items():
        if t.type not in gguflib.FLOAT_TYPES:
            raise SystemExit(f"skeleton: the draft's {name} is not a float; use the BF16 file")
        dtype, data, m = gguflib.FLOAT_TYPES[t.type], d.data(name), re.match(r"blk\.(\d+)\.(.*)", name)
        if name == "dfly_correction_scale.weight":
            yield from split(top, data, dtype, [1], [f"logit_correction.slot_scale.{i}" for i in range(t.ne[0])])
        elif not m:
            yield top + DFLY[name], dtype, t.shape, data
        elif m[2] == "attn_k_b.weight":
            v = d.tensors[f"blk.{m[1]}.attn_v_b.weight"]
            if t.type != 30 or v.type != 30 or t.ne[:2] != [nope, lora] or v.ne[:2] != [lora, val] or t.ne[2] != v.ne[2]:
                raise SystemExit(f"skeleton: draft layer {m[1]}'s attn_k_b / attn_v_b are not the shapes this joins")
            yield f"{top}{m[1]}.self_attn.kv_b_proj.weight", "BF16", [t.ne[2] * (nope + val), lora], join_kv(data, d.data(v.name), t.ne[2], nope, val, lora)
        elif m[2] != "attn_v_b.weight":
            yield f"{top}{m[1]}.{LAYER[m[2]]}", dtype, t.shape, data


def vision_tensors(v):
    """The image tower's tensors, as tensors() gives the model's."""
    for name, t in v.tensors.items():
        dtype, data, shape, m = gguflib.FLOAT_TYPES.get(t.type), v.data(name), list(t.shape), re.fullmatch(r"v\.blk\.(\d+)\.(\w+)\.(weight|bias)", name)
        if dtype == "F32":
            h = array.array("H", bytes(data))
            if any(h[0::2]):
                raise SystemExit(f"skeleton: the image tower's {name} holds more than 16 bits a value")
            data = h[1::2].tobytes()
        elif dtype != "BF16":
            raise SystemExit(f"skeleton: the image tower's {name} is neither BF16 nor F32; use the BF16 file")
        if name == "v.position_embd.weight":
            data, shape = bytes(2 * shape[1]) + bytes(data), [shape[0] + 1, shape[1]]
        yield "vit." + (f"layers.{m[1]}.{VIT_LAYER[m[2]]}.{m[3]}" if m else VIT[name]), "BF16", shape, data


def config(g, hf, d=None, v=None):
    """The original config, checked against the GGUF's own numbers, without the parts not served yet."""
    c = json.load(open(os.path.join(hf, "config.json"), encoding="utf-8"))
    t = c["text_config"]
    for key, gk in (("hidden_size", "embedding_length"), ("num_hidden_layers", "block_count"), ("vocab_size", "vocab_size"), ("n_routed_experts", "expert_count"),
                    ("num_experts_per_tok", "expert_used_count"), ("moe_intermediate_size", "expert_feed_forward_length"), ("q_lora_rank", "attention.q_lora_rank"),
                    ("kv_lora_rank", "attention.kv_lora_rank"), ("hc_mult", "hyper_connection.count"), ("sliding_window", "attention.sliding_window"),
                    ("engram_pad_id", "engram.pad_token_id"), ("index_topk", "attention.indexer.top_k")):
        if int(t[key]) != int(g.get(f"{A}.{gk}")):
            raise SystemExit(f"skeleton: config.json's {key} is {t[key]}, the GGUF's {gk} {g.get(f'{A}.{gk}')}")
    primes = t["engram_layer_head_vocab_sizes"]
    for l, (_, _, _, vocab, _) in tables(g).items():
        if [p for grp in primes[str(l + 1)] for p in grp] != list(vocab):
            raise SystemExit(f"skeleton: layer {l}'s lookup moduli differ between config.json and the GGUF")
    if v is None:
        c.pop("vision_config", None)
    else:
        for key, gk in (("hidden_size", "embedding_length"), ("intermediate_size", "feed_forward_length"), ("num_hidden_layers", "block_count"), ("patch_size", "patch_size"),
                        ("num_attention_heads", "attention.head_count"), ("spatial_merge_size", "spatial_merge_size"), ("max_image_size", "image_size"), ("out_hidden_size", "projection_dim")):
            if int(c["vision_config"][key]) != int(v.get(f"clip.vision.{gk}")):
                raise SystemExit(f"skeleton: config.json's vision {key} is {c['vision_config'][key]}, the image file's {gk} {v.get(f'clip.vision.{gk}')}")
    if d is None:
        for k in [k for k in c if k.startswith("dfly_")]:
            c.pop(k)
    else:
        for key, gk in (("dfly_num_hidden_layers", "block_count"), ("dfly_block_size", "block_size"), ("dfly_target_kv_layers", "target_kv_layers"),
                        ("dfly_target_index_layer", "target_index_layers"), ("dfly_target_index_topk", "target_index_top_k"), ("dfly_mtp_fusion", "mtp_fusion"),
                        ("dfly_logit_correction_rank", "logit_correction_rank"), ("dfly_intermediate_size", "feed_forward_length")):
            if c[key] != d.get(f"{DRAFT}.{gk}"):
                raise SystemExit(f"skeleton: config.json's {key} is {c[key]}, the draft's {gk} {d.get(f'{DRAFT}.{gk}')}")
        if c["dfly_mask_token_id"] != d.get("tokenizer.ggml.mask_token_id"):
            raise SystemExit("skeleton: the draft's mask token differs from config.json's")
    c["quantization_config"] = {"quant_method": "gguf"}
    return c


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("gguf"); ap.add_argument("hf"); ap.add_argument("out")
    ap.add_argument("--src-path", required=True); ap.add_argument("--engram-path", required=True); ap.add_argument("--draft"); ap.add_argument("--vision")
    a = ap.parse_args()
    g = gguflib.GGUF(a.gguf)
    if g.get("general.architecture") != A:
        raise SystemExit(f"skeleton: this is {g.get('general.architecture')}, not {A}")
    d = gguflib.GGUF(a.draft) if a.draft else None
    if d and d.get("general.architecture") != DRAFT:
        raise SystemExit(f"skeleton: the draft is {d.get('general.architecture')}, not {DRAFT}")
    v = gguflib.GGUF(a.vision) if a.vision else None
    if v and v.get("clip.projector_type") != A:
        raise SystemExit(f"skeleton: the image file's projector is {v.get('clip.projector_type')}, not {A}")
    os.makedirs(a.out)
    json.dump(config(g, a.hf, d, v), open(os.path.join(a.out, "config.json"), "w"), indent=1)
    # processor_config.json says how a picture is resized and scaled; without it Radiance falls back to another model family's colours.
    for f in ("tokenizer.json", "tokenizer_config.json", "generation_config.json", "chat_template.jinja") + (("processor_config.json",) if v else ()):
        shutil.copyfile(os.path.join(a.hf, f), os.path.join(a.out, f))
    # Names and sizes first, then the data one tensor at a time: the whole is 6 GiB.
    head, at, hole, spans = {}, 0, 0, []
    tmp = os.path.join(a.out, "data.tmp")
    with open(tmp, "wb") as f:
        for name, dtype, shape, data in itertools.chain(tensors(g), draft_tensors(d) if d else (), vision_tensors(v) if v else ()):
            size = SIZE[dtype]
            for s in shape:
                size *= s
            if data is not None and len(data) != size or name in head:
                raise SystemExit(f"skeleton: '{name}' has {len(data or b'')} bytes for {size}, or comes twice")
            head[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [at, at + size]}
            if data is None:
                f.seek(size, os.SEEK_CUR); hole += size
            else:
                f.write(data); spans.append((at, size))
            at += size
        f.truncate(at)
    blob = json.dumps(head, separators=(",", ":")).encode(); blob += b" " * (-len(blob) % 8)
    with open(tmp, "rb") as i, open(os.path.join(a.out, "model.safetensors"), "wb") as o:
        o.write(struct.pack("<Q", len(blob)) + blob); base = o.tell()
        for s, n in spans:
            i.seek(s); o.seek(base + s)
            while n:
                b = i.read(min(n, 1 << 24)); o.write(b); n -= len(b)
        o.truncate(base + at)
    os.remove(tmp)
    with open(os.path.join(a.out, "recipe.txt"), "w") as f:
        f.writelines(f"{p}  ggufimport src={a.src_path}\n" for p in BLOCKS)
        f.writelines(f"blk.{l}.engram_table.weight  ggufimport src={a.engram_path} first={t[0]}\n" for l, t in tables(g).items())
    print(f"{a.out}: {len(head)} tensors, {(at - hole) / 2**30:.2f} GiB of floats, {hole / 2**30:.1f} GiB of holes")


if __name__ == "__main__":
    main()
