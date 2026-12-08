#!/usr/bin/env python3
"""Build Strata's MTP runtime folder (dense.txt / dense.bin / experts.txt / experts.bin) for Qwen4-35B-A3B from the
MTP block of a llama.cpp / Unsloth GGUF (blk.<n>.* + blk.<n>.nextn.*: Unsloth's MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf, or the
mtp/ file tools/qwen4_strata_gguf.py writes).

    PYTHONPATH=../llama.cpp-v1.1.1/gguf-py .venv/bin/python tools/qwen4_mtp_rt.py \
        --gguf ../data/models/Qwen4-35B-A3B/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf --out ../data/mtp/qwen4-35b/rt-q8_0

The runtime folder uses the Hugging Face names of Flash-Next's MTP layer (tools/mtp_rt.py), in the same storage
types: Q8_0 projections, BF16 hyper-connection / router / gate weights, F32 norms; the 256 routed experts in the
native layout (gate rows, up rows, down rows per expert; types in experts.txt) as tools/mtp_rt_native.py writes them.
Name map (llama.cpp src/models/qwen4exp.cpp, build_mtp):

    nextn.eh_proj [2 n_embd -> n_embd] applied to concat(enorm(e), hnorm(h)) per stream:
        input columns [0, n_embd) = fc_embedding, [n_embd, 2 n_embd) = fc_hidden       (a whole-block split per row)
    nextn.enorm / nextn.hnorm                 -> pre_fc_norm_embedding / pre_fc_norm_hidden (per stream: --mtp-hnorm stream)
    nextn.hc_head_{norm,down,up}              -> hyper_connection_mixer.{hc_norm, input_mix_weight_down, _up}
    hc_{attn,ffn}_down_inject (rows lr | hc) -> {attn,mlp}_hyper_connection.{input_mix_weight_down, block_inject_weight}
    hc_{attn,ffn}_{norm,up}                   -> {attn,mlp}_hyper_connection.{hc_norm, input_mix_weight_up}
    attn_{q,k,v,output}, attn_{q,k}_norm      -> self_attn.{q,k,v,o}_proj, self_attn.{q,k}_norm
    indexer.{q,k}_proj (rows q | k)           -> self_attn.indexer.index_qk_proj; indexer.{q,k}_norm -> {q,k}_layernorm
    ffn_gate_inp / ffn_gate_inp_shexp         -> mlp.gate / mlp.shared_expert_gate
    ffn_{gate,up,down}_shexp                  -> mlp.shared_expert.{gate,up,down}_proj
Q8_0 sources are copied byte for byte; other quantized sources are dequantized and re-quantized to Q8_0 (or BF16).
"""
import argparse
import pathlib
import shutil

import numpy as np
import gguf
from gguf import quants

Q = gguf.GGMLQuantizationType


def values(t):
    """float32 values, numpy shape (rows, cols) for a 2-D tensor (cols = ne0)."""
    if t.tensor_type in (Q.F32, Q.F16):
        return np.asarray(t.data, dtype=np.float32).reshape(-1, int(t.shape[0]))
    if t.tensor_type == Q.BF16:
        u = np.asarray(t.data).view(np.uint16).astype(np.uint32) << 16
        return u.view(np.float32).reshape(-1, int(t.shape[0]))
    return quants.dequantize(np.asarray(t.data), t.tensor_type).reshape(-1, int(t.shape[0]))


def as_kind(t, kind, rows=None, cols=None):
    """bytes of `t` (optionally a (row slice, col slice)) in Strata's storage kind: q8_0 / bf16 / f32."""
    rows = rows or slice(None)
    cols = cols or slice(None)
    if kind == "q8_0" and t.tensor_type == Q.Q8_0:
        raw = np.asarray(t.data)                         # (n_rows, n_blocks * 34)
        c0 = 0 if cols.start is None else cols.start
        c1 = int(t.shape[0]) if cols.stop is None else cols.stop
        assert c0 % 32 == 0 and c1 % 32 == 0
        return np.ascontiguousarray(raw[rows, c0 // 32 * 34: c1 // 32 * 34]).tobytes()
    v = np.ascontiguousarray(values(t)[rows, cols])
    if kind == "q8_0":
        return quants.quantize(v, Q.Q8_0).tobytes()
    if kind == "bf16":
        return quants.quantize(v, Q.BF16).tobytes()
    return v.astype(np.float32).tobytes()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--draft-vocab", help="a draft vocabulary .bin to copy in (the tokenizer is Flash-Next's)")
    a = ap.parse_args()
    r = gguf.GGUFReader(a.gguf)
    T = {t.name: t for t in r.tensors}
    blk = sorted({int(n.split(".")[1]) for n in T if n.startswith("blk.") and ".nextn." in n})
    assert len(blk) == 1, f"expected one MTP block, found {blk}"
    L = f"blk.{blk[0]}."
    n_embd = int(T[L + "nextn.enorm.weight"].shape[0])
    lr = int(T[L + "hc_attn_up.weight"].shape[0])
    print(f"MTP block {blk[0]}: n_embd {n_embd}, hc_lr {lr}")

    plan = [   # (Strata name, kind, source tensor, rows, cols)
        ("fc_embedding.weight", "q8_0", "nextn.eh_proj.weight", None, slice(0, n_embd)),
        ("fc_hidden.weight", "q8_0", "nextn.eh_proj.weight", None, slice(n_embd, 2 * n_embd)),
        ("hyper_connection_mixer.hc_norm.weight", "f32", "nextn.hc_head_norm.weight", None, None),
        ("hyper_connection_mixer.input_mix_weight_down.weight", "bf16", "nextn.hc_head_down.weight", None, None),
        ("hyper_connection_mixer.input_mix_weight_up.weight", "bf16", "nextn.hc_head_up.weight", None, None),
        ("attn_hyper_connection.block_inject_weight.weight", "bf16", "hc_attn_down_inject.weight", slice(lr, None), None),
        ("attn_hyper_connection.hc_norm.weight", "f32", "hc_attn_norm.weight", None, None),
        ("attn_hyper_connection.input_mix_weight_down.weight", "bf16", "hc_attn_down_inject.weight", slice(0, lr), None),
        ("attn_hyper_connection.input_mix_weight_up.weight", "bf16", "hc_attn_up.weight", None, None),
        ("mlp.gate.weight", "bf16", "ffn_gate_inp.weight", None, None),
        ("mlp.shared_expert.down_proj.weight", "q8_0", "ffn_down_shexp.weight", None, None),
        ("mlp.shared_expert.gate_proj.weight", "q8_0", "ffn_gate_shexp.weight", None, None),
        ("mlp.shared_expert.up_proj.weight", "q8_0", "ffn_up_shexp.weight", None, None),
        ("mlp.shared_expert_gate.weight", "bf16", "ffn_gate_inp_shexp.weight", None, None),
        ("mlp_hyper_connection.block_inject_weight.weight", "bf16", "hc_ffn_down_inject.weight", slice(lr, None), None),
        ("mlp_hyper_connection.hc_norm.weight", "f32", "hc_ffn_norm.weight", None, None),
        ("mlp_hyper_connection.input_mix_weight_down.weight", "bf16", "hc_ffn_down_inject.weight", slice(0, lr), None),
        ("mlp_hyper_connection.input_mix_weight_up.weight", "bf16", "hc_ffn_up.weight", None, None),
        ("self_attn.indexer.index_qk_proj.weight", "q8_0", None, None, None),   # q rows then k rows (below)
        ("self_attn.indexer.k_layernorm.weight", "f32", "indexer.k_norm.weight", None, None),
        ("self_attn.indexer.q_layernorm.weight", "f32", "indexer.q_norm.weight", None, None),
        ("self_attn.k_norm.weight", "f32", "attn_k_norm.weight", None, None),
        ("self_attn.k_proj.weight", "q8_0", "attn_k.weight", None, None),
        ("self_attn.o_proj.weight", "q8_0", "attn_output.weight", None, None),
        ("self_attn.q_norm.weight", "f32", "attn_q_norm.weight", None, None),
        ("self_attn.q_proj.weight", "q8_0", "attn_q.weight", None, None),
        ("self_attn.v_proj.weight", "q8_0", "attn_v.weight", None, None),
        ("pre_fc_norm_embedding.weight", "f32", "nextn.enorm.weight", None, None),
        ("pre_fc_norm_hidden.weight", "f32", "nextn.hnorm.weight", None, None),
    ]
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lines, blob, off = [], bytearray(), 0
    for name, kind, src, rows, cols in plan:
        if src is None:   # index_qk_proj: the indexer's query rows then its key row(s), one projection
            tq, tk = T[L + "indexer.q_proj.weight"], T[L + "indexer.k_proj.weight"]
            data = np.concatenate([values(tq), values(tk)], axis=0)
            b = quants.quantize(np.ascontiguousarray(data), Q.Q8_0).tobytes()
            n_rows, n_cols = data.shape
        else:
            t = T[L + src]
            b = as_kind(t, kind, rows, cols)
            n_cols = int(t.shape[0]) if cols is None else cols.stop - cols.start
            n_rows = (int(np.prod([int(x) for x in t.shape[1:]])) if len(t.shape) > 1 else 1)
            if rows is not None:
                n_rows = len(range(*rows.indices(n_rows)))
        lines.append(f"{name} {kind} {n_rows} {n_cols} {off} {len(b)}")
        blob += b
        off += len(b)
    (out / "dense.bin").write_bytes(bytes(blob))
    (out / "dense.txt").write_text("\n".join(lines) + "\n")

    # routed experts: per expert its gate rows, up rows, down rows, in the GGUF's own encodings (native layout)
    g, u, d = (T[L + f"ffn_{x}_exps.weight"] for x in ("gate", "up", "down"))
    assert g.tensor_type == u.tensor_type, "gate and up differ in type"
    G, U, D = (np.asarray(x.data) for x in (g, u, d))   # (n_expert, rows, row bytes)
    with open(out / "experts.bin", "wb") as f:
        for e in range(G.shape[0]):
            f.write(np.ascontiguousarray(G[e]).tobytes())
            f.write(np.ascontiguousarray(U[e]).tobytes())
            f.write(np.ascontiguousarray(D[e]).tobytes())
    (out / "experts.txt").write_text(f"{int(g.tensor_type)} {int(d.tensor_type)}\n")
    if a.draft_vocab:
        shutil.copyfile(a.draft_vocab, out / "draft_vocab.bin")
    print(f"dense.bin {off} B ({len(lines)} tensors), experts.bin {(out / 'experts.bin').stat().st_size} B "
          f"({G.shape[0]} experts, types {int(g.tensor_type)} / {int(d.tensor_type)}) -> {out}")


if __name__ == "__main__":
    main()
