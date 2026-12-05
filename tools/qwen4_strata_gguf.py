#!/usr/bin/env python3
"""Rewrite an Unsloth/llama.cpp Qwen4-35B-A3B GGUF (qwen4exp, merged tensors) into the tensor layout Strata reads.

    PYTHONPATH=../llama.cpp-v1.1.1/gguf-py .venv/bin/python tools/qwen4_strata_gguf.py \
        --src ../data/models/Qwen4-35B-A3B/UD-IQ4_XS --out ../data/models/Qwen4-35B-A3B/UD-IQ4_XS-strata

Qwen4-35B-A3B is the same architecture as Qwen3.8-Flash-Next (llama.cpp: qwen4exp), but llama.cpp >= v1.1.1 and
Unsloth's GGUFs store three pairs of tensors MERGED, and keep the MTP block inside the trunk file.  llama.cpp's
loader (src/models/qwen4exp.cpp, create_merged) defines each merged tensor as the first tensor's output rows
followed by the second's, so splitting is a byte-exact row slice (quant blocks run along ne0, the input axis):

    blk.N.hc_attn_down_inject  [hc_dim, hc_lr + hc]       -> hc_attn_down [hc_dim, hc_lr] + hc_attn_inject [hc_dim, hc]
    blk.N.hc_ffn_down_inject   [hc_dim, hc_lr + hc]       -> hc_ffn_down + hc_ffn_inject
    blk.N.attn_qkv_gate        [n_embd, conv_ch + v_dim]  -> attn_qkv [n_embd, conv_ch] + attn_gate [n_embd, v_dim]
    blk.N.ssm_beta_alpha       [n_embd, 2 * v_heads]      -> ssm_beta [n_embd, v_heads] + ssm_alpha [n_embd, v_heads]

The in-file MTP block (blk.<n_trunk>.*, `nextn_predict_layers` = 1) is moved to <out>/mtp/ as its own GGUF, and
the trunk's block_count / per-layer arrays drop that entry, which is the shape Strata's qwen4exp path expects
(Flash-Next ships its MTP head separately).  Every other tensor is copied unchanged.  The second shard (the
n-gram / PLE table) is not rewritten: it is symlinked next to the new first shard, and split.tensors.count is
updated so the pair still validates.  Then build the pack as usual with tools/iq_pack.py --compat-bf16 (the
engine reads the hyper-connection, router and SSM gate projections as BF16; this GGUF stores them quantized/F32).
"""
import argparse
import json
import os
import pathlib
import sys

import numpy as np
import gguf

MERGED = {   # merged suffix -> (first, second, rows of first as a function of the geometry)
    "hc_attn_down_inject.weight": ("hc_attn_down.weight", "hc_attn_inject.weight", lambda g: g["hc_lr"]),
    "hc_ffn_down_inject.weight": ("hc_ffn_down.weight", "hc_ffn_inject.weight", lambda g: g["hc_lr"]),
    "attn_qkv_gate.weight": ("attn_qkv.weight", "attn_gate.weight", lambda g: g["conv_ch"]),
    "ssm_beta_alpha.weight": ("ssm_beta.weight", "ssm_alpha.weight", lambda g: g["v_heads"]),
}


def field_value(reader, key):
    f = reader.fields.get(key)
    return None if f is None else f.contents()


def copy_fields(reader, writer, override, drop):
    for field in reader.fields.values():
        name = field.name
        if name == gguf.Keys.General.ARCHITECTURE or name.startswith("GGUF.") or name in drop:
            continue
        vtype = field.types[0]
        sub = field.types[-1] if vtype == gguf.GGUFValueType.ARRAY else None
        value = override.get(name, field.contents())
        writer.add_key_value(name, value, vtype, sub_type=sub)


def split_rows(t, n_first):
    """t.data: rows along axis -2 (numpy order reverses ggml's ne).  Returns two (shape, array) slices."""
    d = t.data
    a, b = d[..., :n_first, :], d[..., n_first:, :]
    return np.ascontiguousarray(a), np.ascontiguousarray(b)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="folder with the two Unsloth shards")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gdn-q8", action="store_true",
                    help="store attn_qkv / attn_gate as Q8_0 (dequantize + Q8_0; a finer grid than the source's Q5_K): the "
                         "form STRATA_MEGAKERNEL's fused GDN chain reads (verify.cpp use_mk); +9.4 MB a GDN layer")
    a = ap.parse_args()
    src, out = pathlib.Path(a.src), pathlib.Path(a.out)
    shards = sorted(src.glob("*-0000?-of-0000?.gguf"))
    if len(shards) != 2:
        sys.exit(f"expected 2 shards in {src}, found {[s.name for s in shards]}")
    s1, s2 = shards
    out.mkdir(parents=True, exist_ok=True)
    (out / "mtp").mkdir(exist_ok=True)

    r = gguf.GGUFReader(s1)
    r2 = gguf.GGUFReader(s2)
    arch = field_value(r, "general.architecture")
    if arch != "qwen4exp":
        sys.exit(f"{s1.name}: architecture {arch!r}, expected 'qwen4exp'")
    P = arch + "."
    n_blocks = int(field_value(r, P + "block_count"))
    n_mtp = int(field_value(r, P + "nextn_predict_layers") or 0)
    n_trunk = n_blocks - n_mtp
    k_heads = int(field_value(r, P + "ssm.group_count"))
    d_state = int(field_value(r, P + "ssm.state_size"))
    v_heads = int(field_value(r, P + "ssm.time_step_rank"))
    geo = {"hc_lr": int(field_value(r, P + "hyper_connection.low_rank")),
           "v_heads": v_heads, "conv_ch": 2 * k_heads * d_state + v_heads * d_state}
    print(f"{s1.name}: {n_blocks} blocks = {n_trunk} trunk + {n_mtp} MTP; geometry {geo}")

    trunk, mtp, log = [], [], []
    for t in r.tensors:
        name = t.name
        layer = int(name.split(".")[1]) if name.startswith("blk.") else None
        dst = mtp if layer is not None and layer >= n_trunk else trunk
        suffix = name.split(".", 2)[2] if layer is not None else name
        if suffix in MERGED:
            first, second, rows = MERGED[suffix]
            n_first = rows(geo)
            ne1 = int(t.shape[1])
            if not 0 < n_first < ne1:
                sys.exit(f"{name}: shape {list(t.shape)} cannot hold {n_first} rows of {first}")
            da, db = split_rows(t, n_first)
            base = f"blk.{layer}."
            qt = t.tensor_type
            if a.gdn_q8 and suffix == "attn_qkv_gate.weight" and qt != gguf.GGMLQuantizationType.Q8_0:
                from gguf import quants
                Q8 = gguf.GGMLQuantizationType.Q8_0
                da = quants.quantize(quants.dequantize(da, qt), Q8)
                db = quants.quantize(quants.dequantize(db, qt), Q8)
                qt = Q8
            dst.append((base + first, da, qt))
            dst.append((base + second, db, qt))
            log.append({"from": name, "type": t.tensor_type.name, "to": [base + first, base + second],
                        "rows": [n_first, ne1 - n_first]})
        else:
            dst.append((name, t.data, t.tensor_type))

    # --- trunk: drop the MTP entry from the per-layer metadata
    override, drop = {}, {P + "nextn_predict_layers"}
    override[P + "block_count"] = n_trunk
    for key in (P + "attention.compress_ratios", P + "attention.recurrent_layers"):
        v = field_value(r, key)
        if v is not None:
            override[key] = list(v)[:n_trunk]
    n_s2 = len(r2.tensors)
    if field_value(r, "split.tensors.count") is not None:
        override["split.tensors.count"] = len(trunk) + n_s2

    o1 = out / s1.name
    w = gguf.GGUFWriter(o1, arch, endianess=r.endianess)
    copy_fields(r, w, override, drop)
    total = 0
    for name, data, qt in trunk:
        w.add_tensor_info(name, data.shape, data.dtype, data.nbytes, qt)
        total += data.nbytes
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    done = 0
    for i, (name, data, qt) in enumerate(trunk):
        w.write_tensor_data(data, tensor_endianess=r.endianess)
        done += data.nbytes
        if i % 100 == 0:
            print(f"  trunk {done / 1e9:6.2f} / {total / 1e9:.2f} GB", flush=True)
    w.close()

    # --- the second shard's tensors are unchanged; every shard must declare the pair's tensor count (Strata's
    # GgufModel::validate_split, iq_pack.check_split), so shard 2 is copied and that one integer patched in place
    # (a fixed-width value: the header keeps its size, the tensor data its offsets)
    dst2 = out / s2.name
    if dst2.is_symlink() or dst2.exists():
        dst2.unlink()
    new_count = len(trunk) + n_s2
    if field_value(r2, "split.tensors.count") is not None and int(field_value(r2, "split.tensors.count")) != new_count:
        import shutil
        print(f"copying {s2.name} ({s2.stat().st_size / 1e9:.1f} GB) to patch split.tensors.count -> {new_count}", flush=True)
        shutil.copyfile(s2, dst2)
        rw = gguf.GGUFReader(dst2, "r+")
        f = rw.fields["split.tensors.count"]
        f.parts[f.data[0]][0] = new_count
        del rw
        check = gguf.GGUFReader(dst2)
        assert int(field_value(check, "split.tensors.count")) == new_count and len(check.tensors) == n_s2
    else:
        dst2.symlink_to(os.path.relpath(s2.resolve(), out))

    # --- MTP block: its own single-file GGUF, the trunk's metadata with block_count = n_trunk + n_mtp
    om = out / "mtp" / f"mtp-{s1.name.split('-0000')[0]}.gguf"
    wm = gguf.GGUFWriter(om, arch, endianess=r.endianess)
    copy_fields(r, wm, {"split.count": 1, "split.no": 0, "split.tensors.count": len(mtp)}, set())
    for name, data, qt in mtp:
        wm.add_tensor_info(name, data.shape, data.dtype, data.nbytes, qt)
    wm.write_header_to_file()
    wm.write_kv_data_to_file()
    wm.write_ti_data_to_file()
    for name, data, qt in mtp:
        wm.write_tensor_data(data, tensor_endianess=r.endianess)
    wm.close()

    (out / "strata-convert.json").write_text(json.dumps({
        "tool": "tools/qwen4_strata_gguf.py", "source": [s1.name, s2.name], "trunk_blocks": n_trunk,
        "mtp_blocks": n_mtp, "trunk_tensors": len(trunk), "mtp_tensors": len(mtp), "geometry": geo,
        "splits": log}, indent=1))
    print(f"wrote {o1} ({len(trunk)} tensors), {om} ({len(mtp)} tensors), {len(log)} splits")


if __name__ == "__main__":
    main()
