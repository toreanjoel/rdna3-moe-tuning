#!/usr/bin/env python3
"""Start the OpenAI-compatible server with one of the six RDNA3 setups the README measured (rdna3/configs/).

    .venv/bin/python rdna3/run.py iq4-2gpu --data ../Strata-data                # serve on 127.0.0.1:8080
    .venv/bin/python rdna3/run.py iq3-1gpu --data ../Strata-data --gpus 1       # HIP device 1
    .venv/bin/python rdna3/run.py q4-2gpu --data ../Strata-data --print-config  # the filled-in config only

--data is setup.py's data folder (models/, packs/, mtp/).  The engine is the one `./setup.sh --build` compiled
(engine/strata, engine/strata-vision; ROCm's library folders come from its engine/BUILD.json).  See rdna3/README.md.
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SETUPS = sorted(p.stem for p in (Path(__file__).resolve().parent / "configs").glob("*.json"))
PACKS = {"iq3xxs": ("iq3_xxs", "IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"),
         "iq3": ("iq3_s", "IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf"),   # setup.py's folder names
         "iq4": ("unsloth-ud-iq4_xs", "unsloth-UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf"),
         "q4": ("unsloth-ud-q4_k_xl", "unsloth-UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf"),
         # Qwen4-35B-A3B (engine/strata-qwen4-35b): the Unsloth GGUF rewritten by tools/qwen4_strata_gguf.py, its pack by
         # tools/iq_pack.py --compat-bf16 (no experts.bin: every expert is resident, read from the GGUF); README "Qwen4-35B-A3B"
         "qwen4": ("qwen4-35b-iq4xs", "Qwen4-35B-A3B/UD-IQ4_XS-strata/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"),
         # UD-Q5_K_M (27 GB of weights: not every expert fits in VRAM; the cache holds the hot ones, the CPU the rest)
         "qwen4q5": ("qwen4-35b-q5km", "Qwen4-35B-A3B/UD-Q5_K_M-strata/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf")}


def fill(value, subst):
    if isinstance(value, str):
        for key, new in subst.items():
            value = value.replace(key, new)
        return value
    if isinstance(value, list):
        return [fill(v, subst) for v in value]
    if isinstance(value, dict):
        return {k: fill(v, subst) for k, v in value.items()}
    return value


def config(setup, data, gpus=None, vision=True):
    """The filled-in server config of one setup; exits with what is missing."""
    data = Path(data).resolve()
    cfg = json.loads((ROOT / "rdna3" / "configs" / f"{setup}.json").read_text())
    cfg = fill(cfg, {"@STRATA@": str(ROOT), "@DATA@": str(data)})
    # local patch (strata-rdna3.sh): STRATA_X_ENV="K=V ..." sets env; STRATA_X_ARGS="--flag v --switch" sets args
    import shlex
    for kv in shlex.split(os.environ.get("STRATA_X_ENV", "")):
        k, _, v = kv.partition("="); cfg["env"][k] = v
    xa = shlex.split(os.environ.get("STRATA_X_ARGS", "")); i = 0
    while i < len(xa):
        f = xa[i]; v = xa[i + 1] if i + 1 < len(xa) and not xa[i + 1].startswith("--") else None
        if f in cfg["args"]:
            j = cfg["args"].index(f)
            if v is not None and j + 1 < len(cfg["args"]) and not cfg["args"][j + 1].startswith("--"): cfg["args"][j + 1] = v
            elif v is not None: cfg["args"].insert(j + 1, v)
        else:
            cfg["args"] += [f] + ([v] if v is not None else [])
        i += 2 if v is not None else 1
    # DFlash2 (the Qwen4 IQ4_XS default): without its pack the MTP drafts, at the settings measured best for it
    fb = cfg.pop("draft_fallback", None)
    cfg.pop("_draft_fallback", None)
    a = cfg["args"]
    if "--draft-model" in a and a[a.index("--draft") + 1] == "dflash2" and not Path(a[a.index("--draft-model") + 1]).is_file():
        print(f"note: no DFlash2 pack at {a[a.index('--draft-model') + 1]}: the MTP drafts instead (to make it: "
              "tools/dflash2_pack.py, docs/rdna3-log/DFLASH.md)", file=sys.stderr)
        for f in ("--draft", "--draft-model", "--draft-cap"):
            if f in a:
                i = a.index(f)
                del a[i:i + 2]
        for f, v in (fb or {}).items():
            if f in a:
                a[a.index(f) + 1] = v
    count = int(setup.split("-")[1][0])
    cfg["gpu"] = [int(x) for x in gpus.split(",")] if gpus else list(range(count))
    if len(cfg["gpu"]) != count:
        sys.exit(f"{setup} needs {count} GPU(s); --gpus gave {cfg['gpu']}")
    build = ROOT / "engine" / "BUILD.json"
    if not build.is_file() or json.loads(build.read_text()).get("backend") != "hip":
        sys.exit("no HIP engine: run ./setup.sh --build first (rdna3/README.md, step 3)")
    cfg["lib_dirs"] = json.loads(build.read_text()).get("lib_dirs", [])
    if not vision:
        cfg.pop("vision", None)
        cfg["args"] = [a for a in cfg["args"] if a != "--vision"]
    pack = data / "packs" / PACKS[setup.split("-")[0]][0]
    shard = data / "models" / PACKS[setup.split("-")[0]][1]
    # the MTP head the config's --mtp names (Flash-Next: data/mtp/rt*, Qwen4-35B-A3B: data/mtp/qwen4-35b/rt-q8_0)
    mtp = Path(cfg["args"][cfg["args"].index("--mtp") + 1]) if "--mtp" in cfg["args"] else data / "mtp" / "rt"
    need = {"engine": Path(cfg["exe"]), "GGUF shard 1": shard, "pack index": pack / "index.txt",
            "tokenizer": Path(cfg["tokenizer"]) / "vocab.json", "MTP head": mtp / "experts.bin"}
    if vision:
        need |= {"vision encoder": Path(cfg["vision"]["exe"]), "mmproj": Path(cfg["vision"]["mmproj"])}
    missing = [f"{what}: {path}" for what, path in need.items() if not path.is_file()]
    if missing:
        sys.exit("missing (rdna3/README.md, step 4):\n  " + "\n  ".join(missing))
    if cfg.pop("experts_bin", True) and not (pack / "experts.bin").is_file():
        # the measured setups read the experts from one prepacked file (rdna3/README.md, step 5)
        sys.exit(f"{pack / 'experts.bin'} is missing; write it once with\n"
                 f"  STRATA_GGUF_PY={ROOT / 'third_party/llama.cpp/gguf-py'} .venv/bin/python tools/iq_pack.py "
                 f"--gguf {shard} --out {pack}" + (" --compat-bf16" if "unsloth" in pack.name else "") + " --experts-bin")
    return cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("setup", choices=SETUPS)
    ap.add_argument("--data", required=True, help="setup.py's data folder (models/, packs/, mtp/)")
    ap.add_argument("--gpus", help="HIP device numbers, first = layers 0-23 (default 0 or 0,1; the README used 1 and 1,0)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--no-vision", action="store_true", help="no image encoder (saves its RAM and start time)")
    ap.add_argument("--log", help="engine log file")
    ap.add_argument("--print-config", action="store_true")
    a = ap.parse_args()
    cfg = config(a.setup, a.data, a.gpus, not a.no_vision)
    if a.log:
        cfg["log"] = str(Path(a.log).resolve())
    if a.print_config:
        print(json.dumps(cfg, indent=1))
        return 0
    path = ROOT / "rdna3" / "state" / f"{a.setup}-{a.port}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(cfg, indent=1) + "\n")
    os.chdir(ROOT)
    argv = [sys.executable, str(ROOT / "serve" / "server.py"), "--engine", "strata", "--config", str(path),
            "--host", a.host, "--port", str(a.port)]
    os.execv(sys.executable, argv)


if __name__ == "__main__":
    sys.exit(main())
