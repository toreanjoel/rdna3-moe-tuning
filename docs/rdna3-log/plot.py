#!/usr/bin/env python3
"""Draw the running record's charts and table from results.jsonl (written by rdna3/xbench.py).

    .venv/bin/python docs/rdna3-log/plot.py          # -> docs/rdna3-log/img/*.png and docs/rdna3-log/TABLE.md

Charts, per model:
  compare-<model>.png   latest decode and prefill tok/s of every run label (engine/config), per length and kind
  progress-<model>.png  decode tok/s of every run over time, one line per kind and length: are the tunes helping?
"""
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

HERE = Path(__file__).resolve().parent
IMG = HERE / "img"
SURF, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]   # fixed order
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.titlelocation": "left",
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlepad": 10,
})


def load():
    rows = []
    for line in (HERE / "results.jsonl").read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def klen(n):
    return f"{n // 1024}K" if n % 1024 == 0 else str(n)


def color_of(labels):
    """Colour follows the label (first-seen order over the whole record), never its rank in one chart."""
    return {lab: SERIES[i % len(SERIES)] for i, lab in enumerate(labels)}


def compare(model, rows, colors):
    latest = {}
    for r in rows:   # later lines win: the latest measurement of each (label, kind, length)
        latest[(r["label"], r["kind"], r["length"])] = r
    feat = json.loads((HERE / "featured.json").read_text()).get(model) if (HERE / "featured.json").is_file() else None
    labels = [l for l in (feat or colors) if any(k[0] == l for k in latest)]
    colors = {l: (engine_color(next(r for r in rows if r["label"] == l)) if len(labels) <= 2 else SERIES[i])
              for i, l in enumerate(labels)}   # fixed order of the featured list, never cycled
    cells = sorted({(k[1], k[2]) for k in latest}, key=lambda c: (c[0], c[1]))
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.5 * len(cells) * len(labels) + 2.2))
    for ax, metric, title in ((axes[0], "decode_tps", "Decode, tok/s (higher is better)"),
                              (axes[1], "prefill_tps", "Prefill, tok/s (higher is better)")):
        y, ticks, ticklabels, vmax = 0.0, [], [], 1.0
        for kind, n in cells:
            group = [(l, latest.get((l, kind, n))) for l in labels]
            top = y
            for l, r in group:
                v = (r or {}).get(metric) or 0
                vmax = max(vmax, v)
                ax.barh(y, v, height=0.8, color=colors[l], edgecolor=SURF, linewidth=2)
                if r:
                    ax.text(v, y, f" {v:,.0f}", va="center", fontsize=8.5, color=INK2)
                y += 1
            ticks.append((top + y - 1) / 2)
            ticklabels.append(f"{kind}\n{klen(n)}")
            y += 0.8
        ax.set_yticks(ticks, ticklabels)
        ax.invert_yaxis()
        ax.set_xlim(0, vmax * 1.18)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
        ax.set_title(title)
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[l]) for l in labels]
    fig.suptitle(f"{model}: llama.cpp against this engine (latest run of each)", x=0.01, ha="left", y=1.08,
                 fontweight="bold")
    fig.legend(handles, labels, loc="lower left", ncol=min(4, len(labels)), frameon=False,
               bbox_to_anchor=(0.01, 0.98))
    fig.text(0.01, -0.02, "RX 7900 XTX (gfx1100). Median of repeats; 256 output tokens, temperature 0, thinking off; "
             "the three secret codes must be returned. Source: docs/rdna3-log/results.jsonl", color=MUTED, fontsize=8)
    fig.tight_layout()
    fig.savefig(IMG / f"compare-{model}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


ENGINE_COLORS = {"llama.cpp": SERIES[1], "strata": SERIES[0]}   # colour follows the engine, not the run


def engine_color(r):
    return ENGINE_COLORS["llama.cpp"] if r["engine"].startswith("llama.cpp") else ENGINE_COLORS["strata"]


def progress(model, rows, colors):
    """Small multiples, one panel per (kind, length): every run of this model in order, as bars."""
    runs = list(dict.fromkeys((r["date"], r["label"]) for r in rows))   # one x step per run, in record order
    cells = sorted({(r["kind"], r["length"]) for r in rows if r.get("decode_tps")})
    if not runs or not cells:
        return
    by = {(r["date"], r["label"], r["kind"], r["length"]): r for r in rows}
    fig, axes = plt.subplots(len(cells), 1, figsize=(max(9, 0.62 * len(runs) + 3), 2.3 * len(cells) + 1.6), sharex=True)
    axes = [axes] if len(cells) == 1 else list(axes)
    vmax = max(r["decode_tps"] for r in rows if r.get("decode_tps"))
    for ax, (kind, n) in zip(axes, cells):
        for x, (d, lab) in enumerate(runs):
            r = by.get((d, lab, kind, n))
            if not r or not r.get("decode_tps"):
                continue
            v = r["decode_tps"]
            ax.bar(x, v, width=0.72, color=engine_color(r), edgecolor=SURF, linewidth=2)
            ax.text(x, v + vmax * 0.02, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5, color=INK2)
        ax.set_ylim(0, vmax * 1.2)
        ax.set_ylabel("tok/s", fontsize=8)
        ax.set_title(f"decode, {'English prose' if kind == 'english' else 'Python code'}, {klen(n)} prompt",
                     fontsize=10, pad=4)
        ax.grid(axis="x", visible=False)
    axes[-1].set_xticks(range(len(runs)), [lab for _, lab in runs], rotation=40, ha="right", fontsize=7.5)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ENGINE_COLORS.values()]
    fig.legend(handles, ["llama.cpp", "Strata RDNA3 fork"], loc="upper right", ncol=2, frameon=False,
               bbox_to_anchor=(0.99, 1.0))
    fig.suptitle(f"{model}: every benchmark run, in order (higher is better)", x=0.01, ha="left", y=0.995,
                 fontweight="bold")
    fig.text(0.01, -0.01, "Median of the run's repeats; 256 output tokens, temperature 0, thinking off. Each bar is "
             "one run of rdna3/xbench.py; decisions in docs/rdna3-log/LOG.md. Source: docs/rdna3-log/results.jsonl",
             color=MUTED, fontsize=8)
    fig.tight_layout()
    fig.savefig(IMG / f"progress-{model}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def table(rows):
    out = ["# Running record (generated by docs/rdna3-log/plot.py; do not edit)", "",
           "| date | commit | model | engine / label | quant | setup | kind | length | prefill tok/s | decode tok/s "
           "| draft accept | codes | note |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda v, p=1: "" if v is None else f"{v:,.{p}f}"
    for r in rows:
        out.append(f"| {r['date'][:16]} | `{r['commit']}` | {r['model']} | {r['label']} | {r['quant']} | {r['setup']} | "
                   f"{r['kind']} | {klen(r['length'])} | {f(r.get('prefill_tps'))} | {f(r.get('decode_tps'))} | "
                   f"{f(r.get('accept'), 2)} | {r['retrieval']:.0%} | {r.get('note', '')} |")
    (HERE / "TABLE.md").write_text("\n".join(out) + "\n")


def main():
    IMG.mkdir(exist_ok=True)
    rows = load()
    colors = color_of(list(dict.fromkeys(r["label"] for r in rows)))
    for model in dict.fromkeys(r["model"] for r in rows):
        mr = [r for r in rows if r["model"] == model]
        compare(model, mr, colors)
        progress(model, mr, colors)
    table(rows)
    print(f"{len(rows)} rows -> {IMG}, {HERE / 'TABLE.md'}")


if __name__ == "__main__":
    main()
