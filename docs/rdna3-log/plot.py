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
    labels = [l for l in colors if any(k[0] == l for k in latest)]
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
    fig.legend(handles, labels, loc="upper center", ncol=min(4, len(labels)), frameon=False,
               bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(f"{model}: latest result per engine / config", x=0.01, ha="left", y=1.04, fontweight="bold")
    fig.text(0.01, -0.02, "RX 7900 XTX (gfx1100). Median of repeats; 256 output tokens, temperature 0, thinking off; "
             "the three secret codes must be returned. Source: docs/rdna3-log/results.jsonl", color=MUTED, fontsize=8)
    fig.tight_layout()
    fig.savefig(IMG / f"compare-{model}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def progress(model, rows, colors):
    series = defaultdict(list)
    for i, r in enumerate(rows):
        if r.get("decode_tps"):
            series[(r["label"], r["kind"], r["length"])].append((i, r))
    if not series:
        return
    order = list(dict.fromkeys(r["date"] + " " + r["label"] for r in rows))   # one x step per run
    fig, ax = plt.subplots(figsize=(12, 4.8))
    styles = {}
    for (label, kind, n), pts in sorted(series.items()):
        style = "-" if kind == "english" else "--"
        xs = [order.index(r["date"] + " " + r["label"]) for _, r in pts]
        ys = [r["decode_tps"] for _, r in pts]
        ax.plot(xs, ys, style, color=colors[label], linewidth=2, marker="o", markersize=6,
                markeredgecolor=SURF, markeredgewidth=2)
        ax.annotate(f"{label} {kind} {klen(n)}: {ys[-1]:.0f}", (xs[-1], ys[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8, color=INK2)
        styles[label] = colors[label]
    ax.set_xticks(range(len(order)), [o[5:16].replace("T", " ") + "\n" + o.split(" ", 1)[1] for o in order],
                  fontsize=7, rotation=0)
    ax.set_xlim(-0.3, len(order) - 0.3 + max(1.5, len(order) * 0.35))
    ax.set_ylim(0, None)
    ax.set_ylabel("decode tok/s")
    ax.set_title(f"{model}: decode over time (solid = English prose, dashed = Python code)")
    fig.text(0.01, -0.02, "Each x step is one benchmark run (date, label). Source: docs/rdna3-log/results.jsonl",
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
