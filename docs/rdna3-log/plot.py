#!/usr/bin/env python3
"""Draw the running record's charts and table from results.jsonl (written by rdna3/xbench.py), in the record's style
(chartstyle.py: this engine in blue, baselines in grey, a light and a dark PNG of each chart).

    .venv/bin/python docs/rdna3-log/plot.py          # -> docs/rdna3-log/img/*.png and docs/rdna3-log/TABLE.md

Runs are grouped by model AND quant (a label such as "llama.cpp v1.1.1" is reused across quants). Per group:
  compare-<model>-<quant>-{light,dark}.png   the featured runs (featured.json), decode and prompt tok/s per prompt
  progress-<model>-<quant>-{light,dark}.png  decode tok/s of every English / code run in record order: are the tunes helping?
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
IMG = HERE / "img"
sys.path.insert(0, str(HERE))
from chartstyle import THEMES, grouped_bars, plt   # noqa: E402

KINDS = {"english": "English", "code": "Code"}


def load():
    return [json.loads(l) for l in (HERE / "results.jsonl").read_text().splitlines() if l.strip()]


def klen(n):
    return f"{n // 1024}K" if n % 1024 == 0 else str(n)


def qslug(q):
    return re.sub(r"[^a-z0-9]+", "", q.lower().replace("ud-", ""))


def is_llama(r):
    return r["engine"].startswith("llama.cpp")


def footnote(rows):
    dates = sorted(r["date"][:10] for r in rows)
    span = dates[0] if dates[0] == dates[-1] else f"{dates[0]} to {dates[-1]}"
    sampled = any(isinstance(r.get("sampling"), dict) for r in rows)   # xbench --temperature: the run's name says so
    temp = "greedy (temperature 0) unless a run's name says otherwise" if sampled else "temperature 0"
    return (f"RX 7900 XTX (gfx1100) · median of each run's repeats · 256 output tokens, {temp}, thinking off · "
            f"{span} · source: docs/rdna3-log/results.jsonl")


def compare(model, quant, rows, featured):
    """The featured runs side by side. featured: [[label, display name], ...]; this engine's runs are the heroes."""
    latest = {}
    for r in rows:
        latest[(r["label"], r["kind"], r["length"])] = r
    feat = [(l, n) for l, n in featured if any(k[0] == l for k in latest)]
    if not feat:
        return
    cells = sorted({(k[1], k[2]) for k in latest if k[0] in dict(feat)}, key=lambda c: (c[0] != "english", c[1]))
    groups = [f"{KINDS.get(k, k)}, {klen(n)} prompt" for k, n in cells]
    panels = []
    for metric, title in (("decode_tps", "Decode (writing the answer), tok/s"), ("prefill_tps", "Prompt processing, tok/s")):
        panels.append((title, [(name, [(latest.get((l, k, n)) or {}).get(metric) for k, n in cells]) for l, name in feat]))
    heroes = [name for l, name in feat if not is_llama(next(r for r in rows if r["label"] == l))]
    grouped_bars(str(IMG / f"compare-{model}-{qslug(quant)}"), f"{model} {quant} on one RX 7900 XTX",
                 "llama.cpp against this engine, same file, same card  ·  higher is better", footnote(rows),
                 groups, panels, hero=heroes[::-1][:2], width=12)


def progress(model, quant, rows):
    """Small multiples, one panel per (kind, length): every run of this model and quant in record order."""
    rows = [r for r in rows if r["kind"] in KINDS]       # concurrent-chat runs (xconc) are in TABLE.md, not here
    runs = list(dict.fromkeys((r["date"], r["label"]) for r in rows))
    cells = sorted({(r["kind"], r["length"]) for r in rows if r.get("decode_tps")}, key=lambda c: (c[0] != "english", c[1]))
    if not runs or not cells:
        return
    by = {(r["date"], r["label"], r["kind"], r["length"]): r for r in rows}
    vmax = max(r["decode_tps"] for r in rows if r.get("decode_tps"))
    stem = IMG / f"progress-{model}-{qslug(quant)}"
    for mode, T in THEMES.items():
        plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": T["bg"], "axes.facecolor": T["bg"],
                             "savefig.facecolor": T["bg"]})
        llama_c = T["greys"][1]
        fig, axes = plt.subplots(len(cells), 1, figsize=(max(10, 0.55 * len(runs) + 3), 1.9 * len(cells) + 2.2),
                                 sharex=True, squeeze=False)
        axes = list(axes[:, 0])
        for ax, (kind, n) in zip(axes, cells):
            for x, (d, lab) in enumerate(runs):
                r = by.get((d, lab, kind, n))
                if not r or not r.get("decode_tps"):
                    continue
                v = r["decode_tps"]
                ax.bar(x, v, width=0.7, color=llama_c if is_llama(r) else T["hero"], linewidth=0)
                ax.text(x, v + vmax * 0.02, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5, color=T["ink2"])
            ax.set_ylim(0, vmax * 1.22)
            ax.yaxis.grid(True, color=T["grid"], lw=0.8)
            ax.set_axisbelow(True)
            for s in ("top", "right", "left"):
                ax.spines[s].set_visible(False)
            ax.spines["bottom"].set_color(T["axis"])
            ax.tick_params(axis="both", colors=T["ink2"], labelsize=8, length=0)
            ax.set_title(f"Decode tok/s, {KINDS.get(kind, kind)}, {klen(n)} prompt", loc="left", fontsize=10,
                         color=T["ink"], fontweight="bold", pad=4)
        axes[-1].set_xticks(range(len(runs)), [lab for _, lab in runs], rotation=40, ha="right", fontsize=7.5,
                            color=T["ink2"])
        fig.subplots_adjust(top=1 - 1.25 / fig.get_figheight(), hspace=0.45, left=0.06, right=0.99)
        top = 1 - 1.25 / fig.get_figheight()
        fig.text(0.01, top + 0.95 / fig.get_figheight(), f"{model} {quant}: every benchmark run, in order",
                 fontsize=14, fontweight="bold", color=T["ink"], va="bottom")
        fig.text(0.01, top + 0.68 / fig.get_figheight(), "Each bar is one run of rdna3/xbench.py  ·  decisions in "
                 "docs/rdna3-log/LOG.md  ·  higher is better", fontsize=9.5, color=T["ink2"], va="bottom")
        hs = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (T["hero"], llama_c)]
        fig.legend(hs, ["this engine", "llama.cpp"], loc="lower right", bbox_to_anchor=(0.99, top + 0.62 / fig.get_figheight()),
                   ncol=2, frameon=False, fontsize=9, labelcolor=T["ink"], handlelength=1.0, handleheight=1.0)
        fig.canvas.draw()   # the footnote goes under the lowest run name, however long the names are
        low = min(t.get_window_extent(fig.canvas.get_renderer()).y0 for t in axes[-1].get_xticklabels()) / fig.bbox.height
        fig.text(0.01, min(-0.07, low - 0.015), footnote(rows), fontsize=8, color=T["ink2"], va="top")
        fig.savefig(f"{stem}-{mode}.png", dpi=150, bbox_inches="tight", pad_inches=0.25)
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
    featured = json.loads((HERE / "featured.json").read_text())
    for key in dict.fromkeys((r["model"], r["quant"]) for r in rows):
        gr = [r for r in rows if (r["model"], r["quant"]) == key]
        compare(*key, gr, featured.get(f"{key[0]} {key[1]}", []))
        progress(*key, gr)
    table(rows)
    print(f"{len(rows)} rows -> {IMG}, {HERE / 'TABLE.md'}")


if __name__ == "__main__":
    main()
