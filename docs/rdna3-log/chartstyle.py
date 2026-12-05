"""The chart style of this project's record (agreed 2026-12-05): this engine in blue, every baseline in grey, values on
the bar ends (this engine's bold), plain-language row and series names, a title + subtitle + footnote, and one PNG per
theme (light and dark) for GitHub's <picture> switch:

    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="img/NAME-dark.png">
      <img src="img/NAME-light.png" alt="...">
    </picture>

    from chartstyle import grouped_bars
    grouped_bars("img/NAME", title, subtitle, footnote, groups=[...],
                 panels=[("Decode, tok/s", [("llama.cpp", [..]), ("rdna3-moe-tuning", [..])])], hero="rdna3-moe-tuning")
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import matplotlib.ticker as mticker   # noqa: E402
import numpy as np   # noqa: E402

THEMES = {
    "light": dict(bg="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2", hero="#257de0",
                  greys=["#c9c9c9", "#9a9a9a", "#7a7a7a", "#5c5c5c"], hero2="#f47230"),
    "dark": dict(bg="#0d1117", ink="#efefef", ink2="#9c9c9c", grid="#262b33", axis="#474747", hero="#338ced",
                 greys=["#4a4f57", "#7d838c", "#959ba4", "#adb2ba"], hero2="#e76624"),
}


def _colors(names, hero, T):
    """Baselines get greys (lightest first, in the order given); `hero` (a name or a list of names) gets the blue, a
    second hero the orange."""
    heroes = [hero] if isinstance(hero, str) else list(hero or [])
    k = len([n for n in names if n not in heroes])
    greys = iter(T["greys"][:k] if k > 1 else T["greys"][1:2])
    out = {}
    for n in names:
        out[n] = (T["hero"] if n == heroes[0] else T["hero2"]) if n in heroes else next(greys)
    return out, heroes


def grouped_bars(out_stem, title, subtitle, footnote, groups, panels, hero, fmt="{:,.0f}", width=11.0, colors=None):
    """Horizontal grouped bars, one panel per measure (never two scales on one axis). panels: [(panel title,
    [(series name, [value per group or None]), ...]), ...]. Writes out_stem-light.png and out_stem-dark.png.
    colors: optional {"light": {name: hex}, "dark": {name: hex}} for named series (e.g. a one-hue ramp for a series
    that steps through a setting); the rest follow the hero / grey rule. fmt may be a callable per panel index."""
    names = [s for s, _ in panels[0][1]]
    for mode, T in THEMES.items():
        plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": T["bg"], "axes.facecolor": T["bg"],
                             "savefig.facecolor": T["bg"]})
        colors_, heroes = _colors(names, hero, T)
        colors_.update((colors or {}).get(mode, {}))
        n = len(names)
        h = min(0.22, 0.8 / n)
        fig, axes = plt.subplots(1, len(panels), figsize=(width, 1.6 + 0.62 * len(groups) * max(1, n / 3)),
                                 gridspec_kw={"wspace": 0.35}, squeeze=False)
        for pi, (ax, (ptitle, data)) in enumerate(zip(axes[0], panels)):
            y0 = np.arange(len(groups))[::-1].astype(float)
            m = max(v for _, vs in data for v in vs if v is not None)
            for i, (name, vals) in enumerate(data):
                ys = y0 + ((n - 1) / 2 - i) * (h + 0.04)
                for y, v in zip(ys, vals):
                    if v is None:
                        continue
                    ax.barh(y, v, height=h, color=colors_[name], linewidth=0)
                    big = name in heroes
                    ax.text(v + m * 0.012, y, (fmt[pi] if isinstance(fmt, (list, tuple)) else fmt).format(v), va="center", ha="left", fontsize=9.5 if big else 8.5,
                            color=T["ink"] if big else T["ink2"], fontweight="bold" if big else "normal")
            ax.set_yticks(y0, groups if pi == 0 else [""] * len(groups))
            ax.set_ylim(-0.6, len(groups) - 0.4)
            ax.set_xlim(0, m * 1.16)
            ax.xaxis.grid(True, color=T["grid"], lw=0.8)
            ax.set_axisbelow(True)
            for s in ("top", "right", "left"):
                ax.spines[s].set_visible(False)
            ax.spines["bottom"].set_color(T["axis"])
            ax.tick_params(axis="y", length=0, labelsize=10, labelcolor=T["ink"])
            ax.tick_params(axis="x", colors=T["ink2"], labelsize=8.5, length=0)
            ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
            ax.set_title(ptitle, loc="left", fontsize=11, color=T["ink"], fontweight="bold", pad=10)
        top = 1 - 1.5 / fig.get_figheight()
        fig.subplots_adjust(top=top, left=0.15, right=0.98)
        fig.text(0.012, top + 1.2 / fig.get_figheight(), title, fontsize=15, fontweight="bold", color=T["ink"], va="bottom")
        fig.text(0.012, top + 0.93 / fig.get_figheight(), subtitle, fontsize=10, color=T["ink2"], va="bottom")
        hs = [plt.Rectangle((0, 0), 1, 1, color=colors_[nm]) for nm in names]
        fig.legend(hs, names, loc="lower left", bbox_to_anchor=(0.005, top + 0.42 / fig.get_figheight()), ncol=min(n, 4),
                   frameon=False, fontsize=9.5, labelcolor=T["ink"], handlelength=1.0, handleheight=1.0, columnspacing=1.6)
        fig.text(0.012, -0.35 / fig.get_figheight(), footnote, fontsize=8, color=T["ink2"])
        fig.savefig(f"{out_stem}-{mode}.png", dpi=170, bbox_inches="tight", pad_inches=0.25)
        plt.close(fig)
