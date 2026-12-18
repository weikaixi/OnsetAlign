from pathlib import Path
import numpy as np, pandas as pd
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt, ticker as mt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

R = Path(__file__).resolve().parent
T = R / "paper"
F = T / "figures"
F.mkdir(exist_ok=True, parents=True)
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#191919",
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9.2,
        "axes.titlepad": 6,
        "lines.linewidth": 1.15,
        "hatch.linewidth": 0.55,
        "mathtext.fontset": "dejavusans",
    }
)
red = "#C64244"
blue = "#33829D"
green = "#4C9878"
gold = "#D9953F"
purple = "#8863AB"
grey = "#737A81"
black = "#191919"
S = "test"
D = "dublin"
H = "hague"
M = "OnsetAlign"
X = "concat"
keys = [M, X, "spo", "eeg", "lr", "rf", "lgbm", "catboost"]
labs = [
    "OnsetAlign",
    "XGB E+S",
    "XGB S",
    "XGB E",
    "Logistic",
    "Random forest",
    "LightGBM",
    "CatBoost",
]
labels = dict(zip(keys, labs))
cols = dict(
    zip(keys, [red, blue, gold, green, purple, "#AF7D61", "#418FB9", "#B97494"])
)


def read(p):
    return pd.read_csv(R / "data" / Path(p).name, float_precision="round_trip")


nl = read("dutch_readers.csv")
data = read("performance.csv").set_index(["group", "model"])
inf = read("inference.csv").set_index(["group", "metric", "model"])

se_data = read("standard_errors.csv").set_index(["group", "metric", "model"])


def estimate_se(g, k, m, point=None):
    row = se_data.loc[g, k, m]
    if point is not None:
        assert np.isclose(point, row.value, atol=1e-7), (g, k, m, point, row.value)
    return row.se


def stars(p):
    if not np.isfinite(p):
        return ""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "N.S."


def mark(ax, x, y, p, offset=4, small=False):
    symbol = stars(p)
    if not symbol:
        return
    is_star = symbol != "N.S."
    ax.annotate(
        symbol,
        xy=(x, y),
        xytext=(offset, -1.8 if is_star else 0),
        textcoords="offset points",
        ha="left",
        va="center",
        color=black,
        weight="bold" if is_star else "normal",
        fontsize=(8.3 if small else 10.2) if is_star else (6.4 if small else 7.5),
        annotation_clip=False,
    )


def whisk(ax, x, y, se, c, ms=3.2):
    ax.errorbar(
        x,
        y,
        xerr=se,
        fmt="o",
        ms=ms,
        c=c,
        ecolor=black,
        mew=0.7,
        elinewidth=0.72,
        capsize=1.9,
        zorder=4,
        clip_on=False,
    )


def vals(g, k, mods=keys):
    return np.array([data.loc[g, m][k] for m in mods]) * (
        100 if k in ["sensitivity", "coverage", "fixed", "free_fixed"] else 1
    )


def fig(h=8.4):
    return plt.figure(figsize=(7.35, h), facecolor="white")


def axes(f, x, y, w, h, letter="", title="", offset=0):
    a = f.add_axes([x, 1 - y - h, w, h])
    if letter:
        f.text(
            x - offset,
            y * (-1) + 1 + 0.011,
            letter,
            fontsize=12.3,
            weight="bold",
            ha="left",
            va="bottom",
        )
    if title:
        a.set_title(title)
    return a


def finish(f, i):
    f.savefig(F / f"Fig{i}.pdf", metadata={"Title": f"Figure {i}"})
    f.savefig(F / f"Fig{i}.png", dpi=400)
    f.savefig(R / f"f{i}.png", dpi=137)
    plt.close(f)


def leg(f, labels, clrs, y, x=0.5, style="o", size=8.4, ncol=None):
    handles = [
        Line2D([], [], marker=style, markersize=4.3, lw=0, color=c)
        if style
        else Line2D([], [], lw=1.65, color=c)
        for c in clrs
    ]
    f.legend(
        handles,
        labels,
        loc="center",
        bbox_to_anchor=(x, 1 - y),
        ncol=ncol or len(labels),
        handlelength=0.9 if style else 1.6,
        columnspacing=1.8,
        handletextpad=0.45,
        fontsize=size,
    )


def border(a, axis, cap, n=4):
    getattr(a, "set_" + axis + "lim")(0, cap)
    getattr(a, axis + "axis").set_major_locator(
        mt.MaxNLocator(n, steps=[1, 2, 2.5, 5, 10])
    )


def hori(a, g, k, lim, lab=True, pair=None, raters=False):
    scale = 100 if k in ["sensitivity", "coverage"] else 1
    yy = np.arange(len(keys))
    for j, gg in enumerate([g] if pair is None else [g, pair]):
        val = vals(gg, k)
        w = 0.59 if pair is None else 0.32
        off = 0 if pair is None else (j - 0.5) * 0.40
        a.barh(
            yy + off,
            val,
            height=w,
            facecolor="white",
            edgecolor=black,
            linewidth=0.61,
            zorder=1,
        )
        for i, m in enumerate(keys):
            v = val[i]
            c = cols[m] if pair is None else [blue, red][j]
            if raters:
                raw = nl[nl.model == m][k].values * scale
                a.scatter(
                    raw,
                    i + np.linspace(-0.18, 0.18, len(raw)),
                    s=6,
                    alpha=0.7,
                    color=c,
                    edgecolor="none",
                    zorder=2,
                )
            se = estimate_se(gg, k, m, v / scale) * scale
            whisk(a, v, i + off, se, c, 2.9)
            if i and gg in (S, D) and k in ("sensitivity", "far"):
                mark(a, v + se, i + off, inf.loc[gg, k, m].holm, 3, True)
    a.set_yticks(yy, labs if lab else [""] * len(keys))
    a.tick_params(axis="y", length=0, pad=3)
    if lab:
        a.get_yticklabels()[0].set_weight("bold")
    a.set_ylim(len(keys) - 0.45, -0.55)
    border(a, "x", lim)


def triplet(f, y, h, letters, g, params, pair=None, raters=False):
    for j, (k, tt, ll) in enumerate(params):
        a = axes(
            f,
            0.163 + 0.282 * j,
            y,
            0.239,
            h,
            letters[j],
            tt,
            0.154 if j == 0 else 0.024,
        )
        hori(a, g, k, ll, j == 0, pair, raters)


def cartoon(f, x, y, w, h, letter, head):
    a = axes(f, x, y, w, h, letter)
    a.set(xlim=(0, 100), ylim=(0, 100))
    a.axis("off")
    a.text(
        4.1 if w > 0.7 else 8.3, 103, head, va="bottom", weight="normal", fontsize=9.6
    )
    return a


def arr(a, x, y, X, Y):
    a.annotate(
        "",
        (X, Y),
        (x, y),
        arrowprops=dict(
            arrowstyle="-|>",
            color=black,
            lw=0.75,
            mutation_scale=8,
            shrinkA=0,
            shrinkB=0,
        ),
    )


def txt(a, x, y, t, col=black, sz=8.6, b=False, **kw):
    a.text(
        x,
        y,
        t,
        ha="center",
        va="center",
        fontsize=sz,
        color=col,
        weight="bold" if b else "normal",
        **kw,
    )


def box(a, x, y, w, h, c="white", e=black):
    a.add_patch(Rectangle((x, y), w, h, facecolor=c, edgecolor=e, lw=0.6))


def dot(a, x, y, c, s=14):
    a.scatter(x, y, color=c, s=s, ec="none", zorder=4)


def fig1():
    f = fig(8.7)
    a = cartoon(f, 0.012, 0.057, 0.976, 0.135, "a", "Study populations")
    for k, (x, c, name, count) in enumerate(
        [
            (7, blue, "Training", "646 patients"),
            (25, purple, "Validation", "149 patients"),
            (43, gold, "Internal test", "199 patients"),
            (69, green, "Dublin", "25 patients"),
            (91, red, "The Hague", "5 nights"),
        ]
    ):
        txt(a, x, 72, name, sz=8.8, b=True)
        for ix in range(4):
            xx = x + (ix - 1.5) * 2.8
            dot(a, xx, 53, c, 14)
            a.plot([xx, xx], [46, 35], lw=2.6, c=c)
            for side in (-1, 1):
                a.plot([xx, xx + 0.87 * side], [45, 37], lw=1, c=c)
                a.plot([xx, xx + 0.59 * side], [35, 24], lw=1.25, c=c)
        txt(a, x, 8, count)
    for l, r, tx in [
        (1, 49, "PhysioNet 2018  (994 patients)"),
        (59, 99, "External cohorts"),
    ]:
        a.plot([l, l, r, r], [82, 88, 88, 82], lw=0.65, c=black)
        txt(a, (l + r) / 2, 99, tx, sz=8.7)
    a.axvline(54, 0.03, 1, color="#AAAAAA", ls="--", lw=0.6)
    a = cartoon(f, 0.012, 0.267, 0.976, 0.143, "b", "Forecasting an event onset")
    for l, r, c, t in [
        (5, 49, "#D4E8F0", "Most recent 60 s"),
        (49, 71, "#EFEFEF", "30 s gap"),
        (71, 93, "#D9ECDE", "Target interval"),
    ]:
        box(a, l, 56, r - l, 25, c)
        txt(a, (l + r) / 2, 68, t)
    for x, t in [(5, "−60 s"), (49, "Decision"), (71, "+30 s"), (93, "+60 s")]:
        a.plot([x, x], [51, 56], lw=0.7, color=black)
        txt(a, x, 41, t)
    arr(a, 49, 5, 49, 29)
    txt(a, 30, 14, "Check personal peak and shared credit", sz=8.1)
    arr(a, 82, 6, 82, 53)
    txt(a, 70, 14, "Example onset", sz=8.1)
    a = cartoon(f, 0.012, 0.469, 0.976, 0.162, "c", "OnsetAlign model")
    for i, (y, lb, co) in enumerate(
        [
            (81, "Oximetry", blue),
            (53, "Oximetry + EEG", purple),
            (25, "Expanded EEG + oximetry", green),
        ]
    ):
        txt(a, 11, y, lb, sz=8)
        arr(a, 22.4, y, 25, y)
        box(a, 25.6, y - 10, 15.4, 20)
        for j in range(4):
            box(a, 27.5 + j * 3.1, y - 4.7, 2.25, 9.4, co, co)
        arr(a, 41.7, y, 45, y)
        for j in range(3):
            dot(a, 46.2 + 2.3 * j, y, co, 17)
        arr(a, 52.3, y, 56.2, 53 + (y - 53) * 0.72)
    txt(a, 33.3, 3, "Temporal networks", sz=8)
    txt(a, 48.5, 3, "3 seeds", sz=8)
    box(a, 57, 20, 22, 66)
    for y, tx in [
        (74, "Network outputs"),
        (53, "Group contrasts"),
        (32, "Oxygen features"),
    ]:
        txt(a, 68, y, tx, sz=8)
    arr(a, 79.8, 53, 84, 53)
    box(a, 84.5, 32, 14.5, 42)
    txt(a, 91.75, 53, "38 inputs\nXGBoost", sz=8.5)
    txt(a, 91.75, 11, "Risk score", red, 8.5, True)
    arr(a, 91.75, 32, 91.75, 20)
    triplet(
        f,
        0.712,
        0.227,
        "def",
        "train",
        [
            ("ap", "Average precision", 1.03),
            ("sensitivity", "Event sensitivity (%)", 19),
            ("coverage", "Patients reached (%)", 101),
        ],
        pair="validation",
    )
    leg(f, ["Training", "Validation"], [blue, red], 0.986)
    finish(f, 1)


def fig2():
    f = fig(8.65)
    deep = "#206988"
    for j, name in enumerate(["Internal test", "Dublin", "The Hague"]):
        x = 0.159 + 0.292 * j
        f.text(x + 0.11, 0.975, name, ha="center", weight="bold", fontsize=10.3)
        f.text(
            x + 0.11,
            0.95,
            ["199 patients", "25 patients", "5 nights, 12 scorers"][j],
            ha="center",
            fontsize=8.5,
        )
    for r, (k, title, upper, ticks) in enumerate(
        [
            ("ap", "Average precision", 0.71, [0, 0.2, 0.4, 0.6]),
            ("auc", "AUROC", 1.10, [0, 0.5, 1]),
            ("sensitivity", "Event sensitivity (%)", 18, [0, 5, 10, 15]),
        ]
    ):
        for j, g in enumerate([S, D, H]):
            y0 = 0.123 + 0.284 * r
            a = axes(
                f,
                0.159 + 0.292 * j,
                y0,
                0.212 if j < 2 else 0.231,
                0.21,
                "abcdefghi"[r * 3 + j],
                title,
                0.15 if not j else 0.022,
            )
            val = vals(g, k)
            best = 1 + np.argmax(val[1:])
            scale = 100 if r >= 2 else 1
            for y, m in enumerate(keys):
                v = val[y]
                c = (
                    red
                    if y == 0
                    else deep
                    if (y > 0 and np.isclose(v, val[best]))
                    else grey
                )
                half = scale * estimate_se(g, k, m, v / scale)
                if y and g != H:
                    mark(a, v + half, y, inf.loc[g, k, m].holm, 2.3, True)
                a.barh(
                    y,
                    v,
                    height=0.53,
                    fc="#FCE7E5"
                    if not y
                    else "#DDEEF4"
                    if (y > 0 and np.isclose(v, val[best]))
                    else "white",
                    ec=c if y in (0, best) else "#333333",
                    lw=0.62,
                )
                whisk(a, v, y, half, c, 2.8)
            a.set(xlim=(0, upper), xticks=ticks, ylim=(7.6, -0.6))
            a.set_yticks(range(8), labs if not j else [""] * 8)
            a.tick_params(axis="y", length=0, pad=4)
            if not j:
                a.get_yticklabels()[0].set_weight("bold")
    leg(
        f,
        ["OnsetAlign", "Highest comparator value", "Other comparators"],
        [red, deep, grey],
        0.951,
    )
    f.text(
        0.559,
        0.008,
        "Error bars show ±1 SE. Symbols compare each model with OnsetAlign. Dutch tests are in the text.",
        ha="center",
        fontsize=8.15,
    )
    finish(f, 2)


def figcurves():
    f = fig(7.55)
    pal = [red, blue, gold, green, purple, "#976236", "#243D7B", "#AA5794"]
    styles = ["-", "--", "-.", ":", (0, (4, 2, 1, 2)), "--", "-.", "-"]
    for j, g in enumerate([S, D]):
        name = ["Internal test", "Dublin"][j]
        x = 0.09 + 0.5 * j
        p = axes(
            f, x, 0.086, 0.376, 0.325, "ab"[j], name + " precision and recall", 0.079
        )
        r = axes(
            f, x, 0.53, 0.376, 0.325, "cd"[j], name + " observed risk by score", 0.079
        )
        pr = read("precision_recall.csv").query("group==@g")
        for i in range(len(keys) - 1, -1, -1):
            m = keys[i]
            qq = pr[pr.model == m]
            kw = {"color": pal[i], "lw": 1.55 if m == M else 0.95, "ls": styles[i]}
            p.plot(qq.recall, qq.precision, **kw)
            b = read("calibration.csv").query("group==@g and model==@m")
            r.plot(b.score, b.observed, marker=".", ms=3, **kw)
        p.set(ylim=(0, 1.03), xlim=(0, 1), ylabel="Precision", xlabel="Recall")
        p.axhline(pr.prevalence.iloc[0], ls=":", lw=0.7, color=black)
        r.set(
            xlim=(0, 1),
            ylim=(0, 1),
            xlabel="Mean forecast score",
            ylabel="Observed event fraction",
        )
        r.plot([0, 1], [0, 1], ls=":", lw=0.7, c=black)
    f.legend(
        [Line2D([], [], color=c, ls=s, lw=1.3) for c, s in zip(pal, styles)],
        labs,
        loc="center",
        bbox_to_anchor=(0.5, 0.04),
        ncol=4,
        columnspacing=1.8,
    )
    finish(f, "S3")


if __name__ == "__main__":
    fig1()
    fig2()
    figcurves()
