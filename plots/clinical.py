from figures import *

groups = [S, D, H]
titles = ["Internal test", "Dublin", "The Hague"]
N = read("nights.csv")
N["far"] = N.false / N.hours
P = read("replay.csv")
P["coverage"] = P.covered / P.records
pale = "#D8DEE1"
light = "#A2C4D3"


def title3(f):
    for j, t in enumerate(titles):
        f.text(0.261 + 0.292 * j, 0.974, t, ha="center", weight="bold", fontsize=10.3)


def fig3():
    f = fig(8.55)
    title3(f)
    for j, g in enumerate(groups):
        x = 0.159 + 0.292 * j
        for i, k in enumerate(["sensitivity", "far", "counts"]):
            a = axes(
                f,
                x,
                0.096 + 0.291 * i,
                0.222,
                0.208,
                "abcdefghi"[3 * i + j],
                [
                    "Event sensitivity (%)",
                    "False alarms per hour",
                    "Share of nights (%)",
                ][i],
                0.15 if not j else 0.028,
            )
            for y, m in enumerate(keys):
                if i == 2:
                    u = N[(N.group == g) & (N.model == m)]
                    hi = (u.far > 1).mean()
                    lo = (u.alarms == 0).mean()
                    start = 0
                    for val, color in zip([lo, 1 - lo - hi, hi], [pale, blue, red]):
                        a.barh(
                            y,
                            val * 100,
                            height=0.59,
                            left=start,
                            color=color,
                            edgecolor="none",
                        )
                        start += val * 100
                else:
                    sc = 100 if not i else 1
                    val = data.loc[g, m][k] * sc
                    se = estimate_se(g, k, m, val / sc) * sc
                    a.barh(
                        y,
                        val,
                        color="#FCE7E5" if y == 0 else "white",
                        edgecolor=red if y == 0 else black,
                        height=0.53,
                        lw=0.65,
                    )
                    whisk(a, val, y, se, red if y == 0 else grey, 2.8)
                    if y and g != H:
                        mark(
                            a,
                            max(val + se, 1.04) if i else val + se,
                            y,
                            inf.loc[g, k, m].holm,
                            3,
                            True,
                        )
            a.set(yticks=range(8), ylim=(7.56, -0.56))
            a.set_yticklabels(labs if not j else [""] * 8)
            a.tick_params(axis="y", length=0, pad=4)
            if not j:
                a.get_yticklabels()[0].set_weight("bold")
            if i == 1:
                a.axvline(1, color=black, ls=":", lw=0.8)
            lim = [18, [1.65, 1.65, 2.15][j], 100][i]
            border(a, "x", lim)
            if i == 2:
                a.set_xticks([0, 25, 50, 75, 100])
    leg(
        f,
        ["No alarms", "Alarms, ≤1 false/h", "Alarms, >1 false/h"],
        [pale, blue, red],
        0.949,
        size=8.2,
    )
    f.text(
        0.534,
        0.009,
        "Error bars show ±1 SE. Dotted lines mark one false alarm per hour. Symbols refer to OnsetAlign.",
        ha="center",
        size=8.1,
    )
    finish(f, "S1")


def nine(f, i, j, label):
    a = axes(
        f,
        0.093 + 0.329 * j,
        0.082 + 0.298 * i,
        0.235,
        0.192,
        "abcdefghi"[i * 3 + j],
        label,
        0.08 if not j else 0.059,
    )
    a.tick_params(labelsize=8)
    a.yaxis.set_major_locator(mt.MaxNLocator(4))
    return a


def fig4():
    f = fig(8.3)
    r = P.query("group==@H")
    df = nl.merge(r, on=["model", "reader", "group"])
    for j, k in enumerate(["ap", "auc", "hits", "sensitivity", "far", "coverage"]):
        a = nine(
            f,
            j // 3,
            j % 3,
            [
                "Average precision",
                "AUROC",
                "Successful warnings",
                "Alarm sensitivity (%)",
                "False alarms per hour",
                "Patients reached (%)",
            ][j],
        )
        for m, c, sty in zip(
            [M, "lgbm", "rf", X], [red, gold, green, blue], ["o", "v", "s", "^"]
        ):
            v = df[df.model == m].sort_values("reader")
            a.plot(
                v.reader
                + (
                    0.075 * ([M, "lgbm", "rf", X].index(m) - 1.5)
                    if k == "coverage"
                    else 0
                ),
                v[k] * (100 if k in ["sensitivity", "coverage"] else 1),
                marker=sty,
                lw=1 if m == M else 0.8,
                ms=3,
                c=c,
            )
        a.set(xticks=[1, 3, 5, 7, 9, 12], xlabel="Scorer", xlim=(0.55, 12.45))
        if k == "coverage":
            a.set(ylim=(-2, 102), yticks=[0, 20, 40, 60, 80, 100])
        if k == "far":
            a.axhline(1, lw=0.7, c=black, ls=":")
    w = N.query("group==@H and model==@M")
    for j, (k, name) in enumerate(
        zip(
            ["events", "hits", "far"],
            ["Eligible events", "Successful warnings", "False alarms per hour"],
        )
    ):
        a = nine(f, 2, j, name)
        for night, t in w.groupby("night"):
            a.scatter(
                night + np.linspace(-0.2, 0.2, len(t)),
                t[k],
                s=10,
                c=blue,
                alpha=0.65,
                edgecolors="none",
            )
            a.plot([night - 0.3, night + 0.3], [t[k].median()] * 2, lw=1.65, c=red)
        a.set(xticks=range(1, 6), xlabel="Night", xlim=(0.5, 5.5))
        if j == 2:
            a.axhline(1, lw=0.7, c=black, ls=":")
    leg(
        f,
        ["OnsetAlign", "LightGBM", "Random forest", "XGB E+S"],
        [red, gold, green, blue],
        0.952,
    )
    f.text(
        0.52,
        0.007,
        "Panels g–i show 12 ratings per night. Red ticks mark the median.",
        size=8.3,
        ha="center",
    )
    finish(f, "S4")


def fig5():
    f = fig(8.3)
    for j, g in enumerate([S, D]):
        w = N.query("group==@g and model==@M").sort_values(
            ["hits", "alarms"], ascending=False
        )
        pos = np.arange(1, len(w) + 1)
        for i, ttl in enumerate(
            [
                "Eligible onsets and hits",
                "False alarms per hour",
                "Cumulative share (%)",
            ]
        ):
            a = axes(
                f,
                0.09 + 0.499 * j,
                0.079 + 0.297 * i,
                0.381,
                0.196,
                "abcdef"[2 * i + j],
                titles[j] + "     " + ttl,
                0.08,
            )
            if i == 0:
                a.bar(pos, w.events, color=pale, width=0.91)
                a.bar(pos, w.hits, color=red, width=0.91)
            elif i == 1:
                a.bar(pos, w.far, color=np.where(w.far > 1, red, blue), width=0.9)
                a.axhline(1, ls=":", color=black, lw=0.85)
            else:
                for k, c, sty in zip(
                    ["events", "hits", "false"], [grey, red, blue], ["--", "-", "-."]
                ):
                    a.plot(
                        np.r_[0, pos],
                        np.r_[0, w[k].cumsum() / w[k].sum() * 100],
                        lw=1.4,
                        color=c,
                        ls=sty,
                    )
                a.set(ylim=(0, 104), yticks=[0, 25, 50, 75, 100])
            a.set(
                xlim=(0.1 if i != 2 else 0, len(pos) + 0.9),
                xticks=[1, 50, 100, 150, 199] if not j else [1, 5, 10, 15, 20, 25],
                xlabel="Patient rank by hits",
            )
    leg(
        f,
        ["Eligible events", "Hits", "False alarms"],
        [grey, red, blue],
        0.946,
        style=None,
    )
    f.text(
        0.52,
        0.009,
        "Patient order is fixed within each column. Red bars in c and d mark rates above one per hour.",
        size=8.2,
        ha="center",
    )
    finish(f, "3")


def fig6():
    f = fig(8.5)
    lead = read("lead.csv")
    ct = read("context.csv")
    tt = read("night_time.csv")
    for j, g in enumerate(groups):
        sub = lead[lead.group == g]
        a = nine(f, 0, j, titles[j])
        bins = np.arange(30, 61, 5)
        y = np.stack(
            [np.histogram(v.lead_s, bins=bins)[0] for _, v in sub.groupby("reader")]
        )
        a.bar(
            bins[:-1] + 2.5,
            np.median(y, 0),
            width=4.55,
            color=light,
            edgecolor=blue,
            lw=0.55,
        )
        a.set(
            xticks=[30, 40, 50, 60],
            xlabel="Lead time (s)",
            ylabel="Hits" if not j else "",
        )
        a = nine(f, 1, j, "Warnings across the night")
        u = (
            tt[tt.group == g]
            .groupby(["reader", "sixth"])[["hits", "alarms"]]
            .sum()
            .groupby("sixth")
            .median()
        )
        a.bar(u.index, u.alarms, width=0.67, color=pale)
        a.bar(u.index, u.hits, width=0.67, color=red)
        a.set(
            xticks=range(1, 7),
            xlabel="Sixth of the night",
            ylabel="Alarms" if not j else "",
        )
        a = nine(f, 2, j, "After five event-free minutes")
        u = (
            ct[ct.group == g]
            .groupby("reader")[["quiet_events", "quiet_alarms", "quiet_hits"]]
            .sum()
            .median()
        )
        a.bar(range(3), u, color=[pale, blue, red], width=0.54)
        top = u.max()
        a.set(
            xticks=range(3),
            xticklabels=["Events", "Alarms", "Hits"],
            ylim=(0, top * 1.26),
            ylabel="Count" if not j else "",
        )
        for h, val in enumerate(u):
            a.text(h, val + 0.035 * top, format(val, ",g"), fontsize=8.5, ha="center")
    f.text(
        0.53,
        0.051,
        "In d–f, grey bars show all alarms and red bars show hits.",
        size=8.35,
        ha="center",
    )
    f.text(
        0.53,
        0.019,
        "In g–i, an event must be reachable from a decision after five event-free minutes.",
        size=8.2,
        ha="center",
    )
    finish(f, "4")


def supp():
    f = fig(9.48)
    for i, k in enumerate(["ap", "auc", "sensitivity", "coverage"]):
        for j, g in enumerate([S, D]):
            a = axes(
                f,
                0.163 + 0.434 * j,
                0.063 + 0.229 * i,
                0.348,
                0.163,
                "abcdefgh"[i * 2 + j],
                titles[j]
                + "     "
                + ["AP", "AUROC", "Event sensitivity (pp)", "Patient coverage (pp)"][i],
                0.154 if not j else 0.044,
            )
            a.axvline(0, lw=0.75, ls="--", color=black)
            for y, m in enumerate(keys[1:]):
                z = inf.loc[g, k, m]
                sc = 100 if i >= 2 else 1
                v = z.delta * sc
                h = z.se * sc
                a.barh(y, v, height=0.5, fc="white", ec=black, lw=0.64)
                whisk(a, v, y, h, cols[m], 3.2)
                mark(a, 30 if i == 3 else v + h, y, z.holm, 3)
            a.set(
                ylim=(6.65, -0.65),
                xlim=[(-0.03, 0.45), (-0.03, 0.4), (-1, 14), (-32, 42)][i],
                yticks=range(7),
            )
            a.set_yticklabels(labs[1:] if not j else [""] * 7)
            a.tick_params(axis="y", length=0, pad=4)
    f.text(
        0.55,
        0.024,
        "OnsetAlign minus comparator. Error bars show ±1 SE for paired differences.",
        ha="center",
        size=8.3,
    )
    finish(f, "S2")


if __name__ == "__main__":
    fig3()
    fig4()
    fig5()
    fig6()
    supp()
