from figures import *


def utility():
    f = fig(9.58)
    u = read("utility.csv")
    v = read("unit_size.csv")
    for j, (g, title) in enumerate(
        zip([S, D, H], ["Internal test", "Dublin", "The Hague"])
    ):
        d = u[u.group == g].set_index("metric")
        b = v[v.group == g]
        x = 0.095 + 0.326 * j
        f.text(x + 0.117, 0.977, title, ha="center", weight="bold", fontsize=10.3)
        for i, (key, txt, lim) in enumerate(
            [
                ("hits100", "Hits per 100 h", 280),
                ("false100", "False alarms per 100 h", 160),
                ("reach", "Patients reached (%)", 108),
            ]
        ):
            ax = axes(
                f,
                x,
                0.078 + 0.182 * i,
                0.222,
                0.112,
                "abcdefghi"[3 * i + j],
                txt,
                0.081 if not j else 0.061,
            )
            row = d.loc[key]
            for h, k, col, pale in [
                (0, "separate", blue, "#D9EAF1"),
                (1, "shared", red, "#F8DDDB"),
            ]:
                a = row[k]
                err = row["se_" + k]
                ax.bar(h, a, width=0.55, fc=pale, ec=col, lw=0.85)
                ax.errorbar(h, a, yerr=err, capsize=2.5, c=black, lw=0.8, fmt="none")
                sym = stars(row.holm_utility) if h else ""
                ax.text(
                    h,
                    a + err + lim * 0.028,
                    f"{a:.1f}" + sym,
                    ha="center",
                    size=8,
                    bbox=dict(fc="white", ec="none", pad=0.25),
                )
            if i == 1:
                ax.axhline(100, ls=":", lw=0.8, color=grey)
            ax.set(
                xticks=[0, 1],
                xticklabels=["Per bed", "Shared"],
                xlim=(-0.63, 1.63),
                ylim=(0, lim * 1.06),
            )
            ax.yaxis.set_major_locator(mt.MaxNLocator(4, steps=[1, 2, 2.5, 5, 10]))
        for i, (metric, subtitle, lim, step) in enumerate(
            [
                ("sensitivity", "Event sensitivity (%)", 15, 5),
                ("far", "False alarms per hour", 1.25, 0.5),
            ]
        ):
            ax = axes(
                f,
                x,
                0.623 + 0.171 * i,
                0.222,
                0.113,
                "jklmno"[i * 3 + j],
                subtitle,
                0.081 if not j else 0.061,
            )
            for h, row in enumerate(b.itertuples()):
                color = blue if h == 0 else red if h == len(b) - 1 else grey
                ax.bar(
                    h,
                    getattr(row, metric) * (100 if not i else 1),
                    0.63,
                    fc=color,
                    ec="none",
                )
            if i:
                ax.axhline(1, ls=":", lw=0.8, color=black)
            ax.set(
                xticks=range(len(b)),
                xticklabels=b["size"].astype(str),
                xlabel="Beds per unit" if i else "",
                yticks=np.arange(0, lim + 0.01, step),
                ylim=(0, lim),
            )
    f.text(
        0.51,
        0.016,
        "In a–i, error bars show ±1 SE. Dotted lines mark one false alarm per patient-hour.",
        ha="center",
        size=8.1,
    )
    finish(f, "6")


if __name__ == "__main__":
    utility()
