from figures import *


def main():
    f = fig(9.58)
    a = read("component_differences.csv")
    b = read("alarm_components.csv")
    for j, ttl in enumerate(["Internal test", "Dublin", "The Hague"]):
        f.text(0.315 + 0.264 * j, 0.953, ttl, size=10, weight="bold", ha="center")
    f.text(
        0.5,
        0.984,
        "Contributions to the risk score",
        weight="bold",
        size=10.8,
        ha="center",
    )
    f.text(
        0.5,
        0.496,
        "Contributions to alarm allocation",
        weight="bold",
        size=10.8,
        ha="center",
    )
    for i, (title, k, err) in enumerate(
        [
            ("Average precision", "ap", None),
            ("Sensitivity (pp)", "sensitivity", None),
            ("Coverage (pp)", "coverage", None),
            ("Sensitivity (pp)", "gain_pp", "se_pp"),
            ("Coverage (pp)", "gain_cov", "se_cov"),
            ("False alarms/h", "extra_far", "se_far"),
        ]
    ):
        for j, g in enumerate([S, D, H]):
            if i < 3:
                idx = ["correction", "group_scores", "auxiliary", "oxygen", "cycle"]
                names = [
                    "Correction",
                    "Scores + contrasts",
                    "Auxiliary outputs",
                    "Oxygen summaries",
                    "Oxygen cycle",
                ]
                tab = a[(a.group == g) & (a.metric == k)].set_index("variant").loc[idx]
                x = tab["mean"].to_numpy()
                u = tab["sem"].to_numpy()
            else:
                idx = [
                    "no_entry",
                    "no_surcharge",
                    "no_distance",
                    "no_peak",
                    "no_plateau",
                    "no_fall",
                ]
                names = [
                    "Early eligibility",
                    "Repeat charge",
                    "Distance",
                    "Peak reference",
                    "Sustained risk",
                    "Falling score",
                ]
                tab = b[b.group == g].set_index("omitted").loc[idx]
                x = tab[k].to_numpy()
                u = tab[err].to_numpy()
            y = (0.092 + i * 0.14) if i < 3 else (0.548 + (i - 3) * 0.151)
            ax = axes(
                f,
                0.214 + 0.264 * j,
                y,
                0.209,
                0.09 if i < 3 else 0.104,
                "abcdefghijklmnopqr"[i * 3 + j],
                title,
                0.203 if not j else 0.04,
            )
            ax.axvline(0, color=grey, lw=0.7)
            for h, (v, e) in enumerate(zip(x, u)):
                col = red if v >= 0 else blue
                ax.barh(
                    h,
                    v,
                    height=0.52,
                    ec=col,
                    fc="#F8DDDB" if v >= 0 else "#D4EAF2",
                    lw=0.7,
                )
                whisk(ax, v, h, e, col, 2.7)
            if i < 3:
                ax.axhline(0.5, color=grey, ls=":", lw=0.5)
            ax.tick_params(axis="y", length=0, pad=3, labelsize=7.7)
            ax.tick_params(axis="x", labelsize=7.4, pad=2)
            minscale = [0.0003, 0.02, 1, 0.035, 1, 0.01][i]
            lo = min(-minscale, (x - u).min() * 1.11)
            hi = max(minscale, (x + u).max() * 1.13)
            ax.set(
                xlim=(lo, hi),
                yticks=range(len(names)),
                yticklabels=names if j == 0 else [],
                ylim=(len(names) - 0.45, -0.55),
            )
            ax.xaxis.set_major_locator(mt.MaxNLocator(3, steps=[1, 2, 2.5, 5, 10]))
    f.text(
        0.5,
        0.006,
        "Full model minus the named omission. Bars show changes ±1 SE. Each column represents the same cohort throughout.",
        ha="center",
        size=8,
    )
    finish(f, "5")


if __name__ == "__main__":
    main()
