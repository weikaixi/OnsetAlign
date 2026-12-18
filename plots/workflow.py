from figures import *
from matplotlib.patches import FancyArrowPatch


def draw():
    f = fig(7.35 * 231 / 184)
    a = f.add_axes([0, 0, 1, 1], xlim=(0, 184), ylim=(231, 0))
    a.axis("off")
    stroke = "#55636B"
    rule = "#C1CCD1"
    tint = "#EBF4F7"
    ink = "#1C2E35"

    def txt(x, y, z, sz=8.6, w="normal", c=ink, h="center"):
        return a.text(
            x, y, z, fontsize=sz, weight=w, color=c, ha=h, va="center", linespacing=1.32
        )

    def line(x, y, X, Y, c=stroke, lw=0.78, ls="-"):
        a.plot([x, X], [y, Y], color=c, lw=lw, ls=ls, solid_capstyle="butt")

    def arrow(x, y, X, Y, c=stroke):
        a.add_patch(
            FancyArrowPatch(
                (x, y),
                (X, Y),
                arrowstyle="-|>",
                shrinkA=0,
                shrinkB=0,
                mutation_scale=8,
                linewidth=0.82,
                color=c,
            )
        )

    def box(x, y, b, h, t, sub="", c=stroke, bg="white", sz=8.8):
        a.add_patch(Rectangle((x - b / 2, y), b, h, fc=bg, ec=c, lw=0.85))
        txt(x, y + (h * 0.315 if sub else h / 2), t, sz, "bold")
        if sub:
            txt(x, y + h * 0.714, sub, 8.0)

    def note(y, k, title, desc):
        line(127, y, 182, y, blue, 1.05)
        txt(127, y + 5.1, k + "   " + title, 9.4, "bold", blue, "left")
        txt(127, y + 10.9 + 1.88 * (desc.count("\n")), desc, 8.5, "normal", ink, "left")

    txt(2, 4, "OnsetAlign", 13.5, "bold", black, "left")
    txt(182, 4, "One decision every 10 seconds", 9.4, "normal", stroke, "right")
    line(2, 9, 182, 9, black, 1)
    box(
        60,
        14,
        96,
        13,
        "Central EEG and pulse oximetry",
        "One or two EEG leads  •  First decision at 60 s",
        blue,
        tint,
    )
    line(60, 27, 60, 33)
    line(20.5, 33, 99.5, 33)
    for x, t, u, c in zip(
        [20.5, 60, 99.5],
        ["Oximetry", "EEG + oximetry", "Expanded EEG"],
        ["49 inputs", "82 inputs", "+ oximetry, 107 inputs"],
        [blue, purple, green],
    ):
        arrow(x, 33, x, 38)
        box(x, 38, 36.5, 15, t, u, c, sz=8.3)
        line(x, 53, x, 58)
    line(20.5, 58, 99.5, 58)
    arrow(60, 58, 60, 63)
    box(
        60,
        63,
        96,
        14,
        "Average nine temporal network forecasts",
        "Three fits per input set  •  Mean risk q",
        blue,
        tint,
    )
    note(
        32,
        "1",
        "Parallel forecasts",
        "Compare oximetry alone\nwith two EEG combinations.",
    )
    line(60, 77, 60, 82)
    line(21.5, 82, 80, 82)
    arrow(21.5, 82, 21.5, 94)
    arrow(80, 82, 80, 94)
    txt(21.5, 87.7, "q ≤ 0.14", 8.5, "bold", stroke, "left").set_x(24.5)
    txt(83, 87.7, "q > 0.14", 8.5, "bold", blue, "left")
    box(21.5, 94, 36.5, 16, "Keep q", "Unchanged")
    box(
        80,
        94,
        72,
        16,
        "Correct risk with XGBoost",
        "38 inputs  •  Average three fitted scores",
        blue,
        tint,
    )
    line(21.5, 110, 21.5, 116)
    line(80, 110, 80, 116)
    line(21.5, 116, 80, 116)
    arrow(60, 116, 60, 121)
    box(60, 121, 55, 9, "Current risk score", c=blue, bg=tint)
    note(
        89,
        "2",
        "Selective correction",
        "Combine network outputs\nwith oxygen cycles at\nhigher risk.",
    )
    line(60, 130, 60, 160)
    box(27.5, 138, 49, 14, "Patient history", "Scores, oxygen and alarm count")
    box(92.5, 138, 49, 14, "Shared credit", "45 min per active bed")
    for x in (27.5, 92.5):
        arrow(x, 152, x, 160)
    arrow(60, 155, 60, 160)
    box(
        60,
        160,
        102,
        15,
        "Admit standard candidates and early personal peaks",
        "Rank by risk, local reference and recent score decline",
        blue,
        tint,
    )
    note(139, "3", "First two alarms", "A personal peak can\nreduce the reserve.")
    arrow(60, 175, 60, 181)
    box(60, 181, 102, 11, "Enough credit and at least 30 s since the last alarm?")
    line(60, 192, 60, 196)
    line(27.5, 196, 92.5, 196)
    for x, z in [(27.5, "No"), (92.5, "Yes")]:
        arrow(x, 196, x, 203)
        txt(x + 3, 199.4, z, 8.4, "bold", stroke, "left")
    box(27.5, 203, 49, 14, "No alarm", "Continue monitoring")
    box(
        92.5, 203, 49, 14, "Issue an alarm", "Onset expected in 30–60 s", red, "#FCEEEE"
    )
    note(
        165, "4", "Repeat alarms", "Charge more for repeated\nalarms at a dominant bed."
    )
    line(127, 194, 182, 194, rule)
    txt(127, 200, "Alarm scoring", 9.2, "bold", ink, "left")
    txt(
        127,
        209,
        "Count the first eligible onset\nor record a false alarm.",
        8.45,
        "normal",
        ink,
        "left",
    )
    line(2, 222, 182, 222, rule)
    txt(
        2,
        227,
        "Update credit and alarm counts. Repeat in 10 s.",
        8.65,
        "normal",
        ink,
        "left",
    )
    finish(f, "S5")


if __name__ == "__main__":
    draw()
