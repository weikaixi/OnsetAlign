"""Fit the standard score anchors on paired validation montages."""

import numpy as np, pandas as pd


def state(x, dist):
    r = pd.Series(x, dtype=float).shift(1).rolling(360, min_periods=1)
    ix = np.arange(len(x))
    return (
        x,
        dist,
        ix,
        r.quantile(0.95).to_numpy(),
        r.quantile(0.99).to_numpy(),
        r.max().to_numpy(),
    )


def vector(v, p, remove="", strict=False):
    x, d, i, q95, q99, mx = v
    b = p["base"]
    base = b + (p["guard"] - b) * d if remove != "distance" else b
    mask = x >= base
    if remove not in ("plateau", "both"):
        mask |= (i >= 180) & (mx < b) & (q95 >= p["high"]) & (x >= p["plateau"])
    second = (
        (i >= 90) & (x >= q99) & (x >= p["floor"])
        if remove not in ("peak", "both")
        else False
    )
    last = -3
    a = []
    prev = -1
    for j in np.flatnonzero(mask | second):
        if j - last >= 3 and (mask[j] or j - last >= 180):
            last = j
            if strict and j - prev < 360:
                continue
            prev = j
            a.append(j)
    return np.array(a, dtype=int)


def states(s, n, d):
    return [state(s[j : j + k], d[j : j + k]) for j, k in zip(n.cumsum() - n, n)]


def run(vs, p, remove="", strict=False):
    return [vector(v, p, remove, strict) for v in vs]


def counts(vs, y, p):
    ix = run(vs, p)
    a = np.array([len(v) for v in ix])
    h = np.array([t[v].sum() for v, t in zip(ix, y)])
    return h, a - h


def fit(scores, labels, lengths, distance):
    y = np.asarray(labels)
    n = np.asarray(lengths)
    s = np.asarray(scores, dtype=float)
    assert s.shape == (2, len(y)) and sum(n) == len(y)
    d = np.asarray(distance)
    x = states(s[0], n, d) + states(s[1], n, d)
    labs = np.split(y, n.cumsum()[:-1]) * 2
    rng = np.random.default_rng(1507)
    # The same person is resampled as a unit across both montages.
    w = rng.integers(len(n), size=(5000, 10))
    hours = n[w].sum(1) / 360

    def summary(p, xx):
        h, f = counts(xx, labs, p)
        h = h.reshape(2, -1)
        f = f.reshape(2, -1)
        rate = f.sum(1) * 360 / n.sum()
        tail = np.quantile(f.mean(0)[w].sum(1) / hours, 0.95)
        return dict(
            **p,
            hits=h.mean(0).sum(),
            far=rate.mean(),
            far_max=rate.max(),
            tail=tail,
            rate2=rate[0],
            rate1=rate[1],
        )

    high, floor, upper = np.quantile(s, [0.95, 0.975, 0.98])
    qs = np.unique(
        np.r_[
            np.arange(960, 1000) / 1000,
            np.arange(9805, 10000, 10) / 10000,
            0.9995,
            0.9999,
        ]
    )
    grid = np.unique(np.quantile(s, qs))
    stress = [(z[0], np.ones_like(z[0]), *z[2:]) for z in x]
    choices = []
    for plateau in [(high + upper) / 2, upper, np.quantile(s, 0.99), 2.0]:
        rows = []
        for b in grid:
            if b <= floor:
                continue
            p = dict(base=b, guard=b, high=high, floor=floor, plateau=plateau)
            rows.append(summary(p, x))
        nom = [a for a in rows if a["far_max"] <= 0.85]
        if not nom:
            continue
        best = max(nom, key=lambda p: (p["hits"], -p["far"], p["base"]))
        b = best["base"]
        rows = []
        for u in grid[grid >= b]:
            p = dict(base=b, guard=u, high=high, floor=floor, plateau=plateau)
            rows.append(summary(p, stress))
        guarded = [r for r in rows if r["tail"] <= 1]
        if not guarded:
            continue
        g = max(guarded, key=lambda p: (p["hits"], -p["far"], p["guard"]))
        choices = []
        for b0 in grid[(grid <= b) & (grid > floor)]:
            p = dict(base=b0, guard=g["guard"], high=high, floor=floor, plateau=plateau)
            r = summary(p, x)
            if r["far_max"] <= 0.85:
                check = summary(p, stress)
                if check["tail"] <= 1:
                    choices.append((r, check))
        if choices:
            break
    if not choices:
        raise ValueError("No feasible calibration")
    r, g = max(choices, key=lambda x: (x[0]["hits"], -x[0]["far"], x[0]["base"]))
    p = {k: r[k] for k in ["base", "guard", "high", "floor", "plateau"]}

    w = np.random.default_rng(1507).multinomial(
        len(n), np.ones(len(n)) / len(n), size=10000
    )
    hits, false = counts(x, labs, p)
    h = hits.reshape(2, -1).mean(0)
    f = false.reshape(2, -1).mean(0)
    b = float(np.quantile((w @ f) / (w @ (h + f)), 0.95))
    top = float(np.quantile(s, 0.995))
    if top <= p["base"]:
        top = float(np.quantile(s, 0.999))
    return dict(
        local=p,
        control=dict(weight=0.25, top=top, base=p["base"], bottom=p["high"]),
        params=dict(advance=0.75, scale=1.0, mix=0.5, fall=1.0, false_share=b),
        coverage=[0.4, 2, 0.3, 0.1, 0.25],
    )
