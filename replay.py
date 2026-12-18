"""Batched implementation for paired replay and single-component ablations."""

import itertools
import numpy as np
from calibration import states
from settings import SETTINGS


def local(vs, p, remove=""):
    out = []
    for v in vs:
        x, d, a, q95, q99, mx = v
        b = p["base"]
        u = b + d * (p["guard"] - b) if remove != "distance" else np.full(len(x), b)
        if remove != "peak":
            u = np.where(a >= 90, np.minimum(u, np.maximum(q99, p["floor"])), u)
        if remove != "plateau":
            u = np.where(
                (a >= 180) & (mx < b) & (q95 >= p["high"]),
                np.minimum(u, p["plateau"]),
                u,
            )
        out.append(np.column_stack([x, u]))
    return out


def data(s, n, d, p, omit=""):
    v = states(s, n, d)
    st = local(v, p["local"], omit)
    out = []
    for (x, dist, t, q95, q99, mx), z in zip(v, st):
        drop = np.maximum(
            0, np.maximum(x[np.maximum(0, t - 1)], x[np.maximum(0, t - 2)]) - x
        )
        pr = (
            x
            - 0.25 * (z[:, 1] - p["control"]["base"])
            - (0 if omit == "fall" else drop)
        )
        sl = np.interp(
            pr, [p["control"][k] for k in ["bottom", "base", "top"]], [1, 0.5, 0]
        )
        sl[x < p["control"]["bottom"]] = np.inf
        peak = (
            (t >= 30)
            & (drop == 0)
            & (x >= q99)
            & (x >= 0.4 + 0.1 * np.maximum(0, 1 - t / 720))
            & (omit != "entry")
        )
        b = p["params"]["false_share"]
        ex = np.maximum(0, 1 - x - b)
        out.append(
            np.stack(
                [pr, sl, peak, b + 0.5 * ex, (0 if omit == "surcharge" else 0.25) * ex],
                1,
            )
        )
    return out


def prepare(v):
    n = np.array(list(map(len, v)))
    a = np.vstack(v)
    idx = np.flatnonzero(np.isfinite(a[:, 1]) | (a[:, 2] > 0))
    pid = np.repeat(np.arange(len(n)), n)[idx]
    t = idx - (n.cumsum() - n)[pid]
    o = np.lexsort((-pid, -a[idx, 0], t))
    idx = idx[o]
    return n, pid[o], t[o], idx, *a[idx, 1:].T


def play(q):
    n, pid, t, idx, sl, pk, ch, add = q
    act = len(n) - np.bincount(n, minlength=n.max() + 1).cumsum()[:-1]
    bal = act.cumsum() / 360 + 0.75 * act
    last = [-3] * len(n)
    cnt = [0] * len(n)
    debt = 0
    alarms = []
    for i, k, j, u, h, c, extra, N, b in zip(
        *[z.tolist() for z in (pid, t, idx, sl, pk, ch, add, act[t], bal[t])]
    ):
        if k - last[i] < 3:
            continue
        if cnt[i] < 2 and h:
            u = min(u, 0.3)
        if cnt[i] >= 5 and 2 * cnt[i] >= len(alarms) and len(n) > 1:
            c += extra
        if b - max(c, N * u) < debt:
            continue
        alarms.append(j)
        last[i] = k
        cnt[i] += 1
        debt += c
    return np.sort(np.array(alarms, dtype=int))


def streams(model, scores, lengths, distance, omit=""):
    """Create one stream per night. Input scores and distance follow concatenated night order."""
    if omit not in ("", "peak", "plateau", "distance", "fall", "entry", "surcharge"):
        raise ValueError(omit)
    n = np.asarray(lengths, int)
    if len(scores) != sum(n) or len(distance) != sum(n) or min(n) < 1:
        raise ValueError("Lengths do not match")
    return data(
        np.asarray(scores, float), n, np.asarray(distance, float), SETTINGS[model], omit
    )


def allocate(v, shared=True):
    if shared:
        return play(prepare(v))
    n = np.array(list(map(len, v)))
    return np.concatenate(
        [start + play(prepare([x])) for start, x in zip(n.cumsum() - n, v)]
    )


def metrics(indices, labels, events):
    """Labels and eligible event counts are used only after allocation. One array per patient."""
    n = np.asarray(list(map(len, labels)))
    y = np.concatenate(labels).astype(bool)
    idx = np.sort(np.asarray(indices, int))
    pid = np.searchsorted(n.cumsum(), idx, side="right")
    if np.any((np.diff(pid) == 0) & (np.diff(idx) < 3)):
        raise ValueError("Spacing violation")
    hit = np.bincount(pid[y[idx]], minlength=len(n))
    return np.array(
        [
            hit.sum() / sum(events),
            (hit > 0).mean(),
            (len(idx) - hit.sum()) * 360 / n.sum(),
        ]
    )


def paired(left, right, labels, events, draws=100000, seed=1843):
    """Bootstrap sensitivity, patient coverage and false alarms/h. Rebuild both queues per draw."""
    n = len(left)

    def one(ix):
        def calculate(v):
            return metrics(
                allocate([v[i] for i in ix]),
                [labels[i] for i in ix],
                np.asarray(events)[ix],
            )

        return calculate(left) - calculate(right)

    ref = one(np.arange(n))
    rng = np.random.default_rng(seed)
    delta = np.array([one(np.sort(rng.integers(n, size=n))) for _ in range(draws)])
    tails = np.minimum((delta <= 0).sum(0), (delta >= 0).sum(0))
    return ref, delta.std(0, ddof=1), np.minimum(1.0, 2 * (1 + tails) / (draws + 1))


def exchange(left, right, labels, events):
    """Exchange full night streams. Labels and events are reader by patient."""

    def one(a):
        ix = allocate(a)
        return np.median([metrics(ix, y, e) for y, e in zip(labels, events)], axis=0)

    outcomes = np.array(
        [
            one([pair[j] for pair, j in zip(zip(left, right), mask)])
            for mask in itertools.product([0, 1], repeat=len(left))
        ]
    )
    delta = outcomes - outcomes[::-1]
    return delta[0], (np.abs(delta) >= np.abs(delta[0]) - 1e-13).mean(0)


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(
        1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    )
    return adjusted
