"""Build per-night inputs from aligned channel arrays."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as slide
from scipy.signal import get_window
from scipy import fft
from onsetalign import feature_matrix
from comparators import inputs


def roll(a, k):
    return slide(a, k, axis=0).sum(axis=-1, dtype=float)


def eeg(v, n):
    # Reuse periodograms at 2 s hop for consecutive overlapping 60 s windows.
    # Masked windows are recomputed after valid-value median replacement.
    m = 2000
    N = (n + 5) * m
    b = v[:N].reshape(-1, m).astype(np.float64)
    good = (np.abs(b) < 500) & np.isfinite(b)
    frac = roll(good.sum(1), 6) / 12000
    sd2 = roll((b * b).sum(1), 6) / 12000 - (roll(b.sum(1), 6) / 12000) ** 2
    keep = (frac >= 0.9) & (sd2 >= 0.25)
    q = np.where(sd2 < 0.25, 0.0, frac)
    P = np.empty((5 * (n + 5) - 1, 178), dtype=np.float64)
    win = get_window("hann", 800)

    def spec(z):
        f = fft.rfft((z - z.mean(1, keepdims=True)) * win, axis=1)[:, 2:180]
        return (f.real**2 + f.imag**2) * (2 / (200 * (win**2).sum()))

    z = slide(b.ravel(), 800)[::400]
    for i in range(0, len(z), 512):
        P[i : i + 512] = spec(z[i : i + 512])
    ps = slide(P, 29, axis=0)[::5].mean(axis=-1)

    def var_d(j):
        a = np.diff(b.ravel(), n=j)
        # 60-second segment contains 12000-j valid differences.
        z = np.pad(a, (0, j)).reshape(-1, m)
        count = 12000 - j
        sm = roll(z.sum(1), 6)
        sq = roll((z * z).sum(1), 6)
        ab = roll(np.abs(z).sum(1), 6)
        if j:
            tail = z[5:, -j:]
            sm -= tail.sum(1)
            sq -= (tail * tail).sum(1)
            ab -= np.abs(tail).sum(1)
        return np.maximum(sq / count - (sm / count) ** 2, 0), sq / count, ab / count

    var, sq, _ = var_d(0)
    v1, _, line = var_d(1)
    v2, _, _ = var_d(2)
    for i in np.flatnonzero(keep & (frac < 1)):
        a = b[i : i + 6].ravel()
        mask = good[i : i + 6].ravel()
        a = np.where(mask, a, np.median(a[mask]))
        ps[i] = spec(slide(a, 800)[::400]).mean(axis=0)
        var[i] = np.var(a)
        sq[i] = np.mean(a * a)
        d = np.diff(a)
        v1[i] = np.var(d)
        v2[i] = np.var(np.diff(d))
        line[i] = np.mean(np.abs(d))
    edge = [0, 14, 30, 50, 118, 178]
    eps = 1e-12
    power = np.column_stack(
        [ps[:, lo:hi].sum(1) * 0.25 for lo, hi in zip(edge, edge[1:])]
    )
    rel = power / (power.sum(1, keepdims=True) + eps)
    ps /= ps.sum(1, keepdims=True) + eps
    entropy = -(ps * np.log(ps + eps)).sum(1) / np.log(178)
    mob = np.sqrt(v1 / (var + eps))
    comp = np.sqrt(v2 / (v1 + eps)) / (mob + eps)
    res = np.c_[
        np.stack([np.log1p(power), rel], axis=2).reshape(n, 10),
        entropy,
        mob,
        comp,
        np.sqrt(var),
        np.sqrt(sq),
        line,
    ]
    res[~keep] = np.nan
    return res, q


def oxygen(v, n):
    # exact quantiles in the original sample grid, using sorted integer ADC levels per block
    v = v[: (n + 5) * 2000].astype(float)
    ok = (v >= 50) & (v <= 100) & np.isfinite(v)
    b = v.reshape(-1, 2000)
    mask = ok.reshape(-1, 2000)
    out = []
    level, idx = np.unique(v, return_inverse=True)
    byhist = len(level) <= 1600
    if byhist:
        bins = idx.reshape(-1, 2000) + np.arange(len(b))[:, None] * len(level)
        h = np.bincount(bins[mask], minlength=len(b) * len(level)).reshape(len(b), -1)
        h = np.vstack(
            [np.zeros((1, len(level)), np.int32), h.cumsum(0, dtype=np.int32)]
        )
    a = np.where(mask, b, 0)
    j = np.arange(2000)[None, :] / 200

    def avg(arr, d):
        return arr.sum(1) / np.maximum(d, 1)

    for k in (1, 3, 6):

        def w(x):
            return slide(x, k)[6 - k :]

        N = w(mask.sum(1))
        d = N.sum(1)
        V = w(a.sum(1))
        mean = avg(V, d)
        second = avg(w((a * a).sum(1)), d)
        delta = np.arange(k) * 10
        st = w((mask * j).sum(1))
        tm = avg(st + delta * N, d)
        tx = avg(w((a * j).sum(1)) + delta * V, d)
        tt = avg(w((mask * j * j).sum(1)) + 2 * delta * st + delta**2 * N, d)
        slope = (tx - mean * tm) / np.maximum(tt - tm * tm, 1e-10)
        num = w(((b < 90) & mask).sum(1)).sum(1)
        area = w((np.maximum(90 - b, 0) * mask).sum(1)).sum(1) / 200
        first = w(np.where(mask.any(1), b[np.arange(len(b)), mask.argmax(1)], np.nan))
        last = w(
            np.where(
                mask.any(1),
                b[np.arange(len(b)), 1999 - mask[:, ::-1].argmax(1)],
                np.nan,
            )
        )
        drop = (
            first[np.arange(n), np.isfinite(first).argmax(1)]
            - last[np.arange(n), k - 1 - np.isfinite(last[:, ::-1]).argmax(1)]
        )
        if byhist:
            counts = (h[6:] - h[6 - k : len(h) - k]).cumsum(1, dtype=np.int32)

            def quant(p):
                target = p * np.maximum(d - 1, 0)
                base = target.astype(int)
                lo = (counts > base[:, None]).argmax(1)
                hi = (counts > np.ceil(target)[:, None]).argmax(1)
                return level[lo] + (target - base) * (level[hi] - level[lo])

            low, high, med, p10 = [quant(p) for p in (0, 1, 0.5, 0.1)]
        else:
            fixed = slide(np.where(ok, v, np.nan), k * 2000)[(6 - k) * 2000 :: 2000]
            vals = []
            for start in range(0, n, 128):
                vals.append(
                    np.nanquantile(fixed[start : start + 128], [0, 1, 0.5, 0.1], axis=1)
                )
            low, high, med, p10 = np.hstack(vals)
        x = np.c_[
            mean,
            low,
            high,
            np.sqrt(np.maximum(0, second - mean * mean)),
            slope,
            area,
            high - low,
            med,
            p10,
            drop,
            num / np.maximum(d, 1),
        ]
        x[d < k * 1000] = np.nan
        out.append(x)
    return np.hstack(out), d / 12000


def external_spectrum(v, fs, n):
    w = get_window("hann", 4 * fs)
    frames = slide(v[: (n + 5) * 10 * fs].astype(float), len(w))[:: 2 * fs]
    sp = np.empty((len(frames), 178))
    for a in range(0, len(sp), 512):
        z = frames[a : a + 512]
        sp[a : a + 512] = (
            np.abs(fft.rfft((z - z.mean(1, keepdims=True)) * w, axis=1)[:, 2:180]) ** 2
        )
    ps = slide(sp, 29, axis=0)[::5].mean(axis=-1)
    po = np.column_stack(
        [
            ps[:, a:b].sum(1)
            for a, b in [(0, 14), (14, 30), (30, 50), (50, 118), (118, 178)]
        ]
    )
    q = ps / np.maximum(1e-18, ps.sum(1, keepdims=True))
    return np.c_[po, -(q * np.log(q + 1e-12)).sum(1) / np.log(178)]


def night(left, right, spo2, fs=200, oxygen_fs=200):
    """Central EEG leads, saturation in percent, integer sample rates in Hz.
    Use None for the missing left lead. Truncate to common complete seconds.
    """
    if fs not in (128, 200, 256) or oxygen_fs not in (4, 8, 200):
        raise ValueError("Unsupported sampling grid")
    length = min(len(right) // fs, len(spo2) // oxygen_fs)
    if left is not None:
        length = min(length, len(left) // fs)
    times = np.arange(60, length - 59, 10)
    n = len(times)
    if not n:
        raise ValueError("Need at least 120 seconds")
    x = np.full((n, 131), np.nan, dtype="f")
    raw = np.full((n, 2, 6), np.nan)
    for i, v in enumerate((left, right)):
        if v is None:
            continue
        offset = 32 + 16 * i
        if fs == 200:
            x[:, offset : offset + 16] = eeg(np.asarray(v), n)[0]
            a = x[:, offset : offset + 16].astype(float)
            raw[:, i, :5] = np.expm1(a[:, :10:2])
            raw[:, i, 5] = a[:, 10]
        else:
            r = external_spectrum(np.asarray(v), fs, n)
            raw[:, i] = r
            x[:, offset + np.array([1, 3, 5, 7])] = r[:, :4] / np.maximum(
                r[:, :4].sum(1, keepdims=True), 1e-14
            )
    x[:, 96:129], x[:, 130] = oxygen(np.repeat(spo2, 200 // oxygen_fs), n)
    return times, feature_matrix(x, raw), inputs(x)
