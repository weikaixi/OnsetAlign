"""Feature transformations, temporal ensemble, correction and shared inference."""

from pathlib import Path
import numpy as np, torch, warnings
from torch import nn
import torch.nn.functional as TF
import xgboost as xgb
from scipy.special import expit, logit
import argparse, csv

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "weights"
torch.set_num_threads(2)


def lag(a, k):
    v = np.full_like(a, np.nan)
    v[k:] = a[:-k]
    return v


def mean(a, k):
    # sum in double precision. Left-aligned padding is ignored.
    def rolling(x):
        c = np.r_[0, np.cumsum(x, dtype=float)]
        return c[1:] - c[np.maximum(0, np.arange(1, len(x) + 1) - k)]

    tot = rolling(np.isfinite(a))
    return rolling(np.where(np.isfinite(a), a, 0)) / np.maximum(tot, 1)


def sd(x, k):
    return np.sqrt(np.maximum(mean(x * x, k) - mean(x, k) ** 2, 0))


def inp(X):
    # A common scale independent of other patients and of the rest of the night.
    o = X[:, 96:129].astype(float)
    u = o[:, 0]
    dv = u - lag(u, 1)
    O = [
        (u - 94) / 3,
        o[:, 3],
        o[:, 4] * 6,
        o[:, 6] / 2,
        o[:, 9] / 2,
        (u - o[:, 1]),
        o[:, 2] - u,
        (u - o[:, 7]) * 2,
        (u - o[:, 8]),
        dv / 2,
        dv - o[:, 4] * 10,
        (1 - X[:, 130]) * 3,
        ~np.isfinite(u),
    ]
    for i in (11, 22):
        O.extend(
            [
                (u - o[:, i]) / 2,
                o[:, i + 3],
                o[:, i + 4] * 10,
                o[:, i + 6] / 4,
                o[:, i + 9] / 3,
            ]
        )
    for k in [12, 60, 180]:
        a = mean(u, k)
        s = sd(u, k)
        O.extend(
            [
                (u - a) / (s + 0.5),
                np.log1p(s),
                mean(np.abs(dv), k),
                mean(np.isfinite(u), k),
            ]
        )
    # Local period from recent signal, 30 to 130 seconds, no centered filters.
    ac = []
    d = np.clip(dv, -4, 4)
    for k in range(3, 14):
        b = lag(d, k)
        ac.append(
            mean(d * b, 36)
            / np.sqrt((mean(d * d, 36) + 0.08) * (mean(b * b, 36) + 0.08))
        )
    rho = np.stack(ac, 1).clip(-1, 1)
    O.extend([*rho.T, np.max(rho, 1), np.std(rho, 1), (np.argmax(rho, 1) - 4) / 4])
    a = X[:, 32:64].reshape(-1, 2, 16)[:, :, [1, 3, 5, 7]].astype(float)
    a = a / np.maximum(a.sum(2, keepdims=True), 1e-7)
    loga = np.log(np.maximum(a, 0.001))
    clr = loga - loga.mean(2, keepdims=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        avg = np.nanmean(clr, axis=1)
    E = [np.isfinite(a[:, :, 0]).mean(1), *avg.T, *np.abs(clr[:, 0] - clr[:, 1]).T]
    for b in avg.T:
        E.extend([b - lag(b, 1), b - lag(b, 3)])
        for k in [18, 90]:
            s = sd(b, k)
            E.extend([(b - mean(b, k)) / (s + 0.15), s])

    def clean(a):
        return np.nan_to_num(np.column_stack(a), nan=0.0).clip(-5, 5).astype("f")

    return clean(O), clean(E)


def changes(raw):
    # Raw absolute levels never enter the classifier. Ratios are invariant to a constant linear EEG gain.
    po = raw[:, :, :5].copy()
    po[po.sum(-1) <= 0] = np.nan
    z = np.log(np.where(po > 0, po, np.nan))
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        q = np.nanmean(z, 1)
        for x in q.T:
            m = mean(x, 36)
            std = sd(x, 36)
            delta = x - lag(x, 1)
            out.extend([2 * delta, (x - m) / (0.25 + std), sd(delta, 24) * 2])
        out.extend(
            [
                np.nanmean(z[:, :, 4] - z[:, :, 3], 1) * 0.4,
                (np.nanmean(raw[:, :, 5], 1) - 0.65) * 5,
            ]
        )
        # Net changes of overlapping minute summaries rather than isolated ten-second power.
        for f in [po[:, :, :2].sum(-1), po[:, :, 2:4].sum(-1), po[:, :, 4]]:
            d = (f - lag(f, 1)) / np.maximum(1e-14, f + lag(f, 1))
            out.extend([np.nanmean(d, 1) * 6, np.abs(d[:, 1] - d[:, 0]) * 4])
        b = np.nanmean(raw[:, :, 5], 1)
        out.extend([(b - lag(b, 1)) * 12, (b - mean(b, 30)) * 7])
    return np.nan_to_num(np.column_stack(out), nan=0.0).clip(-5, 5).astype("f")


class Block(nn.Module):
    def __init__(self, w, d):
        super().__init__()
        self.d = d
        self.ln = nn.LayerNorm(w)
        self.mix = nn.Linear(w * 3, w)
        self.lin = nn.Linear(w, w)
        self.drop = nn.Dropout(0.1)

    def forward(self, x):
        z = self.ln(x)
        a = TF.pad(z, (0, 0, self.d, 0))[:, : z.size(1)]
        b = TF.pad(a, (0, 0, self.d, 0))[:, : z.size(1)]
        u = self.mix(torch.cat([z, a, b], -1))
        return x + self.drop(self.lin(TF.silu(u)))


class Net(nn.Module):
    def __init__(self, inc, seed=0):
        super().__init__()
        w = 32
        dil = [1, 2, 4, 8, 16, 32, 1] if seed != 1 else [1, 2, 3, 6, 12, 24, 1]
        self.layers = nn.Sequential(
            nn.Linear(inc, w),
            *[Block(w, d) for d in dil],
            nn.LayerNorm(w),
            nn.Linear(w, 12),
        )

    def forward(self, x):
        return self.layers(x)


# Trained features are 49 oximetry, 33 EEG and 25 expanded EEG variables.
def feature_matrix(x131, raw):
    o, e = inp(x131)
    return np.column_stack([o, e, changes(raw)])


def correction_features(v, o):
    a = v.mean(1)
    m = a.mean(0)
    q = m[:, 0]
    z = logit(q.clip(0.0001, 0.9999))
    cols = [
        *m.T,
        *a[:, :, 0],
        a[1, :, 0] - a[0, :, 0],
        a[2, :, 0] - a[0, :, 0],
        a[2, :, 4] - a[0, :, 4],
        a[1, :, 6] - a[0, :, 6],
    ]
    cols.extend([*o[:, [0, 1, 2, 9, 11, 23, 24, 27, 28, 31, 32, 46, 47, 48]].T])
    j = np.argmax(o[:, 35:46], 1) + 3
    idx = np.maximum(0, np.arange(len(q)) - j)
    cols.extend(
        [q[idx], m[idx, 4], q - q[np.maximum(idx - 1, 0)], o[:, 0] - o[idx, 0], j]
    )
    return np.column_stack(cols).astype("f"), z


@torch.inference_mode()
def correction_inputs(matrix):
    matrix = np.ascontiguousarray(matrix, dtype="f")
    if matrix.ndim != 2 or matrix.shape[1] != 107 or not np.isfinite(matrix).all():
        raise ValueError("Expected a finite N by 107 matrix, one night")
    streams = []
    for tag, k in zip("OFR", [49, 82, 107]):
        out = []
        for seed in range(3):
            model = Net(k, seed).eval()
            pair = []
            for suffix in ["_10", ""]:
                model.load_state_dict(
                    torch.load(
                        WEIGHTS / f"{tag}{seed}{suffix}.pt",
                        weights_only=True,
                        map_location="cpu",
                    )
                )
                p = model(torch.from_numpy(matrix[None, :, :k]))[0]
                pair.append(
                    torch.cat([p[:, :9].sigmoid(), p[:, 9:].softmax(1)], 1).numpy()
                )
            out.append(sum(pair) * 0.5)
        streams.append(np.stack(out))
    x, z = correction_features(np.stack(streams), matrix[:, :49])
    return x, z


def predict(matrix, single):
    x, z = correction_inputs(matrix)
    scores = []
    for seed in [187, 188, 189]:
        model = xgb.Booster(params={"nthread": 2})
        model.load_model(
            WEIGHTS / (("one_" if single else "") + f"correction{seed}.ubj")
        )
        h = model.inplace_predict(x, base_margin=z, predict_type="margin")
        scores.append(expit(np.where(z > logit(0.14), h, z)))
    return np.mean(scores, axis=0)


import json


def profile(a):
    # Per 10-second mean, range and within-window changes from the oxygen stream
    a = np.asarray(a, dtype=float)
    x = a[:, 0]
    d = a[:, 9]
    r = a[:, 3]
    return np.array(
        [
            x.mean(),
            x.std(),
            np.abs(d).mean(),
            r.mean(),
            r.std(),
            (r < 0.01).mean(),
            np.abs(a[:, 4]).mean(),
            np.abs(a[:, 2]).mean(),
            np.abs(a[:, 7]).mean(),
            np.abs(a[:, 5]).mean(),
            np.abs(a[:, 6]).mean(),
            np.abs(a[:, 10]).mean(),
            (np.abs(d) < 0.01).mean(),
            np.abs(a[:, 1]).mean(),
        ]
    )


def level(q, x):
    mu = np.asarray(q["mu"])
    P = np.asarray(q["P"])
    return np.linalg.norm((x - mu) @ P, axis=-1)


def dissimilarity(q, history):
    if len(history) < 30:
        return 0.5
    b = q["bands"][min(5, len(history) // 30 - 1)]
    x = profile(history)
    d = level(b, x)
    lo, hi = b["limits"][int(np.searchsorted(b["breaks"], x[2]))]
    return float(np.clip((d - lo) / (hi - lo), 0, 1))


def rolling_distance(q, X):
    out = np.zeros(len(X))
    for j in range(0, len(X), 30):
        out[j : j + 30] = dissimilarity(q, X[max(0, j - 180) : j])
    return out


from controller import SharedController
from settings import SETTINGS

P = SETTINGS["OnsetAlign"]


def prepare(x, d, config=P):
    x = np.asarray(x, dtype=float)
    p = config["local"]
    b = p["base"]
    u = b + d * (p["guard"] - b)
    for i in range(90, len(x)):
        h = x[max(0, i - 360) : i]
        a, c = np.quantile(h, [0.95, 0.99])
        u[i] = min(u[i], max(p["floor"], c))
        if i >= 180 and h.max() < b and a >= p["high"]:
            u[i] = min(u[i], p["plateau"])
    return np.column_stack((x, u, d))


def pool(streams, config=P):
    model = SharedController(config)
    for t in range(max(map(len, streams))):
        slots = [
            (i, float(a[t, 0]), float(a[t, 1]))
            for i, a in enumerate(streams)
            if t < len(a)
        ]
        alarm = set(model.tick(slots))
        for i, x, u in slots:
            yield (i + 1, 60 + 10 * t, x, float(streams[i][t, 2]), u, int(i in alarm))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output")
    parser.add_argument("inputs", nargs="+", help="One .npy matrix per bed")
    parser.add_argument(
        "--single", action="store_true", help="First lead masked in these recordings"
    )
    args = parser.parse_args()
    ref = json.loads((ROOT / "reference.json").read_text())
    streams = []
    for path in args.inputs:
        x = np.load(path, allow_pickle=False)
        streams.append(prepare(predict(x, args.single), rolling_distance(ref, x)))
    with open(args.output, "x", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "bed",
                "decision_s",
                "score",
                "oxygen_distance",
                "local_reference",
                "alarm",
            ]
        )
        w.writerows(pool(streams))
