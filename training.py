"""Fit the nine neural networks, training reference and selective correction."""

import random, time, json
import numpy as np, torch, xgboost as xgb
from scipy.special import logit
from torch import nn
import torch.nn.functional as TF
from onsetalign import WEIGHTS as M, ROOT, Net, correction_inputs, profile, level


def make_reference(matrices):
    bands = [[] for _ in range(6)]
    for x in matrices:
        x = x[:, :11]
        for j in range(30, len(x), 30):
            if j > 180 and j % 180:
                continue
            bands[min(5, j // 30 - 1)].append(profile(x[max(0, j - 180) : j]))
    ref = {"bands": []}
    for block in bands:
        a = np.array(block)
        mu = a.mean(0)
        std = a.std(0).clip(1e-6)
        z = (a - mu) / std
        w, v = np.linalg.eigh(z.T @ z / len(a))
        P = v / (np.sqrt(w + 0.002)[None, :] * std[:, None])
        p = dict(mu=mu.tolist(), P=P.tolist())
        d = level(p, a)
        p["breaks"] = np.quantile(a[:, 2], [0.25, 0.50, 0.75, 0.9]).tolist()
        grp = np.searchsorted(p["breaks"], a[:, 2])
        p["limits"] = [
            np.quantile(d[grp == j], [0.90, 0.99]).tolist() for j in range(5)
        ]
        ref["bands"].append(p)

    return ref


def cost(pred, t, aux):
    yy = t[:, :, :9]
    keep = (yy >= 0).float()
    b = TF.binary_cross_entropy_with_logits(
        pred[:, :, :9], yy.clamp_min(0), reduction="none"
    )
    loss = (b * keep).sum((0, 1)) / (keep.sum((0, 1)).clamp_min(1))
    q = loss[0]
    if not aux:
        return q, q
    timing = (
        -TF.log_softmax(pred[:, :, 9:], -1)
        .gather(2, t[:, :, 9:].clamp_min(0).long())
        .squeeze(-1)
    )
    on = yy[:, :, 0] == 1
    loss = (
        q
        + 0.14 * loss[1:6].sum()
        + 0.06 * loss[6:].sum()
        + 0.045 * (timing * on).sum() / on.sum().clamp_min(1)
    )
    return loss, q


def batch(pool, ix, k):
    t = max(len(pool[i][0]) for i in ix)
    x = torch.zeros(len(ix), t, k)
    y = torch.full((len(ix), t, 10), -1.0)
    for j, i in enumerate(ix):
        a, b = pool[i]
        x[j, : len(a)] = a[:, :k]
        y[j, : len(a)] = b
    return x, y


EPOCHS = 14


def train(pool, plan):
    name, k, seed, aux = plan
    dest = M / (name + ".pt")
    if dest.exists():
        return
    s = 18381 + seed * 112
    torch.manual_seed(s)
    model = Net(k, seed)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.012)
    order = sorted(range(len(pool)), key=lambda i: len(pool[i][0]))
    rng = random.Random(s)
    for ep in range(EPOCHS):
        lr = 0.00025 + 0.00275 * 0.5 * (1 + np.cos(np.pi * ep / (EPOCHS - 1)))
        for g in opt.param_groups:
            g["lr"] = lr
        temp = order.copy()
        for j in range(0, len(order), 48):
            u = temp[j : j + 48]
            rng.shuffle(u)
            temp[j : j + 48] = u
        batches = [temp[j : j + 6] for j in range(0, len(temp), 6)]
        rng.shuffle(batches)
        model.train()
        start = time.perf_counter()
        losses = []
        for it, ix in enumerate(batches):
            x, y = batch(pool, ix, k)
            opt.zero_grad(set_to_none=True)
            loss, q = cost(model(x), y, aux)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(q.detach()))

        print(
            name,
            ep + 1,
            round(np.mean(losses), 6),
            round(time.perf_counter() - start, 2),
        )
        assert np.isfinite(losses).all()
        if ep in (9, 13):
            path = M / (name + ("_10" if ep == 9 else "") + ".pt")
            tmp = path.with_suffix(".tmp")
            torch.save(model.state_dict(), tmp)
            tmp.replace(path)


# Column numbers in the 38-input correction, not in the signal feature matrix.
DROP = {
    "full": [],
    "oxygen": list(range(19, 30)),
    "cycle": list(range(30, 38)),
    "groups": list(range(12, 19)),
    "auxiliary": [*range(1, 12), 17, 18, 34],
}


def fit_correction(records, single=False, omit="full"):
    """Records are (feature matrix, ten-column target) pairs, one per night."""
    features = []
    margins = []
    labels = []
    for x, y in records:
        a, z = correction_inputs(x)
        ix = z > logit(0.14)
        features.append(a[ix])
        margins.append(z[ix])
        labels.append(y[ix, 0])
    cols = sorted(set(range(38)) - set(DROP[omit]))
    d = xgb.DMatrix(
        np.vstack(features)[:, cols],
        label=np.concatenate(labels),
        base_margin=np.concatenate(margins),
        nthread=2,
    )
    prefix = ("one_" if single else "") + ("" if omit == "full" else omit + "_")
    for seed in [187, 188, 189]:
        model = xgb.train(
            dict(
                objective="binary:logistic",
                tree_method="hist",
                max_depth=4,
                eta=0.045,
                subsample=0.84,
                colsample_bytree=0.75,
                min_child_weight=90,
                reg_lambda=20,
                nthread=2,
                seed=seed,
            ),
            d,
            150,
        )
        model.save_model(M / f"{prefix}correction{seed}.ubj")


def fit(records, masked_records=None):
    """Prepare matrices per night before calling. Mask the first lead before feature extraction."""
    M.mkdir(exist_ok=True)
    pool = [
        (
            torch.as_tensor(x, dtype=torch.float32),
            torch.as_tensor(y, dtype=torch.float32),
        )
        for x, y in records
    ]
    for x, y in pool:
        if x.shape[1] != 107 or y.shape != (len(x), 10):
            raise ValueError("Expected 107 inputs and 10 targets")
    for tag, k in zip("OFR", [49, 82, 107]):
        for seed in range(3):
            train(pool, (tag + str(seed), k, seed, True))
    (ROOT / "reference.json").write_text(
        json.dumps(make_reference([x for x, _ in records]))
    )
    fit_correction(records)
    if masked_records is not None:
        fit_correction(masked_records, single=True)


def corrected_by_seed(matrix, single=False, omit="full"):
    """Use paired seeds for the omission analysis. 'network' returns one uncorrected stream."""
    from scipy.special import expit

    a, z = correction_inputs(matrix)
    if omit == "network":
        return expit(z)[None, :]
    x = np.ascontiguousarray(a[:, sorted(set(range(38)) - set(DROP[omit]))])
    prefix = ("one_" if single else "") + ("" if omit == "full" else omit + "_")
    out = []
    for seed in [187, 188, 189]:
        m = xgb.Booster(params={"nthread": 2})
        m.load_model(M / f"{prefix}correction{seed}.ubj")
        h = m.inplace_predict(x, base_margin=z, predict_type="margin")
        out.append(expit(np.where(z > logit(0.14), h, z)))
    return np.stack(out)
