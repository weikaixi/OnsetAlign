"""Training annotations and event denominators. Times are in seconds."""

import numpy as np


def targets(times, starts, ends, stages=None):
    """Stage at the decision (last stage before t), W/N1/N2/N3/REM = 0..4, unknown = -1."""
    t = np.asarray(times)
    s = np.sort(np.asarray(starts, dtype=float))
    e = np.sort(np.asarray(ends, dtype=float))
    if len(s) != len(e) or np.any(e <= s) or np.any(np.diff(t) <= 0):
        raise ValueError("Check intervals and time order")
    st = np.full(len(t), -1) if stages is None else np.asarray(stages)

    def onset(a, b):
        return np.searchsorted(s, t + a) < np.searchsorted(s, t + b)

    y = onset(30, 60)
    active = np.searchsorted(s, t) > np.searchsorted(e, t, side="right")
    recent = np.searchsorted(s, t) > np.searchsorted(e, t - 300, side="right")
    first = np.r_[s, 0.0][np.searchsorted(s, t + 30)]
    timing = np.where(y, np.floor((first - t - 30) / 10), 0)
    denominator = np.sum(
        np.searchsorted(t, s - 30, side="right")
        > np.searchsorted(t, s - 60, side="right")
    )
    return np.column_stack(
        [
            y,
            onset(-60, -30),
            onset(-30, 0),
            onset(0, 30),
            active,
            np.where(t >= 300, recent, -1),
            *[np.where(st < 0, -1, st == i) for i in (0, 4, 3)],
            timing,
        ]
    ).astype("f"), int(denominator)
