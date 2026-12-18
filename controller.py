"""Causal shared allocation. Call tick once per ten seconds with all currently active beds."""

from collections import deque
from bisect import bisect_left, insort
import numpy as np


class SharedController:
    def __init__(self, params):
        self.cfg = params
        self.history = {}
        self.last = {}
        self.count = {}
        self.total = 0
        self.paid = 0.0
        self.ticks = 0
        self.time = -1

    def tick(self, slots):
        """slots = list of (integer bed id, risk score, local reference). Use a fresh ID for each recording."""
        self.time += 1
        n = len(slots)
        self.ticks += n
        if len({i for i, _, _ in slots}) != n:
            raise ValueError("duplicate bed")
        p = self.cfg["control"]
        base = self.cfg["params"]["false_share"]
        floor, quota, reserve, early, pen = self.cfg["coverage"]
        available = self.ticks / 360 + 0.75 * n
        todo = []
        for i, x, u in slots:
            if not np.isfinite(x) or not 0 <= x <= 1 or not np.isfinite(u):
                raise ValueError("invalid input")
            hist, buf = self.history.setdefault(i, (deque(), []))
            self.count.setdefault(i, 0)
            if self.time - self.last.get(i, -3) >= 3:
                top = (
                    max(hist[-1], hist[-2])
                    if len(hist) > 1
                    else (hist[-1] if hist else x)
                )
                fall = max(0, top - x)
                value = x - 0.25 * (u - p["base"]) - fall
                slack = np.inf
                if x >= p["bottom"]:
                    slack = float(
                        np.interp(
                            value, [p["bottom"], p["base"], p["top"]], [1, 0.5, 0]
                        )
                    )
                if (
                    len(hist) >= 30
                    and self.count[i] < quota
                    and fall == 0
                    and x >= floor + early * max(0, 1 - self.time / 720)
                ):
                    pos = 0.99 * (len(buf) - 1)
                    j = int(pos)
                    q = buf[j] + (pos - j) * (buf[j + 1] - buf[j])
                    if x >= q:
                        slack = min(slack, reserve)
                if slack <= 1:
                    todo.append((value, i, x, slack))
            if len(hist) >= 360:
                buf.pop(bisect_left(buf, hist.popleft()))
            hist.append(x)
            insort(buf, x)
        alarms = []
        for pr, i, x, slack in sorted(todo, reverse=True):
            extra = max(0, 1 - x - base)
            cost = base + 0.5 * extra
            if (
                len(self.history) > 1
                and self.count[i] >= 5
                and self.count[i] * 2 >= self.total
            ):
                cost += pen * extra
            if available - max(cost, n * slack) >= self.paid:
                self.total += 1
                self.count[i] += 1
                self.paid += cost
                self.last[i] = self.time
                alarms.append(i)
        return alarms
