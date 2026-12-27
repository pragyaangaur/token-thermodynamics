"""Retrospective check for success-dependent fallback in the two-block comparison.

Use the selection block only to form strata. The other block supplies the scores.
"""

from pathlib import Path
import csv
import numpy as np

base = Path(__file__).resolve().parent
rows = list(csv.DictReader((base / "votes.csv").open()))


def col(k, x):
    r = [t for t in rows if t["setting"] == f"T{k / 10:.1f}"]
    assert [int(t["index"]) for t in r] == list(range(200))
    return np.array([float(t[x]) for t in r])


a, b = [np.array([col(i, k) for i in range(1, 15)]) for k in ("vote1", "vote2")]
levels = col(1, "level")
assert len(levels) == 200
rng = np.random.default_rng(10081)


def compare(x, y, g):
    wins = x.sum(0)
    w = x / np.maximum(wins, 1)
    w[:, wins == 0] = 1 / len(x)
    own = (w * y).sum(0)
    groups = {}
    for i in range(200):
        if g != "level" and wins[i] == 0:
            continue
        key = (levels[i], wins[i] if g == "count" else 0)
        groups.setdefault(key, []).append(i)
    result = np.zeros((200, 5))
    perm = np.zeros(9999)
    for indices in groups.values():
        n = len(indices)
        if n < 2:
            continue
        v = w[:, indices].T @ y[:, indices]
        diagonal = np.diag(v)
        assert np.allclose(diagonal, own[indices])
        result[indices] = np.column_stack(
            (
                np.ones(n),
                diagonal,
                (v.sum(0) - diagonal) / (n - 1),
                y[5, indices],
                y[:, indices].mean(0),
            )
        )
        j = rng.permuted(np.broadcast_to(np.arange(n), (len(perm), n)), axis=1)
        perm += v[j, np.arange(n)].sum(1)
    return result, perm


for k in [14, 10, 8]:
    print("grid", k, "fallback", *(sum(x[:k].sum(0) == 0) for x in [a, b]))
    for g in ["level", "success", "count"]:
        first, u = compare(a[:k], b[:k], g)
        second, v = compare(b[:k], a[:k], g)
        score = first + second
        total = score[:, 0].sum()
        same, other, fixed, flat = score[:, 1:].sum(0) / total
        print(
            g,
            "eligible directions",
            int(first[:, 0].sum()),
            int(second[:, 0].sum()),
            "distinct problems",
            sum(score[:, 0] > 0),
        )
        print(
            "own, peers excluding self, 0.6, uniform, difference, permutation quantiles with self",
            np.round(
                [
                    same,
                    other,
                    fixed,
                    flat,
                    same - other,
                    *np.quantile((u + v) / total, [0.025, 0.5, 0.975]),
                ],
                6,
            ),
        )

# Hold both recipient and donor eligibility fixed. Pool the two directions by
# number of eligible recipients, as above. Each donor pool excludes self.
for k in (14, 10, 8):
    rows_fixed = []
    for x, y in [(a[:k], b[:k]), (b[:k], a[:k])]:
        wins = x.sum(0)
        eligible = np.array(
            [
                wins[i] > 0 and ((levels == levels[i]) & (wins == wins[i])).sum() >= 2
                for i in range(200)
            ]
        )
        w = x / np.maximum(wins, 1)
        for i in np.flatnonzero(eligible):
            peers = eligible & (levels == levels[i])
            peers[i] = False
            matched = peers & (wins == wins[i])
            assert matched.sum() >= 1
            own = w[:, i] @ y[:, i]
            rows_fixed.append(
                [
                    own,
                    w[:, peers].mean(1) @ y[:, i],
                    w[:, matched].mean(1) @ y[:, i],
                    y[5, i],
                ]
            )
    s = np.array(rows_fixed).mean(0)
    print(
        "fixed sample",
        k,
        len(rows_fixed),
        "own, level, level and count, 0.6, gaps in points",
        np.round(100 * np.array([*s, s[0] - s[1], s[0] - s[2]]), 6),
    )
