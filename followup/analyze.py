"""Run with Python 3 and NumPy from any directory. Intervals are descriptive."""

import csv
import gzip
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
rng = np.random.default_rng(20261227)


def rows(batch):
    with gzip.open(root / f"batch{batch}.csv.gz", "rt") as f:
        return list(csv.DictReader(f))


def interval(values):
    x = np.array(values, dtype=float)
    means = rng.choice(x, (10000, len(x))).mean(axis=1)
    return np.round([x.mean(), *np.quantile(means, [0.025, 0.975])], 5)


data = rows(1) + rows(2)
index = {
    (int(r["problem"]), round(float(r["temperature"]) * 10), int(r["repeat"])): r
    for r in data
}
assert len(index) == len(data) == 6200
assert all(len({index[i, t, 0]["m0"] for t in range(16)}) == 1 for i in range(200))


def calc(i, t, last=31, clean=False):
    a = [index[i, t, j] for j in range(2 if t else 1)]
    if any(int(r["length"]) <= last or (clean and int(r["repeat4"])) for r in a):
        return np.nan
    return np.mean(
        [np.log([float(r[f"m{k}"]) for k in range(1, last + 1)]).mean() for r in a]
    )


def grid(last=31, clean=False):
    return np.array([[calc(i, t, last, clean) for i in range(200)] for t in range(16)])


means = grid()
full = np.isfinite(means).all(0)
early = grid(8)
clean = grid(clean=True)
print("complete across all settings", sum(full))
for t in range(16):
    a = [r for (i, temp, j), r in index.items() if temp == t]
    d = means[t] - means[0]
    delta = d[np.isfinite(d)]
    print(
        t / 10,
        "survive at 31,95",
        *[sum(int(r["length"]) > k for r in a) for k in (31, 95)],
        "cap",
        sum(r["stop"] == "cap" for r in a),
        "repeated",
        sum(int(r["repeat4"]) for r in a),
        "paired n",
        len(delta),
        "ratio 95%",
        np.exp(interval(delta)).round(4),
        "all settings",
        round(np.exp(np.mean(d[full])), 4),
        "early",
        round(np.exp(np.nanmean(early[t] - early[0])), 4),
        "no repeated 4-gram",
        round(np.exp(np.nanmean(clean[t] - clean[0])), 4),
    )
