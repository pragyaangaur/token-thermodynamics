"""Does the retrospective policy search depend on the voting tie rule?

Each row in ties.csv describes one block of 16 saved completions. No candidate
means zero credit. Uniform scoring averages over co-leading clusters, using
integer units so that ties between training policies are exact.
"""

import csv, math
from pathlib import Path
import numpy as np

base = Path(__file__).resolve().parent
rows = list(csv.DictReader((base / "ties.csv").open()))
reference = list(csv.DictReader((base / "votes.csv").open()))
source = {(r["setting"], int(r["index"])): r for r in reference}
assert len(rows) == 6000 and len(source) == 3000
scale = math.lcm(*range(1, 17))
labels = [f"T{i / 10:.1f}" for i in range(1, 15)] + ["melt_question"]
observations = np.full((3, len(labels), 200, 2), -1, dtype=np.int64)
nties = np.zeros(len(labels), dtype=int)
for row in rows:
    k = row["setting"]
    q = labels.index(k)
    i = int(row["index"])
    b = int(row["block"])
    n, correct, size, first, reverse = [
        int(row[col])
        for col in ["leaders", "leaders_correct", "leader_size", "first", "reverse"]
    ]
    assert 0 <= correct <= n <= 16 and size * n <= 16 and (size == 0) == (n == 0)
    assert first == float(source[k, i][f"vote{b}"])
    assert first in (0, 1) and reverse in (0, 1)
    assert (observations[:, q, i, b - 1] == -1).all()
    nties[q] += n > 1
    observations[:, q, i, b - 1] = [
        scale * first,
        scale * reverse,
        scale * correct // max(n, 1),
    ]
assert (observations >= 0).all() and not observations[:, 14:].any()
z = np.log(
    np.array([float(source["melt_question", i]["temperature"]) for i in range(200)])
)
splits = np.random.default_rng(20261227).permutation(200) % 5
temps = np.arange(1, 15) / 10
slopes = [0, 1, -1, 2, -2, 4, -4, 8, -8]


def score(train, test, data):
    policies = [a * np.exp(b * (z - z[train].mean())) for b in slopes for a in temps]
    index = np.argmin(
        np.abs(np.array(policies)[:, :, None] - temps[None, None, :]), axis=2
    )
    values = data[index, np.arange(200)]
    assert np.array_equal(values[:14], data)
    totals = values[:, train].sum(axis=1)
    fixed = totals[:14].argmax()
    winner = totals.argmax()
    return (fixed, winner, values[fixed, test].sum(), values[winner, test].sum())


print(
    "0.6 tied blocks, reversed decisions changed",
    nties[5],
    np.count_nonzero(observations[0, 5] != observations[1, 5]),
)
for label, values in zip(["first", "reverse", "uniform"], observations):
    data = values[:14].sum(axis=2)
    rates = data.sum(axis=1) / (400 * scale)
    print(label, "grid scores (%)", np.round(100 * rates, 4))
    fixed_sum = adaptive_sum = 0
    for j in range(5):
        fixed, chosen, fx, ad = score(splits != j, splits == j, data)
        fixed_sum += fx
        adaptive_sum += ad
        print(
            "fold, fixed, anchor, slope",
            j,
            temps[fixed],
            temps[chosen % 14],
            slopes[chosen // 14],
        )
    print(
        "pooled held-out % constant and adaptive",
        np.round(np.array([fixed_sum, adaptive_sum]) / (4 * scale), 4),
    )
