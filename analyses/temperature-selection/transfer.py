"""Does a high voting score on one 16-sample block predict a high score on the other?"""

from pathlib import Path
import csv, numpy as np

root = Path(__file__).resolve().parent
data = list(csv.DictReader((root / "votes.csv").open()))


def block(key):
    a = np.array(
        [
            [float(r[key]) for r in data if r["setting"] == f"T{i / 10:.1f}"]
            for i in range(1, 15)
        ]
    )
    assert a.shape == (14, 200)
    return a


a, b = block("vote1"), block("vote2")
assert np.array_equal((a + b) / 2, block("score"))
assert np.isin(a, [0, 1]).all() and np.isin(b, [0, 1]).all()
rng = np.random.default_rng(437)
idx = rng.integers(0, 200, size=(10000, 200))
for k in (14, 10, 8):
    print("grid through", k / 10)

    def both(x, y):
        x, y = x[:k], y[:k]
        winners = x == x.max(0)
        out = (y * winners).sum(0) / winners.sum(0)
        print(
            "max, other, uniform, fixed .6, any win, all win",
            x.max(0).mean(),
            out.mean(),
            y.mean(),
            y[5].mean(),
            x.any(0).sum(),
            x.all(0).sum(),
        )
        return out

    out = (both(a, b) + both(b, a)) / 2
    v = (a[:k] + b[:k]) / 2
    print("paired oracle, transfer", v.max(0).mean(), out.mean())
    for label, w in [("uniform", v.mean(0)), ("fixed", v[5])]:
        diff = out - w
        print(
            label, w.mean(), diff.mean(), np.quantile(diff[idx].mean(1), [0.025, 0.975])
        )
levels = np.array([int(r["level"]) for r in data if r["setting"] == "T0.1"])


def weights(x):
    w = x == x.max(0)
    return w / w.sum(0)


wa, wb = weights(a), weights(b)


def evaluate(p):
    return ((wa[:, p] * b + wb[:, p] * a).sum(0) / 2).mean()


ids = np.arange(200)
rng = np.random.default_rng(2137)
expected = 0
for level in range(1, 6):
    i = levels == level
    assert i.sum() == 40
    expected += (
        wa[:, i].mean(1) @ b[:, i].mean(1) + wb[:, i].mean(1) @ a[:, i].mean(1)
    ) / 10
values = []
for t in range(9999):
    p = ids.copy()
    for level in range(1, 6):
        i = levels == level
        p[i] = rng.permutation(p[i])
    values.append(evaluate(p))
print(
    "same problem, expected after shuffling within level, shuffled quantiles",
    evaluate(ids),
    expected,
    np.quantile(values, [0.025, 0.5, 0.975]),
)
print("strictly different problems within level", (40 * expected - evaluate(ids)) / 39)
