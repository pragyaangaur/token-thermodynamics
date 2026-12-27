"""Retrospective policy comparison. Requires only stored scores, temperatures and MATH levels."""

from pathlib import Path
import csv
import numpy as np

base = Path(__file__).resolve().parent
rows = list(csv.DictReader((base / "votes.csv").open()))


def column(setting, k="score"):
    rr = [r for r in rows if r["setting"] == setting]
    assert [int(r["index"]) for r in rr] == list(range(200))
    return np.array([float(r[k]) for r in rr])


temps = np.arange(1, 15) / 10
scores = np.array([column(f"T{t:.1f}") for t in temps])
x = np.log(column("melt_question", "temperature"))
levels = np.array([int(r["level"]) for r in rows if r["setting"] == "T0.1"])
assert np.array_equal(np.unique(levels, return_counts=True)[1], [40] * 5)
folds = np.random.default_rng(20261227).permutation(200) % 5

beta = np.array([0, 1, -1, 2, -2, 4, -4, 8, -8])


def fit(z, folds, report=False):
    diff = np.zeros(len(z))
    for j in range(5):
        test = folds == j
        centered = z - z[~test].mean()
        policy = temps[None, :, None] * np.exp(beta[:, None, None] * centered)
        # searchsorted chooses the lower bin on a tie
        which = np.searchsorted(
            np.arange(15, 145, 10) / 100, policy.reshape(-1, len(z))
        )
        values = scores[which, np.arange(len(z))]
        total = values[:, ~test].sum(1)
        choice = total.argmax()
        fixed = total[:14].argmax()
        assert np.array_equal(values[:14], scores)
        diff[test] = (values[choice] - values[fixed])[test]
        if report:
            print(
                j,
                temps[fixed],
                temps[choice % 14],
                beta[choice // 14],
                values[fixed, test].mean(),
                values[choice, test].mean(),
                np.sum(which[choice, test] != fixed),
            )
    return diff


print("fold fixed anchor slope fixed_score adaptive_score changed")
delta = fit(x, folds, True)
rng = np.random.default_rng(314159)


def shuffled():
    u = x.copy()
    for l in range(1, 6):
        u[levels == l] = rng.permutation(u[levels == l])
    return u


null = np.array([fit(shuffled(), folds).mean() for _ in range(1999)])
print(
    "gain, permutation quantiles, at least as large, corrected tail",
    delta.mean(),
    np.quantile(null, [0.025, 0.5, 0.975]),
    sum(null >= delta.mean()),
    (1 + sum(null >= delta.mean())) / 2000,
)
gains = [fit(x, rng.permutation(len(x)) % 5).mean() for _ in range(500)]
print(
    "500 split sensitivity",
    np.quantile(gains, [0, 0.025, 0.5, 0.975, 1]),
    sum(np.array(gains) > 0),
)
print("rounding diagnostic")
held = np.zeros(len(beta))
scores_train = np.zeros(len(beta))
unique = []
for j in range(5):
    test = folds == j
    w = temps[None, :, None] * np.exp(beta[:, None, None] * (x - x[~test].mean()))
    acts = np.searchsorted(np.arange(15, 145, 10) / 100, w)
    unique.append(len(np.unique(acts.reshape(-1, 200), axis=0)))
    choice = acts[:, 5]
    held += (choice[:, test] != 5).sum(1)
    values = scores[choice, np.arange(200)]
    scores_train += (values - values[0])[:, ~test].sum(1)
print("unique assignments", unique)
print("slope changed held actions train gain in percentage points")
for b, u, v in zip(beta, held, scores_train):
    print(b, u, v / 8)
