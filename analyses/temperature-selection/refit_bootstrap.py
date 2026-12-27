"""Sensitivity to resampling whole problems within the five observed folds.

Resample 40 problems in each fold. Each problem keeps its two votes, all
temperatures, and its original fold, even if it occurs several times. Refit
centering and both selectors for every split of every replicate. This is
a stability diagnostic on a fixed archive and fixed partition.
"""
import contextlib
import io
import numpy as np

with contextlib.redirect_stdout(io.StringIO()):
    from order import observations, scale, splits, z, temps, slopes

groups = np.array([np.flatnonzero(splits == i) for i in range(5)])
blocks = observations[:, :14].sum(axis=3)
anchors = np.tile(temps, len(slopes))[:, None]
powers = np.repeat(slopes, len(temps))[:, None]


def run(draw):
    fixed = np.zeros(3, dtype=np.int64)
    adaptive = fixed.copy()
    selected = np.zeros((3, 5), dtype=int)
    for i, test in enumerate(draw):
        train = draw[np.arange(5) != i].ravel()
        raw = anchors * np.exp(powers * (z - z[train].mean()))
        grid = np.argmin(abs(raw[:, :, None] - temps), axis=2)
        table = blocks[:, grid, np.arange(200)]
        scores = table[:, :, train].sum(axis=2)
        fitted = scores[:, :14].argmax(axis=1)
        winner = scores.argmax(axis=1)
        selected[:, i] = fitted
        for policy, total in [(fitted, fixed), (winner, adaptive)]:
            total += table[np.arange(3), policy][:, test].sum(axis=1)
    return fixed / (4 * scale), adaptive / (4 * scale), selected


if __name__ == "__main__":
    fx, ad, _ = run(groups)
    np.testing.assert_allclose(fx, [39, 37.5, 36.43], atol=0.005)
    np.testing.assert_allclose(ad, [39, 37, 35.29], atol=0.005)
    rng = np.random.default_rng(20261228)
    results = []
    for _ in range(10000):
        draws = groups[np.arange(5)[:, None], rng.integers(40, size=(5, 40))]
        results.append(run(draws))
    fixed, adaptive, selected = map(np.array, zip(*results))
    for i, rule in enumerate(["first", "reverse", "uniform"]):
        gap = adaptive[:, i] - fixed[:, i]
        print(rule, "fixed 0.6 selections out of 50000", (selected[:, i] == 5).sum())
        print("adaptive minus fixed, points, 2.5/50/97.5 percentiles",
              np.round(np.percentile(gap, [2.5, 50, 97.5]), 4))
        print("negative zero positive", (gap < 0).sum(), (gap == 0).sum(), (gap > 0).sum())
