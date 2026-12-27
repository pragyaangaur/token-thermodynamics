# Can a recalibrated peak choose a temperature?

Run from this directory with Python 3 and NumPy.

    python3 adaptive.py
    python3 transfer.py

The numerical table contains two disjoint 16-answer vote scores per problem and setting, their mean, MATH difficulty, a zero-based problem index and temperature. The 14 grid settings and the problem-specific estimate come from the same 200 problems in the archived sweep. No prompts or answers are needed to rerun these comparisons.

The first script searches 14 anchors and nine log slopes within training folds, projecting to the nearest measured temperature. All five splits chose a constant 0.6, yielding 39% pooled accuracy. Only 12 of 500 further partitions improved on the fitted constant. The repeated partitions reuse the same observations.

The second gives equal weight to temperatures tied for the best vote on one block and scores the mixture on the other, then swaps blocks. It achieves 34.49% versus 29.88% when borrowing weights from other problems at the same difficulty. Choosing after seeing both blocks yields 53.25%. This last score measures hindsight. The block comparison itself requires labels and cannot tune new questions without them. All analyses here are retrospective.

## Does the comparison depend on solvability?

Run `python3 conditional.py` with NumPy. On the full grid, no temperature succeeds on 84 of 200 problems on one block and 92 on the other. They receive uniform weights. In a stricter comparison we require a success, then match peers on difficulty and the number of successful settings on the selection block. We exclude the problem itself and drop groups with no peer.

The 187 eligible directions cover 121 distinct problems. Same-problem weights score 58.73% on the opposite block, peer weights 55.39% and fixed 0.6 scores 66.31%. The 3.33 point gap uses unrounded scores. Keeping eligibility fixed and relaxing just the success-count match gives 3.93 points. On the 0.1–0.8 grid the corresponding comparison on 198 directions goes the other way, from 2.41 points with count matching to 1.84 without it. This subset is easier than the full set. The two directions reuse observations. Shuffled weights can include the original problem and their quantiles describe a reference distribution, without providing an independent replication.

OpenAI Codex prepared this analysis with review and methodological input from Anthropic Claude Opus 5.6.
