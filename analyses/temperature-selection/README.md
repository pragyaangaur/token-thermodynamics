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

## How stable is the selection under a different vote order?

Run `python3 order.py` with NumPy. Each row of `ties.csv` records one block of 16 completions for the 15 settings in `votes.csv`. It gives the number of co-leading clusters in the original order, the number of those graded correct, their common size, and correctness under the original and reversed orders. Blocks with no candidate receive zero. The script checks the original decisions against `votes.csv`.

| Scoring rule | Best pooled temperature | Held-out fitted constant | Held-out adaptive search |
|---|---:|---:|---:|
| First largest cluster | 0.6 | 39.00% | 39.00% |
| Reverse each block and recluster | 0.4 | 37.50% | 37.00% |
| Equal weight on tied leaders | 0.6 | 36.43% | 35.29% |

The first numeric column looks at all problems. The other two fit on training problems only, repeating the same five splits for each rule. For uniform tie breaking we fit and score expected correctness using the original clusters. All training totals use exact integer units. Reversal also changes the order in which cluster representatives are encountered.

At 0.6, 119 of 400 blocks had a tie, and reversal changed correctness on 18 blocks. This retrospective diagnostic reuses the same completions. It does not test fresh draws.

OpenAI Codex prepared this analysis with review and methodological input from Anthropic Claude Opus 5.6.

## Repeating selection within each resample

Run `python3 refit_bootstrap.py` after the vote files are available. For each of 10,000 replicates, draw 40 problems with replacement inside each of the original five folds. Keep all settings and votes for the same problem together. Recalculate the training mean of log peaks, then select a constant and an adaptive rule anew in each training split. These are overlapping fits on the same archive.

| Vote rule | Splits choosing constant 0.6 out of 50,000 | Median adaptive gain (points) | Central 95% of gains (points) |
| --- | ---: | ---: | ---: |
| Original order | 35,948 | −1.00 | −4.50 to 2.50 |
| Reversed order | 9,014 | −0.50 | −3.50 to 3.50 |
| Uniform among tied leaders | 19,475 | −0.72 | −3.84 to 2.87 |

Each gain is the difference in pooled held-out accuracy in one replicate. The ranges describe sensitivity to the empirical problem mix conditional on the five folds. They do not measure variation from fresh completions.

## Why the conversion factor varies

Run `python3 multiplicity.py` here. Requires SymPy. For logits (1, 0, …, 0) with m zeros and x = 1/T, the logarithmic temperature derivative of heat capacity is x tanh((x − log m)/2) − 2. The peak and entropy inflection correspond to products 2 and 3. Above log m the product increases strictly from zero, and below it the product is nonpositive for positive x. At log m plus any fixed positive offset it eventually exceeds 3. Both roots therefore approach log m in absolute distance as m grows. Their ratio exceeds one for every finite m and tends to one. The script checks the derivative and illustrates the ratio for five multiplicities.
