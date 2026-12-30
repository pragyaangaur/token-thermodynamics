# How far does a sampled prefix move the melting temperature?

The first next-token distribution is shared. After the first draw, a sampled answer and a greedy answer can visit different prefixes. I measured the heat-capacity peak again along each path using Llama 3.2 1B Instruct on 200 MATH questions in December 2026.

| Sampling temperature | Matched questions | Sampled / greedy melting temperature | 95% interval |
|---|---:|---:|---:|
| 0.7 | 191 | 0.984 | 0.980 to 0.987 |
| 1.0 | 190 | 0.948 | 0.941 to 0.955 |
| 1.1 | 191 | 0.886 | 0.868 to 0.904 |
| 1.2 | 195 | 0.724 | 0.700 to 0.750 |
| 1.3 | 196 | 0.546 | 0.527 to 0.566 |
| 1.4 | 191 | 0.421 | 0.408 to 0.433 |
| 1.5 | 193 | 0.374 | 0.366 to 0.382 |

At 1.5 the ratio was 0.673 over the first eight steps after the prompt and 0.374 over the first 31. Restricting the comparison to the 147 problems complete at every temperature gave 0.374. Excluding paths with a repeated four-token sequence in the first 32 tokens gave 0.375. Prefix choice matters even without that form of repetition.

The ratio at 1.3 is 0.546488731 before rounding. The earlier display of 0.547 rounded the printed four-decimal value again. The table now rounds directly to three decimals.

## What the ratio measures

The 6,200 paths cover one greedy path and two samples at each tenth from 0.1 to 1.5 per problem. The first run used greedy, 0.7, 1.0 and 1.5. I chose the remaining grid after inspecting that run. The prompt-end peaks agree across runs. Sampling used the full distribution, and the peak calculation used the raw logits before sampling temperature was applied.

For each question and temperature I averaged log melting temperatures over positions 1 through 31 and both samples, then subtracted the greedy log mean. Exponentiating the mean paired difference gives the reported ratio. Both samples and the greedy path must reach position 31. The 95% intervals resample matched problems 10,000 times. Early stopping can change which problems enter each comparison.

Run `python followup/analyze.py` with NumPy. The compressed tables include peaks at positions 0 through 31 and four later checkpoints, lengths and stop reasons. The [full output](results.txt) includes survival and sensitivity checks. Generation was capped at 96 tokens. This single-model prefix study does not score answers or identify an optimal sampling temperature. The [accuracy experiment](../EXPERIMENT_A.md) is separate.


## Generating new data

The two generation scripts record the GPU procedures used for the first and second batches. Each needs its own empty `/kaggle/working` directory. The runs used PyTorch with Transformers 5.18.0 and Accelerate 1.15.0. GPU sampling can vary across installations.

Place `test_filtered.jsonl` and `few_shot_example_for_math.txt` from the [TURN MATH tree](https://github.com/StigLidu/TURN/tree/64b42e22762a05f4a5ef999c868c61a83c7adb2f/MATH) in the working directory. From the repository root use `PYTHONPATH=src python followup/generate1.py` or the corresponding second script.

To rebuild the two compressed tables, run `python /path/to/followup/export.py first_output_dir second_output_dir` in a scratch directory. The analysis uses the included tables directly and needs no GPU.
