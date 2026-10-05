# Data

The files in this folder are derived from the **MetaTool** benchmark:

> Yue Huang et al. *MetaTool Benchmark for Large Language Models: Deciding Whether to Use Tools and Which to Use.* ICLR 2024.
> Repository: https://github.com/HowieHwong/MetaTool

MetaTool is distributed under the MIT License, Copyright (c) 2023 Yue Huang. The full licence text is in
[`LICENSE-MetaTool`](LICENSE-MetaTool).

## Source

- File: `dataset/data/all_clean_data.csv` (20,614 single-tool requests, columns `Query` and `Tool`; 199 tools)
- Read from commit `e1029bcfdb1039aff6ce24b548920d8bc25b1c3d` (7 October 2023), accessed 3 October 2026.
- The MIT licence file was added to the MetaTool repository after that commit. The data file is byte-for-byte
  identical at that commit and at commit `35e81bb7576826e980c80fed8f8c0a2b4a1e6fbb` (22 March 2024), which
  includes the licence, so the licence applies to the data used here.

## Files

| File | Content |
|---|---|
| `all_clean_data_no_duplicates.csv` | The source file after cleaning: 51 exact duplicates removed (same request, same tool) and all 24 rows of the 11 requests labelled with conflicting tools removed; 20,539 requests, each appearing once |
| `queries_to_remove.csv` | The 24 removed rows (11 requests with conflicting labels) |
| `sample_199_seed42.csv` | The evaluation sample: one request per tool (199), drawn with `random_state=42` |

These files were produced by our data-preparation notebook. `trial_run.ipynb` repeats the same cleaning and
sampling (same seed, same 199 requests) and saves its own copies as `metatool_clean.csv`,
`removed_conflicting.csv` and `sample_199_seed42.csv`.
