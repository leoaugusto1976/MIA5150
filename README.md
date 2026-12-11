# Distractor Count, Not Distractor Similarity, Drives Tool-Selection Failure in Small Language Models

Code, data and per-prompt results for the MIA 5150 course project (University of Ottawa,
Fall 2026). Category: **Benchmark**.

**Question.** When a language model has to pick one tool from a catalogue, accuracy falls as the
catalogue grows. Is that fall driven by the *number* of competing tools or by their *similarity*
to the correct one? The two causes imply different remedies — retrieval in the first case, better
tool documentation in the second.

**We pre-registered the prediction that similarity would dominate. It was wrong.** Across a fully
matched grid of 33,432 prompts, the count effect is the larger one on Qwen2.5-3B in all three
schema formats and on Qwen2.5-7B in the name-only format; similarity dominated in none of the six
comparisons.

| | Qwen2.5-3B | Qwen2.5-7B |
|---|---|---|
| Accuracy, 5 random tools | 91.7% | 96.2% |
| Accuracy, 50 random tools | 65.1% | 78.9% |
| Count effect | 26.6 pts | 17.3 pts |
| Similarity effect | 17.8 pts | 16.3 pts |
| **D = sim − count** | **−8.8 [−13.8, −3.8]** | **−1.0 [−5.5, 3.5]** |
| Verdict | count dominates | inconclusive |

Name + description format, 95% paired-bootstrap intervals over 199 requests.

## Reproducing the results

There are two notebooks, one per model. Both run on a free Colab T4; the two together are about
6.8 GPU-hours. Run them in this order, because the 7B jobs are rebuilt from the candidate lists
stored in the 3B result records, which is what makes the prompts identical rather than merely
equivalent.

**1. The 3B grid —**
[`3B_grid/experiment_colab_3B_grid.ipynb`](3B_grid/experiment_colab_3B_grid.ipynb)

Reproduces the whole 3B side end to end: it downloads MetaTool at the pinned commit, removes the
duplicate and conflicting rows, samples the 199 test requests (seed 42), builds the nested
candidate lists and the oracle lists, builds the padded block from `3B_grid/data/filler.txt`, ranks the
tools with BGE-small for the retriever block, runs Qwen2.5-3B-Instruct over all four list sizes,
both distractor types and all three schema formats, and writes `3B_grid/results/qwen3b.jsonl`.

**2. The 7B runs and all the analysis —**
[`7B_grid/5_code_and_reproduction/MIA5150_followup_colab.ipynb`](7B_grid/5_code_and_reproduction/MIA5150_followup_colab.ipynb)

Runs Qwen2.5-7B-Instruct in 4-bit NF4 on the same lists, plus the MetaTool ordering reproduction
and the coded-name contamination check. It then does the analysis for both models: the paired
bootstrap, the decision rule, the decomposition, and the code that writes every CSV table and PNG
figure used in the report. The same analysis is also available as a standalone script,
[`7B_grid/updated_results/followup/scripts/analyze.py`](7B_grid/updated_results/followup/scripts/analyze.py).

**To skip the model runs entirely:** every per-prompt result file is already committed, so you can
run only the analysis cells (or `analyze.py`) against `3B_grid/results/qwen3b.jsonl` and
`7B_grid/updated_results/followup/results/`.

### Random seeds

| Seed | Controls |
|---|---|
| 42 | sampling the 199 test requests, one per tool |
| 1 and 2 | distractor sampling and candidate ordering (two seeds per cell, n = 398) |
| 5150 | the paired bootstrap (B = 10,000); point estimates do not depend on it |

Decoding is greedy with a 16-token cap, so model outputs are deterministic given a prompt.

## Repository layout

| Path | What is in it |
|---|---|
| `3B_grid/` | The main grid for Qwen2.5-3B: the Colab notebook, the candidate lists, and the per-prompt results (`results/qwen3b.jsonl`) |
| `7B_grid/1_report/` | The report source and figures |
| `7B_grid/2_presentation_figures/` | Figures as used in the presentation and the report |
| `7B_grid/3_numbers/` | Every table in the report, as CSV, plus `RESULTS.md` |
| `7B_grid/4_manual_labels_to_check/` | The near-miss and parser samples read by hand (Section 5) |
| `7B_grid/5_code_and_reproduction/` | The reproduction notebook, its README, and `followup_package.zip` (the runner scripts and tool-description data for Colab) |
| `analysis/` | The retriever / BGE embedding checks, as a notebook plus CSV outputs |
| `data/` | The MetaTool slice used, the 199-request sample, and the MetaTool MIT licence |
| `proposal/` | The original project proposal (NeurIPS template) |

`7B_grid/5_code_and_reproduction/README.md` documents how the 7B runs were matched to the 3B runs
prompt-for-prompt. Note that its directory tree describes the layout *inside*
`followup_package.zip`, not the layout of this repository.

## Data and licences

- **MetaTool** ([HowieHwong/MetaTool](https://github.com/HowieHwong/MetaTool)) — MIT licence, see
  [`data/LICENSE-MetaTool`](data/LICENSE-MetaTool). Pinned to commit `e1029bc`. We remove 51 exact
  duplicate requests and 11 with conflicting labels (24 rows, 0.12%), then sample one test request
  per tool.
- **Qwen2.5-3B-Instruct** and **Qwen2.5-7B-Instruct** — Apache 2.0, used as released.
- **BGE-small-en-v1.5** (BAAI) — MIT licence, used as the retriever.

The data is redistributable under the MIT licence, so the slices we used are included here
directly; the notebook also re-downloads them from the pinned upstream commit.

## Authors

Ala'A Ahmad Alsatari, Sharan Rohit Raj Natarajan, Leo Da Cunha Fonseca — School of Electrical
Engineering and Computer Science, University of Ottawa.
