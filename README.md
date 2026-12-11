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

**Everything in the report can be regenerated from one notebook:**
[`7B_grid/5_code_and_reproduction/MIA5150_followup_colab.ipynb`](7B_grid/5_code_and_reproduction/MIA5150_followup_colab.ipynb).
Open it in Google Colab (free T4 is enough; the full grid is about 6.8 GPU-hours) and run the
cells in order. It contains the experiment runners, the paired bootstrap, the decision rule, the
decomposition, and the code that writes every CSV table and PNG figure used in the report.

If you only want the analysis and not the model runs, the per-prompt result files are already in
the repository — skip the experiment cells and run the analysis cells against
`3B_grid/results/qwen3b.jsonl` and `7B_grid/updated_results/`.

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
