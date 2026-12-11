"""All analysis for the report.  Re-run any time: it uses every result file that exists.

  python analyze.py

Writes tables (CSV) to followup/analysis/, figures (PNG) to followup/figures/, and a
summary of every number to followup/analysis/RESULTS.md.
"""
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

import common as C

OUT = C.FOLLOWUP / "analysis"
FIG = C.FOLLOWUP / "figures"
OUT.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)
B = 10_000                      # bootstrap resamples
RNG = np.random.default_rng(5150)
SIZES = [5, 10, 20, 50]
FORMATS = ["name_only", "name_desc", "json"]
FMT_LABEL = {"name_only": "name only", "name_desc": "name + description", "json": "JSON"}

md = []                         # lines of RESULTS.md


def say(*lines):
    md.extend(lines)


def table(df, floatfmt=".1f"):
    say(df.to_markdown(index=False, floatfmt=floatfmt), "")


# ---------------------------------------------------------------- loading
def load(path, label):
    p = Path(path)
    if not p.exists():
        return None
    df = pd.DataFrame(C.load_jsonl(p))
    df["correct"] = (df["strict"] == "correct").astype(float)
    df["invalid"] = (df["strict"] == "invalid").astype(float)
    df["model_label"] = label
    return df


team = load(C.TEAM / "results" / "qwen3b.jsonl", "Qwen2.5-3B (team, Colab T4)")
mac3 = load(C.RESULTS / "qwen3b_mac.jsonl", "Qwen2.5-3B (rerun, Mac)")
# 7B main source: Colab T4, bitsandbytes 4-bit (covers core + oracle + padded in one setup);
# fall back to the Mac MLX file if the T4 file is missing. The Mac core run is the quantisation cross-check (section 7b).
q7 = load(C.RESULTS / "colab_t4" / "qwen7b_4bit.jsonl", "Qwen2.5-7B 4-bit (T4, bitsandbytes)")
# name-only and JSON formats for 7B, run later as a separate file (colab_run.py formats7b)
q7_fmt = load(C.RESULTS / "colab_t4" / "qwen7b_4bit_formats.jsonl", "Qwen2.5-7B 4-bit (T4, bitsandbytes)")
if q7 is not None and q7_fmt is not None:
    q7 = pd.concat([q7, q7_fmt], ignore_index=True)
q7_mac = load(C.RESULTS / "qwen7b_4bit.jsonl", "Qwen2.5-7B 4-bit (Mac, MLX)")
if q7 is None:
    q7 = q7_mac
ren = load(C.RESULTS / "qwen3b_renamed.jsonl", "Qwen2.5-3B, renamed tools")
def _mt_path(s):
    t4 = C.RESULTS / "colab_t4" / f"metatool_{s}.jsonl"   # 7B MetaTool rerun on the Colab T4, if present
    return t4 if (s == "7b" and t4.exists()) else C.RESULTS / f"metatool_{s}.jsonl"


mt = {s: load(_mt_path(s), s) for s in ("3b", "7b")}


def per_request(df, **cond):
    """Accuracy per request for one condition, averaged over the two seeds -> Series indexed by request_id."""
    m = np.ones(len(df), bool)
    for k, v in cond.items():
        m &= (df[k] == v).to_numpy()
    sub = df[m]
    return sub.groupby("request_id")["correct"].mean()


def boot(values_by_request, stat=np.mean):
    """Paired bootstrap over requests. values_by_request: DataFrame (requests x columns) -> callable stats."""
    v = values_by_request.to_numpy()
    n = len(v)
    idx = RNG.integers(0, n, size=(B, n))
    return v[idx]                 # B x n x cols


def ci(samples):
    return np.percentile(samples, [2.5, 97.5])


# ---------------------------------------------------------------- 1. accuracy grid
def accuracy_grid(df, label):
    main = df[df["block"] == "main"]
    g = (main.groupby(["format", "distractor_type", "n_tools"])
             .agg(accuracy=("correct", "mean"), invalid=("invalid", "mean"), prompts=("correct", "size"),
                  prompt_tokens=("prompt_tokens", "mean"), seconds=("seconds", "mean"))
             .reset_index())
    seed = (main.groupby(["format", "distractor_type", "n_tools", "seed"])["correct"].mean()
                .unstack("seed").rename(columns=lambda s: f"seed {s}").reset_index())
    g = g.merge(seed, on=["format", "distractor_type", "n_tools"])
    g.insert(0, "model", label)
    return g[g["prompts"] == 398]          # only complete cells (199 requests x 2 seeds)


# ---------------------------------------------------------------- 2. decision rule
def decision_rule(df, fmt):
    a5r = per_request(df, block="main", format=fmt, distractor_type="random", n_tools=5)
    a50r = per_request(df, block="main", format=fmt, distractor_type="random", n_tools=50)
    a5s = per_request(df, block="main", format=fmt, distractor_type="similar", n_tools=5)
    a50s = per_request(df, block="main", format=fmt, distractor_type="similar", n_tools=50)
    if min(len(a5r), len(a50r), len(a5s)) < 199:
        return None
    t = pd.concat([a5r, a50r, a5s, a50s], axis=1, keys=["5r", "50r", "5s", "50s"]).dropna()
    bs = boot(t).mean(axis=1)                                   # B x 4 accuracies
    acc = dict(zip(t.columns, range(4)))
    count = bs[:, acc["5r"]] - bs[:, acc["50r"]]
    sim = bs[:, acc["5r"]] - bs[:, acc["5s"]]
    diff = sim - count
    pt = t.mean()
    count_pt, sim_pt = pt["5r"] - pt["50r"], pt["5r"] - pt["5s"]
    lo, hi = ci(diff)
    outcome = "similarity dominates" if lo > 0 else ("count dominates" if hi < 0 else "inconclusive")
    # original proposal rule: the two effects' own 95% CIs must not overlap
    c_lo, c_hi = ci(count)
    s_lo, s_hi = ci(sim)
    # sensitivity: error ratios
    err = 1 - bs
    with np.errstate(divide="ignore", invalid="ignore"):
        r_count = err[:, acc["50r"]] / err[:, acc["5r"]]        # how many times more errors with 50 tools
        r_sim5 = err[:, acc["5s"]] / err[:, acc["5r"]]          # ... with similar distractors, at 5 tools
        r_sim50 = err[:, acc["50s"]] / err[:, acc["50r"]]       # ... at 50 tools
    e = 1 - pt
    return {
        "format": FMT_LABEL[fmt],
        "count effect (pts)": 100 * count_pt, "count CI": f"[{100*c_lo:.1f}, {100*c_hi:.1f}]",
        "similarity effect (pts)": 100 * sim_pt, "similarity CI": f"[{100*s_lo:.1f}, {100*s_hi:.1f}]",
        "similarity − count (pts)": 100 * (sim_pt - count_pt), "difference CI": f"[{100*lo:.1f}, {100*hi:.1f}]",
        "outcome (paired bootstrap)": outcome,
        "original rule (CIs overlap?)": "overlap" if not (s_lo > c_hi or c_lo > s_hi) else "no overlap",
        "error ratio, count (50r/5r)": e["50r"] / e["5r"], "count ratio CI": "[{:.2f}, {:.2f}]".format(*ci(r_count)),
        "error ratio, similar @5": e["5s"] / e["5r"], "sim@5 ratio CI": "[{:.2f}, {:.2f}]".format(*ci(r_sim5)),
        "error ratio, similar @50": e["50s"] / e["50r"], "sim@50 ratio CI": "[{:.2f}, {:.2f}]".format(*ci(r_sim50)),
        "_boot": (count, sim),
    }


# ---------------------------------------------------------------- 3. retrieval vs reasoning
def decomposition(df, fmt):
    rows = []
    for dt in ["random", "similar"]:
        def acc(**c):
            s = per_request(df, format=fmt, distractor_type=dt, **c)
            return s.mean() if len(s) else np.nan
        r5 = df[(df.block == "retriever_top5") & (df.format == fmt) & (df.distractor_type == dt)]
        recall = r5["correct_in_list"].mean() if len(r5) else np.nan
        acc_when = r5[r5["correct_in_list"]]["correct"].mean() if len(r5) else np.nan
        rows.append({
            "format": FMT_LABEL[fmt], "distractors": dt,
            "5 tools": acc(block="main", n_tools=5),
            "5 tools, padded to 50-tool length": acc(block="padded", n_tools=5),
            "oracle top-5 (from 10)": acc(block="oracle", n_tools=10),
            "oracle top-5 (from 20)": acc(block="oracle", n_tools=20),
            "oracle top-5 (from 50)": acc(block="oracle", n_tools=50),
            "retriever top-5 (from 50)": acc(block="retriever_top5", n_tools=50),
            "50 tools": acc(block="main", n_tools=50),
            "retriever recall@5": recall, "LLM acc. when retrieved": acc_when,
        })
    out = pd.DataFrame(rows)
    num = out.columns[2:]
    out[num] = out[num] * 100
    return out


def decomposition_boot(df, fmt="name_desc"):
    """Split the 5 -> 50 drop: length (5 -> padded), harder competitors (padded -> oracle@50, a reasoning cost),
    and search among many tools (oracle@50 -> full 50 list, a retrieval cost). Paired bootstrap CIs."""
    rows = []
    for dt in ["random", "similar"]:
        cols = {"a5": dict(block="main", n_tools=5), "pad": dict(block="padded", n_tools=5),
                "or50": dict(block="oracle", n_tools=50), "a50": dict(block="main", n_tools=50)}
        series = {k: per_request(df, format=fmt, distractor_type=dt, **c) for k, c in cols.items()}
        if any(len(s) < 199 for s in series.values()):
            continue
        t = pd.concat(series, axis=1).dropna()
        bs = boot(t).mean(axis=1)
        k = {c: i for i, c in enumerate(t.columns)}
        parts = {"total drop (5 → 50)": bs[:, k["a5"]] - bs[:, k["a50"]],
                 "prompt length (5 → padded 5)": bs[:, k["a5"]] - bs[:, k["pad"]],
                 "harder competitors (padded 5 → oracle top-5 from 50)": bs[:, k["pad"]] - bs[:, k["or50"]],
                 "finding the tool among 50 (oracle top-5 → full 50)": bs[:, k["or50"]] - bs[:, k["a50"]]}
        pt = t.mean()
        point = {"total drop (5 → 50)": pt["a5"] - pt["a50"], "prompt length (5 → padded 5)": pt["a5"] - pt["pad"],
                 "harder competitors (padded 5 → oracle top-5 from 50)": pt["pad"] - pt["or50"],
                 "finding the tool among 50 (oracle top-5 → full 50)": pt["or50"] - pt["a50"]}
        for name, s in parts.items():
            lo, hi = ci(s)
            rows.append({"distractors": dt, "component": name, "points": 100 * point[name],
                         "95% CI": f"[{100*lo:.1f}, {100*hi:.1f}]"})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 4. position of the correct tool
def position_table(df):
    main = df[df["block"] == "main"].copy()
    main["rel"] = main["position"] / (main["n_tools"] - 1)
    main["fifth"] = np.minimum((main["rel"] * 5).astype(int), 4) + 1
    out = (main[main.n_tools.isin([20, 50])]
           .groupby(["n_tools", "fifth"])["correct"].agg(["mean", "size"]).reset_index())
    out["mean"] *= 100
    out = out.rename(columns={"fifth": "position in list (fifth: 1 = top)", "mean": "accuracy", "size": "prompts"})
    edge = []
    for n in [10, 20, 50]:
        s = main[main.n_tools == n]
        edge.append({"n_tools": n, "first position": 100 * s[s.position == 0]["correct"].mean(),
                     "last position": 100 * s[s.position == n - 1]["correct"].mean(),
                     "all positions": 100 * s["correct"].mean(),
                     "prompts first/last": f"{(s.position == 0).sum()}/{(s.position == n - 1).sum()}"})
    return out, pd.DataFrame(edge)


# ---------------------------------------------------------------- 5. error types
def similarity_bands():
    """For each correct tool, its 49 most similar tools in rank bands, read off the team's nested
    'similar' lists: the 5-tool list holds ranks 1-4, the 10-tool list ranks 1-9, and so on."""
    lists = C.load_jsonl(C.TEAM / "data" / "tool_lists.jsonl")
    bands = defaultdict(dict)
    for r in lists:
        if r["distractor_type"] != "similar" or r["seed"] != 1:
            continue
        for t in r["tools"]:
            if t != r["correct_tool"]:
                bands[r["correct_tool"]][t] = min(bands[r["correct_tool"]].get(t, 99), r["n_tools"])
    names = {5: "ranks 1-4", 10: "ranks 5-9", 20: "ranks 10-19", 50: "ranks 20-49"}
    return {c: {t: names[n] for t, n in d.items()} for c, d in bands.items()}


BANDS = similarity_bands()
DECK = set(C.DECK)


def error_types(df):
    main = df[df["block"] == "main"].copy()
    wrong = main[main.strict == "wrong"].copy()
    wrong["band"] = [BANDS[c].get(p, "rank 50+") for c, p in zip(wrong.correct_tool, wrong.prediction)]
    wrong["near_miss"] = wrong["band"].isin(["ranks 1-4", "ranks 5-9"])
    wt = (wrong.groupby(["format", "distractor_type", "n_tools"])
               .agg(wrong=("near_miss", "size"), near_miss_share=("near_miss", "mean")).reset_index())
    wt["near_miss_share"] *= 100
    band = pd.crosstab([wrong.distractor_type, wrong.n_tools], wrong.band, normalize="index") * 100

    inv = main[main.strict == "invalid"].copy()

    def kind(row):
        a = row["answer"].strip()
        first = a.splitlines()[0].strip().strip(C.STRIP_CHARS).strip() if a else ""
        if not first:
            return "empty"
        if row["lenient"] in ("correct", "wrong"):
            return "names a listed tool, extra words"
        norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
        listed = {norm(t): t for t in row["tools"]}
        if norm(first) in listed:                       # e.g. DoverOutreach for dover_outreach
            hit = listed[norm(first)]
            return "listed tool, re-spelled (" + ("the correct one" if hit == row["correct_tool"] else "a wrong one") + ")"
        if norm(first) in {norm(t) for t in DECK}:
            return "real MetaTool tool not in the list"
        return "invented name"
    inv["kind"] = inv.apply(kind, axis=1) if len(inv) else []
    it = pd.crosstab([inv.format, inv.n_tools], inv.kind) if len(inv) else pd.DataFrame()
    return wrong, wt, band, inv, it


# ---------------------------------------------------------------- figures
COL = {"random": "#2a78d6", "similar": "#eb6834", "third": "#1baf7a"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def fig_accuracy(df, label, fname):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fmts = [f for f in FORMATS if ((df.block == "main") & (df.format == f)).any()]
    fig, axes = plt.subplots(1, len(fmts), figsize=(max(3.6 * len(fmts), 6.2), 3.6), sharey=True, squeeze=False)
    for ax, fmt in zip(axes[0], fmts):
        for dt in ["random", "similar"]:
            m, lo, hi = [], [], []
            for n in SIZES:
                s = per_request(df, block="main", format=fmt, distractor_type=dt, n_tools=n)
                b = boot(s.to_frame()).mean(axis=1)[:, 0]
                m.append(100 * s.mean()); l, h = ci(b); lo.append(100 * l); hi.append(100 * h)
            ax.fill_between(SIZES, lo, hi, color=COL[dt], alpha=0.12, lw=0)
            ax.plot(SIZES, m, "-o", color=COL[dt], lw=2, ms=6, mec="white", mew=1.5, label=f"{dt} distractors")
            ax.annotate(f"{m[-1]:.0f}%", (50, m[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=8.5, color=INK)
        ax.plot(SIZES, [100 / n for n in SIZES], ":", color=INK2, lw=1.2, label="chance (1/N)")
        ax.set_xscale("log"); ax.set_xticks(SIZES); ax.set_xticklabels(SIZES); ax.minorticks_off()
        ax.set_ylim(0, 100); ax.set_xlim(4.3, 70)
        ax.set_title(FMT_LABEL[fmt], fontsize=10, color=INK)
        ax.set_xlabel("tools in the list", fontsize=9, color=INK2)
        style(ax)
    axes[0][0].set_ylabel("tool-selection accuracy (%)", fontsize=9, color=INK2)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.suptitle(f"{label}: accuracy vs. number of tools (band = 95% CI)", fontsize=10.5, color=INK, x=0.01, ha="left")
    fig.legend(h, l, frameon=False, fontsize=8.5, loc="upper right", ncol=3, bbox_to_anchor=(0.99, 0.90))
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(FIG / fname, dpi=200)
    plt.close(fig)


def fig_effects(results, fname):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = [f"{m}\n{r['format']}" for m, r in results]
    fig, ax = plt.subplots(figsize=(max(6, 1.25 * len(results) + 2), 3.6))
    x = np.arange(len(results))
    w = 0.36
    for off, key, idx, name in [(-w / 2, "count", 0, "count effect: 5 → 50 tools (random)"),
                                (w / 2, "similar", 1, "similarity effect: random → similar (5 tools)")]:
        vals = [100 * np.mean(r["_boot"][idx]) for _, r in results]
        errs = np.array([[100 * (np.mean(r["_boot"][idx]) - ci(r["_boot"][idx])[0]),
                          100 * (ci(r["_boot"][idx])[1] - np.mean(r["_boot"][idx]))] for _, r in results]).T
        c = COL["random"] if key == "count" else COL["similar"]
        ax.bar(x + off, vals, w - 0.04, color=c, label=name, yerr=errs, error_kw=dict(ecolor=INK2, lw=1, capsize=3))
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
    top = max(100 * ci(r["_boot"][i])[1] for _, r in results for i in (0, 1))
    ax.set_ylim(0, top * 1.35)                                  # head-room for the legend
    ax.set_ylabel("accuracy drop (points)", fontsize=9, color=INK2)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.set_title("Pre-registered decision rule: which effect is larger? (whiskers = 95% CI)",
                 fontsize=10.5, color=INK, loc="left")
    style(ax)
    fig.tight_layout(); fig.savefig(FIG / fname, dpi=200); plt.close(fig)


def fig_decomposition(dec, label, fname):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    conds = ["5 tools", "5 tools, padded to 50-tool length", "oracle top-5 (from 50)",
             "retriever top-5 (from 50)", "50 tools"]
    short = ["5 tools", "5 tools,\npadded", "oracle top-5\n(from 50)", "retriever top-5\n(from 50)", "50 tools"]
    d = dec[dec.format == "name + description"]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    x = np.arange(len(conds)); w = 0.38
    for off, dt in [(-w / 2, "random"), (w / 2, "similar")]:
        row = d[d.distractors == dt].iloc[0]
        vals = [row[c] for c in conds]
        ax.bar(x + off, vals, w - 0.04, color=COL[dt], label=f"{dt} distractors")
        for xi, v in zip(x + off, vals):
            if not np.isnan(v):
                ax.text(xi, v + 1.2, f"{v:.0f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(short, fontsize=8.5)
    ax.set_ylim(0, 105); ax.set_ylabel("accuracy (%)", fontsize=9, color=INK2)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right", ncol=2)
    ax.set_title(f"{label}, name + description: where the 5 → 50 drop comes from", fontsize=10.5, color=INK, loc="left")
    style(ax)
    fig.tight_layout(); fig.savefig(FIG / fname, dpi=200); plt.close(fig)


def fig_position(df, label, fname):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    main = df[(df.block == "main") & (df.n_tools == 50)].copy()
    main["bin"] = main["position"] // 5
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    for dt in ["random", "similar"]:
        s = main[main.distractor_type == dt].groupby("bin")["correct"].agg(["mean", "size"])
        se = np.sqrt(s["mean"] * (1 - s["mean"]) / s["size"])
        xs = s.index * 5 + 3
        ax.fill_between(xs, 100 * (s["mean"] - 1.96 * se), 100 * (s["mean"] + 1.96 * se), color=COL[dt], alpha=0.12, lw=0)
        ax.plot(xs, 100 * s["mean"], "-o", color=COL[dt], lw=2, ms=5, mec="white", mew=1.2, label=f"{dt} distractors")
    ax.set_xlabel("position of the correct tool in the 50-tool list (groups of 5; 1 = top)", fontsize=9, color=INK2)
    ax.set_ylabel("accuracy (%)", fontsize=9, color=INK2); ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    ax.set_title(f"{label}, 50 tools, all formats: accuracy by position", fontsize=10.5, color=INK, loc="left")
    style(ax)
    fig.tight_layout(); fig.savefig(FIG / fname, dpi=200); plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    say("# Follow-up results", "",
        "Generated by `followup/scripts/analyze.py`. Accuracy = strict exact match (team parser). "
        "Each request's accuracy is averaged over the two seeds; 95% CIs are paired bootstraps over the "
        f"199 requests ({B:,} resamples).", "")

    models = [(team, "3B")] + ([(q7, "7B")] if q7 is not None else [])

    # ---- 1. accuracy grids
    say("## 1. Accuracy grid (main lists)", "")
    grids = [accuracy_grid(df, lab) for df, lab in [(team, "3B (team)")] + ([(q7, "7B 4-bit")] if q7 is not None else [])]
    grid = pd.concat(grids)
    grid.to_csv(OUT / "accuracy_grid.csv", index=False)
    show = grid.copy()
    for c in ["accuracy", "invalid", "seed 1", "seed 2"]:
        show[c] *= 100
    show["format"] = show["format"].map(FMT_LABEL)
    table(show[["model", "format", "distractor_type", "n_tools", "accuracy", "seed 1", "seed 2", "invalid",
                "prompt_tokens"]].rename(columns={"accuracy": "acc. %", "invalid": "invalid %",
                                                  "prompt_tokens": "mean prompt tokens"}))

    # ---- 2. decision rule
    say("## 2. Decision rule (count vs. similarity)", "",
        "Count effect = Acc(5, random) − Acc(50, random). Similarity effect = Acc(5, random) − Acc(5, similar). "
        "Three outcomes on the paired difference (similarity − count): its 95% CI above 0 → similarity dominates; "
        "below 0 → count dominates; otherwise inconclusive. The proposal's original rule (the two effects' own CIs "
        "must not overlap) is shown too. Error ratios are the sensitivity check from the check-in.", "")
    effects = []
    rows = []
    for df, lab in models:
        for fmt in FORMATS:
            r = decision_rule(df, fmt)
            if r:
                effects.append((lab, r))
                rows.append({"model": lab, **{k: v for k, v in r.items() if k != "_boot"}})
    dr = pd.DataFrame(rows)
    dr.to_csv(OUT / "decision_rule.csv", index=False)
    table(dr[["model", "format", "count effect (pts)", "count CI", "similarity effect (pts)", "similarity CI",
              "similarity − count (pts)", "difference CI", "outcome (paired bootstrap)", "original rule (CIs overlap?)"]])
    say("Error-ratio view (how many times more errors):", "")
    table(dr[["model", "format", "error ratio, count (50r/5r)", "count ratio CI", "error ratio, similar @5",
              "sim@5 ratio CI", "error ratio, similar @50", "sim@50 ratio CI"]], floatfmt=".2f")
    fig_effects(effects, "fig2_decision_rule.png")

    # ---- 3. retrieval vs reasoning
    say("## 3. Retrieval vs. reasoning", "",
        "Oracle top-5 = the correct tool + the retriever's 4 best other tools from the N-tool list (retrieval cannot "
        "fail; the competitors are the hardest ones). Retriever top-5 = the embedding retriever's top 5 from the "
        "50-tool list (the correct tool may be missing). Padded = the 5-tool prompt padded with neutral text to the "
        "token length of its 50-tool prompt.", "")
    for df, lab in models:
        decs = pd.concat([decomposition(df, f) for f in FORMATS])
        decs.insert(0, "model", lab)
        decs.to_csv(OUT / f"retrieval_vs_reasoning_{lab}.csv", index=False)
        table(decs)
        dec_nd = decs[decs.format == "name + description"]
        if dec_nd["oracle top-5 (from 50)"].notna().all():
            fig_decomposition(dec_nd, f"Qwen2.5-{lab}", f"fig3_retrieval_vs_reasoning_{lab}.png")
        db = decomposition_boot(df)
        if len(db):
            db.insert(0, "model", lab)
            db.to_csv(OUT / f"drop_decomposition_{lab}.csv", index=False)
            say(f"Where the 5 → 50 drop comes from ({lab}, name + description; the parts add up to the total):", "")
            table(db)

    # ---- 4. position
    say("## 4. Position of the correct tool (3B, main lists, all formats)", "")
    pos, edge = position_table(team)
    pos.to_csv(OUT / "position.csv", index=False)
    table(pos)
    table(edge)
    fig_position(team, "Qwen2.5-3B", "fig4_position.png")

    # ---- 5. error types
    say("## 5. Error types (3B, main lists)", "",
        "Near-miss = the wrong answer is one of the correct tool's 9 most similar tools (similarity from users' "
        "requests, the same ranking that builds the 'similar' lists).", "")
    wrong, wt, band, inv, it = error_types(team)
    wt["format"] = wt["format"].map(FMT_LABEL)
    wt.to_csv(OUT / "error_types.csv", index=False)
    table(wt)
    say("Similarity rank of the wrongly chosen tool (% of wrong answers):", "")
    say(band.round(1).to_markdown(), "")
    say("Invalid answers by kind (counts):", "")
    say(it.to_markdown() if len(it) else "(none)", "")
    wrong.to_csv(OUT / "wrong_answers_3b.csv", index=False)
    inv.to_csv(OUT / "invalid_answers_3b.csv", index=False)

    # ---- figures for each model
    fig_accuracy(team, "Qwen2.5-3B", "fig1_accuracy_3b.png")
    if q7 is not None:
        fig_accuracy(q7, "Qwen2.5-7B (4-bit)", "fig1_accuracy_7b.png")

    # ---- 6. cost
    say("## 6. Prompt tokens and GPU time (3B, Colab T4, as recorded by the team)", "")
    cost = (team.groupby(["block", "format"]).agg(prompts=("correct", "size"), mean_tokens=("prompt_tokens", "mean"),
                                                   total_tokens=("prompt_tokens", "sum"), gpu_hours=("seconds", "sum"))
            .reset_index())
    cost["gpu_hours"] /= 3600
    table(cost, floatfmt=".2f")

    # ---- 7. reproduction on the Mac
    if mac3 is not None:
        say("## 7. Reproducibility: the team's 3B grid rerun on a Mac (Apple M3 GPU, float16)", "")
        m = mac3.merge(team[["key", "answer", "strict"]], on="key", suffixes=("", "_team"))
        same = (m["answer"] == m["answer_team"]).mean()
        say(f"{len(m):,} of 16,716 prompts rerun; identical answers: {100*same:.2f}%; "
            f"accuracy Mac {100*m['correct'].mean():.2f}% vs. team {100*(m['strict_team']=='correct').mean():.2f}% "
            f"on the same prompts.", "")
        by = m.groupby(["block", "format"]).apply(lambda g: pd.Series({
            "prompts": len(g), "identical answers %": 100 * (g["answer"] == g["answer_team"]).mean(),
            "acc. Mac %": 100 * g["correct"].mean(), "acc. team %": 100 * (g["strict_team"] == "correct").mean()}),
            include_groups=False).reset_index()
        table(by, floatfmt=".2f")

    # ---- 7b. 7B: two 4-bit implementations
    if q7 is not None and q7_mac is not None and q7 is not q7_mac:
        say("## 7b. Reproducibility: 7B in two 4-bit implementations (Colab T4 bitsandbytes vs. Mac MLX)", "")
        m = q7.merge(q7_mac[["key", "answer", "strict"]], on="key", suffixes=("", "_mac"))
        say(f"{len(m):,} core prompts answered by both. Identical answers: {100*(m['answer'].str.strip()==m['answer_mac'].str.strip()).mean():.1f}%; "
            f"same strict score: {100*(m['strict']==m['strict_mac']).mean():.1f}%; "
            f"accuracy T4 {100*m['correct'].mean():.1f}% vs. Mac {100*(m['strict_mac']=='correct').mean():.1f}% on the same prompts. "
            "The two are different 4-bit quantisations of the same model, so small differences are expected.", "")
        by = m.groupby(["block", "distractor_type"]).apply(lambda g: pd.Series({
            "prompts": len(g), "identical answers %": 100 * (g["answer"].str.strip() == g["answer_mac"].str.strip()).mean(),
            "acc. T4 %": 100 * g["correct"].mean(), "acc. Mac %": 100 * (g["strict_mac"] == "correct").mean()}),
            include_groups=False).reset_index()
        table(by, floatfmt=".1f")

    # ---- 8. contamination
    if ren is not None:
        say("## 8. Contamination check: tool names replaced by neutral codes (3B, name + description)", "",
            "Every tool is shown as a fixed code such as `tool_k7q2`; descriptions are unchanged. A large drop means "
            "the model leans on the tool names (memorised or simply meaningful); a small drop means the descriptions "
            "carry the choice.", "")
        rows = []
        for dt in ["random", "similar"]:
            for n in SIZES:
                a = per_request(team, block="main", format="name_desc", distractor_type=dt, n_tools=n)
                b = per_request(ren, format="name_desc", distractor_type=dt, n_tools=n)
                t = pd.concat([a, b], axis=1, keys=["orig", "ren"]).dropna()
                if not len(t):
                    continue
                bs = boot(t).mean(axis=1)
                lo, hi = ci(bs[:, 1] - bs[:, 0])
                sub = ren[(ren.distractor_type == dt) & (ren.n_tools == n)]
                rows.append({"distractors": dt, "n_tools": n, "requests": len(t), "original names %": 100 * t["orig"].mean(),
                             "neutral codes %": 100 * t["ren"].mean(), "change (pts)": 100 * (t["ren"] - t["orig"]).mean(),
                             "95% CI": f"[{100*lo:.1f}, {100*hi:.1f}]", "invalid % (codes)": 100 * sub["invalid"].mean()})
        rt = pd.DataFrame(rows)
        rt.to_csv(OUT / "contamination.csv", index=False)
        table(rt)
        r = decision_rule(ren.assign(block="main"), "name_desc")
        if r:
            say(f"Decision rule with neutral codes: count {r['count effect (pts)']:.1f} pts {r['count CI']}, "
                f"similarity {r['similarity effect (pts)']:.1f} pts {r['similarity CI']}, "
                f"difference {r['similarity − count (pts)']:.1f} {r['difference CI']} → {r['outcome (paired bootstrap)']}.", "")

    # ---- 9. MetaTool reproduction
    if any(v is not None for v in mt.values()):
        say("## 9. MetaTool 'similar choices' reproduction (Task 2, Subtask 1; 995 prompts, 10 tools each)", "",
            "The authors' released prompts, used verbatim ('published'). In every released prompt the correct tool "
            "is listed first; 'shuffled' puts the same 10 tool lines in a random order, nothing else changed. "
            "Score = the first listed tool named in the answer (the prompt asks for a name plus an explanation); "
            "an answer of 'None' counts as wrong.", "")
        rows = []
        for size, df in mt.items():
            if df is None:
                continue
            for blk in ["metatool_published", "metatool_shuffled"]:
                s = df[df.block == blk]
                if not len(s):
                    continue
                none = s["answer"].str.strip().str.lower().str.startswith("none").mean()
                rows.append({"model": f"Qwen2.5-{size.upper()}", "variant": blk.split("_")[1], "prompts": len(s),
                             "accuracy %": 100 * (s.main_score == "correct").mean(),
                             "answered 'None' %": 100 * none,
                             "no listed tool named %": 100 * (s.main_score == "invalid").mean()})
            sh = df[df.block == "metatool_shuffled"]
            if len(sh):
                p = sh.groupby("position")["main_score"].apply(lambda x: 100 * (x == "correct").mean())
                say(f"{size.upper()} shuffled, accuracy by position of the correct tool (1-10): "
                    + ", ".join(f"{v:.0f}" for v in p.values), "")
        mtt = pd.DataFrame(rows)
        mtt.to_csv(OUT / "metatool_reproduction.csv", index=False)
        table(mtt)

    # ---- 10. manual checks and Risk 2 (near-equivalent tools)
    nm_path = OUT / "manual_near_miss_sample.csv"
    if nm_path.exists():
        nm = pd.read_csv(nm_path)
        say("## 10. Manual checks", "",
            "**Parser check:** 50 answers read (25 with any formatting oddity, 25 plain; "
            "`analysis/manual_parser_sample.csv`). The strict parser scored all 50 as its rules say. "
            "Some 'invalid' answers are a listed tool re-spelled (e.g. `DoverOutreach` for `dover_outreach`); "
            "they are counted in Section 5.", "",
            "**Near-miss errors:** 50 distinct (correct tool, chosen tool) pairs from name + description wrong answers "
            "whose chosen tool is among the correct tool's 9 most similar (`analysis/manual_near_miss_sample.csv`). "
            "Labels are Claude's reading and should be confirmed by a team member.", "")
        table(nm["claude_verdict"].value_counts().rename_axis("verdict").reset_index(name="pairs"))
        eq = nm[nm.claude_verdict == "equivalent"]
        pairs = set(zip(eq.correct_tool, eq.prediction)) | set(zip(eq.prediction, eq.correct_tool))
        say(f"Sensitivity (Risk 2): accept the {len(eq)} 'equivalent' pairs as correct (both directions) and re-score. "
            "Only 50 of 227 near-miss pairs were read, so this is a lower bound on the labelling effect.", "")
        rows = []
        for df, lab in models:
            alt = df.copy()
            alt["correct"] = [float(s == "correct" or (c, p) in pairs)
                              for s, c, p in zip(alt.strict, alt.correct_tool, alt.prediction)]
            for fmt in FORMATS:
                r0, r1 = decision_rule(df, fmt), decision_rule(alt, fmt)
                if r0 and r1:
                    rows.append({"model": lab, "format": FMT_LABEL[fmt],
                                 "count effect: strict → lenient-pairs": f"{r0['count effect (pts)']:.1f} → {r1['count effect (pts)']:.1f}",
                                 "similarity effect: strict → lenient-pairs": f"{r0['similarity effect (pts)']:.1f} → {r1['similarity effect (pts)']:.1f}",
                                 "outcome with pairs accepted": r1["outcome (paired bootstrap)"],
                                 "difference CI": r1["difference CI"]})
        table(pd.DataFrame(rows))

    (OUT / "RESULTS.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
