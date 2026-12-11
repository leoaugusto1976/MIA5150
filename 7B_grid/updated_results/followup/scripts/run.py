"""Run one follow-up experiment.  Usage:

  python run.py repro3b           # A: the team's full 3B grid, again, on this Mac (16,716 prompts)
  python run.py core7b            # B: 7B (4-bit) core = main + retriever top-5, name + description (3,980)
  python run.py extra7b           # B+: 7B oracle + padded, name + description (2,388 + 796)
  python run.py formats7b         # B++: 7B main + retriever top-5 + padded, name only and JSON (9,552)
  python run.py metatool3b        # C: MetaTool "similar choices", as published + shuffled order (1,990)
  python run.py metatool7b        # C: same with 7B
  python run.py renamed3b         # D: contamination check, tools renamed to neutral codes (3,184)

Add --limit N to run only the first N jobs (smoke test).  Every run can be stopped and restarted.
"""
import argparse
import json
import random
import re
import time

import common as C

MODELS = {
    "3b": ("hf", "Qwen/Qwen2.5-3B-Instruct"),
    "7b": ("mlx", "mlx-community/Qwen2.5-7B-Instruct-4bit"),
}


# ---------------------------------------------------------------- jobs
def grid_jobs(prompter, blocks, formats, key_prefix=""):
    """Rebuild jobs from the team's records: same tool lists, same order, same keys."""
    recs = C.team_records()
    queries = C.queries_by_request()
    # padding target = token length of the matching 50-tool prompt, as recorded by the team
    target = {(r["format"], r["distractor_type"], r["seed"], r["request_id"]): r["prompt_tokens"]
              for r in recs if r["block"] == "main" and r["n_tools"] == 50}
    jobs = []
    for r in recs:
        if r["block"] not in blocks or r["format"] not in formats:
            continue
        q = queries[r["request_id"]]
        if r["block"] == "padded":
            t = target[(r["format"], r["distractor_type"], r["seed"], r["request_id"])]
            messages = prompter.padded_messages(q, r["tools"], r["format"], t)
        else:
            messages = C.build_messages(q, r["tools"], r["format"])
        job = {k: r[k] for k in ("block", "format", "request_id", "correct_tool", "distractor_type", "seed",
                                 "n_tools", "tools", "correct_in_list", "position", "key")}
        job.update(messages=messages, team_prompt_tokens=r["prompt_tokens"], team_answer=r["answer"],
                   team_strict=r["strict"])
        if key_prefix:
            job["key"] = key_prefix + job["key"]
        jobs.append(job)
    return jobs


def renamed_jobs():
    """D: main grid, name + description, every tool shown under a neutral code (descriptions unchanged)."""
    names = C.neutral_names()
    queries = C.queries_by_request()
    jobs = []
    for r in C.team_records():
        if r["block"] != "main" or r["format"] != "name_desc":
            continue
        shown = [names[t] for t in r["tools"]]
        job = {k: r[k] for k in ("format", "request_id", "correct_tool", "distractor_type", "seed",
                                 "n_tools", "tools", "correct_in_list", "position")}
        job.update(block="renamed", shown_tools=shown, key="renamed|" + r["key"],
                   messages=C.build_messages(queries[r["request_id"]], r["tools"], "name_desc", display=names))
        jobs.append(job)
    return jobs


TOOL_LINE = re.compile(r"^(\d+)\. tool name: (.*?), tool description: (.*)$", re.M)


def metatool_jobs():
    """C: MetaTool Task 2, Subtask 1 ("similar choices"), the authors' prompt verbatim.
    'published': as released (the correct tool is listed first in all 995 prompts);
    'shuffled' : the same 10 tool lines in a random order (seeded), renumbered; nothing else changed."""
    data = json.loads((C.DATA / "metatool_task2_subtask1_35e81bb.json").read_text(encoding="utf-8"))
    jobs = []
    for i, e in enumerate(data):
        p = e["action_prompt"]
        lines = TOOL_LINE.findall(p)
        assert len(lines) == 10, i
        tools = [name for _, name, _ in lines]
        for variant in ("published", "shuffled"):
            if variant == "published":
                prompt, order = p, tools
            else:
                rng = random.Random(f"metatool-shuffle-{i}")
                perm = lines[:]
                rng.shuffle(perm)
                block = "\n".join(f"{k + 1}. tool name: {n}, tool description: {d}" for k, (_, n, d) in enumerate(perm))
                old = "\n".join(f"{a}. tool name: {n}, tool description: {d}" for a, n, d in lines)
                assert old in p
                prompt, order = p.replace(old, block), [n for _, n, _ in perm]
            jobs.append({"block": f"metatool_{variant}", "format": "metatool", "request_id": i,
                         "correct_tool": e["tool"], "query": e["query"], "n_tools": 10, "tools": order,
                         "correct_in_list": e["tool"] in order, "position": order.index(e["tool"]),
                         "key": f"metatool|{variant}|{i}",
                         "messages": [{"role": "user", "content": prompt}]})
    return jobs


# ---------------------------------------------------------------- models
def hf_backend(model_id, max_new_tokens):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    # load on the CPU, then move: device_map="mps" exits silently with this torch/transformers pair
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16).to("mps")
    model.eval()

    def generate(job):
        ids = tok.apply_chat_template(job["messages"], add_generation_prompt=True, return_dict=True,
                                      return_tensors="pt")["input_ids"].to("mps")
        torch.mps.synchronize(); t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens,
                                 do_sample=False, temperature=None, top_p=None, top_k=None,
                                 pad_token_id=tok.eos_token_id)
        torch.mps.synchronize()
        answer = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        return answer, int(ids.shape[1]), int(out.shape[1] - ids.shape[1]), time.perf_counter() - t0
    return generate


def mlx_backend(model_id, max_new_tokens):
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler
    model, tok = load(model_id)
    sampler = make_sampler(temp=0.0)                      # greedy

    def generate(job):
        ids = tok.apply_chat_template(job["messages"], add_generation_prompt=True, tokenize=True)
        if isinstance(ids, dict) or hasattr(ids, "keys"):
            ids = ids["input_ids"]
        t0 = time.perf_counter()
        text, n_new = "", 0
        for resp in stream_generate(model, tok, prompt=ids, max_tokens=max_new_tokens, sampler=sampler):
            text += resp.text
            n_new = resp.generation_tokens
        return text, len(ids), int(n_new), time.perf_counter() - t0
    return generate


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=["repro3b", "core7b", "extra7b", "formats7b", "metatool3b", "metatool7b", "renamed3b"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--sample", type=int, default=None, help="random sample of N jobs (seed 2026), instead of all")
    ap.add_argument("--out", default=None, help="override the results file (e.g. for a smoke test)")
    args = ap.parse_args()

    size = "7b" if args.exp.endswith("7b") else "3b"
    backend, model_id = MODELS[size]
    max_new = 32 if args.exp.startswith("metatool") else 16
    parser = "first_mention" if args.exp.startswith("metatool") else "strict"

    if args.exp in ("repro3b", "core7b", "extra7b", "formats7b"):
        prompter = C.Prompter()
        if args.exp == "repro3b":
            jobs = grid_jobs(prompter, {"main", "retriever_top5", "oracle", "padded"}, {"name_only", "name_desc", "json"})
            assert len(jobs) == 16716, len(jobs)
        elif args.exp == "core7b":
            jobs = grid_jobs(prompter, {"main", "retriever_top5"}, {"name_desc"})
            assert len(jobs) == 3980, len(jobs)
        elif args.exp == "formats7b":
            # the two formats 7B had not run; same blocks as the 3B grid has for these formats
            jobs = grid_jobs(prompter, {"main", "retriever_top5", "padded"}, {"name_only", "json"})
            assert len(jobs) == 9552, len(jobs)
        else:
            jobs = grid_jobs(prompter, {"oracle", "padded"}, {"name_desc"})
            assert len(jobs) == 2388 + 796, len(jobs)
        # the prompts must be token-for-token as long as the team's
        bad = [j["key"] for j in jobs if prompter.n_tokens(j["messages"]) != j["team_prompt_tokens"]]
        print(f"prompt-length check: {len(jobs) - len(bad)}/{len(jobs)} identical to the team's", flush=True)
        assert len(bad) <= len(jobs) * 0.001, bad[:10]
        out = C.RESULTS / {"repro3b": "qwen3b_mac.jsonl", "core7b": "qwen7b_4bit.jsonl",
                           "extra7b": "qwen7b_4bit.jsonl", "formats7b": "qwen7b_4bit_formats.jsonl"}[args.exp]
    elif args.exp == "renamed3b":
        jobs = renamed_jobs()
        assert len(jobs) == 3184, len(jobs)
        out = C.RESULTS / "qwen3b_renamed.jsonl"
    else:
        jobs = metatool_jobs()
        assert len(jobs) == 1990, len(jobs)
        out = C.RESULTS / f"metatool_{size}.jsonl"

    if args.sample:
        jobs = random.Random(2026).sample(jobs, args.sample)
    if args.limit:
        jobs = jobs[:args.limit]
    if args.out:
        out = C.RESULTS / args.out

    gen = (hf_backend if backend == "hf" else mlx_backend)(model_id, max_new)
    C.run_jobs(jobs, out, gen, f"{model_id} [{backend}]", parser=parser)


if __name__ == "__main__":
    main()
