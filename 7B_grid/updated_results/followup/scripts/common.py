"""Shared code for the follow-up runs.

Prompt, padding, parser and scoring are copied from the team notebook
(3B_grid/experiment_colab_3B_grid.ipynb, cells 48, 53, 58, 59, 60), so the
prompts here are identical to the ones the team ran on Colab.

Jobs are rebuilt from the team's own result file (3B_grid/results/qwen3b.jsonl):
every record there holds the exact tool list, in order, that was shown to the
model. That way the lists cannot drift.
"""
import json
import random
import re
import string
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]          # MIA5150-main/
TEAM = PROJECT / "3B_grid"
FOLLOWUP = PROJECT / "followup"
RESULTS = FOLLOWUP / "results"
DATA = FOLLOWUP / "data"

TOKENIZER_ID = "Qwen/Qwen2.5-3B-Instruct"   # Qwen2.5 3B and 7B share one tokenizer

# ---------------------------------------------------------------- data
DESCRIPTIONS = json.loads((DATA / "plugin_des_e1029bc.json").read_text(encoding="utf-8"))
DECK = sorted(DESCRIPTIONS)


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def team_records():
    return load_jsonl(TEAM / "results" / "qwen3b.jsonl")


def queries_by_request():
    return {r["request_id"]: r["query"] for r in load_jsonl(TEAM / "data" / "tool_lists.jsonl")}


# ---------------------------------------------------------------- prompts (team notebook, cell 48)
INSTRUCTION = ("You are given a user request and a list of tools. Choose the ONE tool that best solves the request.\n"
               "Answer with the exact tool name only, and nothing else.")


def format_tools(tools, fmt, descriptions=DESCRIPTIONS, display=None):
    """display: optional {real name -> name shown to the model} (contamination check)."""
    show = (lambda t: display[t]) if display else (lambda t: t)
    if fmt == "name_only":
        return "\n".join(f"- {show(t)}" for t in tools)
    if fmt == "name_desc":
        return "\n".join(f"- {show(t)}: {descriptions[t]}" for t in tools)
    if fmt == "json":
        return "\n".join(json.dumps({"name": show(t), "description": descriptions[t]}, ensure_ascii=False) for t in tools)
    raise ValueError(fmt)


def build_messages(query, tools, fmt="name_desc", filler="", display=None):
    middle = f"\n\n{filler}" if filler else ""
    user = f"{INSTRUCTION}\n\nTools:\n{format_tools(tools, fmt, display=display)}{middle}\n\nUser request: {query}\n\nTool name:"
    return [{"role": "user", "content": user}]


class Prompter:
    """Holds the tokenizer and the filler, for token counts and padding (cells 48 and 53)."""

    def __init__(self):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(TOKENIZER_ID)
        filler = (TEAM / "data" / "filler.txt").read_text(encoding="utf-8")
        start_sentence = "Man does not stand in awe of man"
        words = filler.split()
        start = len(filler[:filler.index(start_sentence)].split())
        self.filler_clean = " ".join(words[start:start + 1700])
        assert self.filler_clean.startswith(start_sentence)
        self.filler_ids = self.tok(self.filler_clean, add_special_tokens=False)["input_ids"]

    def ids(self, messages):
        return self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                            return_dict=True)["input_ids"]

    def n_tokens(self, messages):
        return len(self.ids(messages))

    def padded_messages(self, query, tools5, fmt, target, max_rounds=10):
        k = target - self.n_tokens(build_messages(query, tools5, fmt))
        best = None
        for _ in range(max_rounds):
            messages = build_messages(query, tools5, fmt, self.tok.decode(self.filler_ids[:k]))
            diff = target - self.n_tokens(messages)
            if best is None or abs(diff) < abs(best[1]):
                best = (messages, diff)
            if diff == 0:
                break
            k += diff
        messages, diff = best
        assert abs(diff) <= 1, f"padding is {diff} tokens off target {target}"
        return messages


# ---------------------------------------------------------------- parser (team notebook, cell 58)
STRIP_CHARS = "`'\"*.:- "


def parse_strict(answer, tools):
    lines = answer.strip().splitlines()
    first = lines[0].strip().strip(STRIP_CHARS).strip() if lines else ""
    lookup = {t.lower(): t for t in tools}
    return lookup.get(first.lower())


def _spans(answer, tools):
    spans = [(m.start(), m.end(), t) for t in tools
             for m in re.finditer(r"(?<!\w)" + re.escape(t) + r"(?!\w)", answer, re.IGNORECASE)]
    # drop a match lying inside a longer one (URLTool inside PDF&URLTool)
    return [(s, e, t) for s, e, t in spans
            if not any(s2 <= s and e <= e2 and (e2 - s2) > (e - s) for s2, e2, _ in spans)]


def parse_lenient(answer, tools):
    found = {t for _, _, t in _spans(answer, tools)}
    return found.pop() if len(found) == 1 else None


def parse_first_mention(answer, tools):
    """Used for the MetaTool reproduction, whose prompt asks for a name plus an explanation:
    the tool named first in the answer (None if no listed tool is named)."""
    spans = sorted(_spans(answer, tools))
    return spans[0][2] if spans else None


def score(prediction, correct):
    if prediction is None:
        return "invalid"
    return "correct" if prediction == correct else "wrong"


# ---------------------------------------------------------------- contamination check: neutral names
def neutral_names(seed=2026):
    """Each of the 199 tools gets a fixed code such as tool_k7q2 (same code in every prompt)."""
    rng = random.Random(seed)
    alphabet = string.ascii_lowercase + string.digits
    codes = set()
    while len(codes) < len(DECK):
        codes.add("tool_" + "".join(rng.choice(alphabet) for _ in range(4)))
    codes = sorted(codes)
    rng.shuffle(codes)
    return dict(zip(DECK, codes))


# ---------------------------------------------------------------- run loop (team notebook, cell 60)
def run_jobs(jobs, out_file, generate_fn, model_name, parser="strict", log_every=100):
    """Answer every job not yet in out_file; append each result at once (safe to stop and restart)."""
    out_file = Path(out_file)
    done = set()
    if out_file.exists():
        done = {json.loads(l)["key"] for l in out_file.read_text(encoding="utf-8").splitlines() if l.strip()}
    todo = [j for j in jobs if j["key"] not in done]
    print(f"[{time.strftime('%H:%M:%S')}] {out_file.name}: {len(jobs)} jobs, {len(jobs) - len(todo)} done, "
          f"{len(todo)} to run", flush=True)
    t_start = time.time()
    with open(out_file, "a", encoding="utf-8") as f:
        for i, j in enumerate(todo, 1):
            answer, prompt_tokens, new_tokens, seconds = generate_fn(j)
            shown = j.get("shown_tools", j["tools"])           # names as the model saw them
            back = dict(zip(shown, j["tools"]))                # shown name -> real name
            if parser == "first_mention":
                pred = parse_first_mention(answer, shown)
                strict = parse_strict(answer, shown)
            else:
                pred = strict = parse_strict(answer, shown)
            lenient = parse_lenient(answer, shown)
            pred, strict, lenient = (back.get(p) if p else None for p in (pred, strict, lenient))
            record = {k: v for k, v in j.items() if k not in ("messages", "prompt_text")}
            record.update({"model": model_name, "answer": answer,
                           "strict": score(strict, j["correct_tool"]), "lenient": score(lenient, j["correct_tool"]),
                           "main_score": score(pred, j["correct_tool"]), "prediction": pred,
                           "prompt_tokens": prompt_tokens, "new_tokens": new_tokens, "seconds": seconds})
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            if i % log_every == 0 or i == len(todo):
                el = time.time() - t_start
                print(f"[{time.strftime('%H:%M:%S')}]   {i}/{len(todo)}  {el / i:.2f} s/prompt  "
                      f"eta {el / i * (len(todo) - i) / 60:.0f} min", flush=True)
