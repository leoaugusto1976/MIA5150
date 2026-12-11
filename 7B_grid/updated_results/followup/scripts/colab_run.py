"""Run the 7B jobs on a Colab GPU (T4), with bitsandbytes 4-bit, saving to Google Drive.

Same jobs, prompts, parser and run loop as run.py; only the model backend differs
(bitsandbytes 4-bit NF4 instead of MLX 4-bit, because MLX does not run on CUDA).

  python colab_run.py core7b --limit 300 --out crosscheck_t4.jsonl   # cross-check sample first
  python colab_run.py core7b                                          # 3,980 prompts
  python colab_run.py metatool7b                                      # 1,990 prompts
  python colab_run.py extra7b                                         # 3,184 prompts
  python colab_run.py formats7b                                       # 9,552 prompts (name only + JSON)

Results go to /content/drive/MyDrive/followup_results/colab_t4/. Each run resumes if the session drops.
"""
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C          # noqa: E402
import run as R             # noqa: E402

DRIVE_DIR = Path("/content/drive/MyDrive/followup_results/colab_t4")
DRIVE_DIR.mkdir(parents=True, exist_ok=True)
C.RESULTS = DRIVE_DIR
MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"


def cuda_backend(model_id, max_new_tokens):
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_compute_dtype=torch.float16),
        device_map="cuda:0")
    model.eval()

    def generate(job):
        ids = tok.apply_chat_template(job["messages"], add_generation_prompt=True, return_dict=True,
                                      return_tensors="pt")["input_ids"].to("cuda:0")
        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens,
                                 do_sample=False, temperature=None, top_p=None, top_k=None,
                                 pad_token_id=tok.eos_token_id)
        torch.cuda.synchronize()
        answer = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        return answer, int(ids.shape[1]), int(out.shape[1] - ids.shape[1]), time.perf_counter() - t0
    return generate


# use the CUDA backend for the 7B jobs; the 3B jobs are not run here
R.hf_backend = cuda_backend
R.MODELS["7b"] = ("hf", MODEL_ID)

if __name__ == "__main__":
    if not sys.argv[1:] or not sys.argv[1].endswith("7b"):
        sys.exit("colab_run.py runs the 7B experiments only: core7b, extra7b, formats7b, metatool7b")
    R.main()
