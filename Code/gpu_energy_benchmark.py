"""
Multi-model, multi-dataset SLM benchmark with measured GPU energy.

What changed relative to the first full run (see CHANGES.md for the full list):

* Latency is timed with time.perf_counter() around model.generate() (or the
  log-likelihood forward pass) plus torch.cuda.synchronize() only.  It no
  longer includes tokenisation, decoding, or the power-monitor thread's
  50 ms sleep, which previously quantised every latency to ~50 ms steps.
* Energy is read over tick-aligned *energy windows* spanning many
  consecutive single-sample generations; the idle correction is applied to
  the window total (never clipped) and the window's net energy is
  attributed back to its samples (see common/gpu_energy.py).
* Multiple-choice tasks (MMLU, PIQA, Social IQA) are scored two ways and both
  are recorded (Scoring_Method column): "generative" (the original
  constrained-generation protocol) and "loglik" (lm-eval-style
  log-likelihood ranking of the answer options).
* Only the newly generated tokens are decoded into Generated_Output.
* Chat/instruct models use their tokenizer's own chat template
  (--legacy-templates restores the old hand-written ones).
* PIQA is the real PIQA (goal/sol1/sol2); the old PIQA.csv was Social IQA and
  is kept as SocialIQA.csv.
"""

import argparse
import hashlib
import json
import os
import platform
import random
import re
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import paths as slm_paths

os.environ["HF_HOME"] = str(slm_paths.hf_cache_dir())
os.environ["HF_HUB_CACHE"] = str(slm_paths.hf_cache_dir())

import numpy as np
import pandas as pd
import psutil
import torch
import warnings
from tqdm import tqdm

warnings.filterwarnings("ignore")

from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

# ------------------------------------------------------------------
# Compatibility shim for models that ship their own (older) modelling
# code via trust_remote_code -- MobileLLM-1B in particular.  Its
# prepare_inputs_for_generation() calls Cache methods that newer
# transformers versions removed (get_max_length, seen_tokens,
# get_usable_length), which crashes generate() with an AttributeError.
# Run 1's harness caught errors from generate() and silently retried
# with use_cache=False, so MobileLLM very likely ran WITHOUT a KV cache
# in run 1 (consistent with its unusually high latency for a 1B model),
# which is much slower and costs far more energy.  Here
# we restore the old methods with their old meaning so MobileLLM runs
# with the KV cache like every other model.
# ------------------------------------------------------------------
try:
    from transformers.cache_utils import DynamicCache as _DynamicCache

    if not hasattr(_DynamicCache, "get_max_length"):
        # A DynamicCache has no maximum length; the old method returned None.
        _DynamicCache.get_max_length = lambda self: None
    if not hasattr(_DynamicCache, "seen_tokens"):
        # Settable so that older cache code that assigns self.seen_tokens still works.
        _DynamicCache.seen_tokens = property(lambda self: self.get_seq_length(), lambda self, v: None)
    if not hasattr(_DynamicCache, "get_usable_length"):
        _DynamicCache.get_usable_length = lambda self, new_seq_length, layer_idx=0: self.get_seq_length(layer_idx)
except Exception as _e:  # pragma: no cover
    print(f"Note: DynamicCache compatibility shim not applied ({_e})")

from common.gpu_energy import EnergyWindowMeter, GPUMonitor
from common.loglik import score_choices
from common import tasks as T

CODE_VERSION_LABEL = "2026-11-official-mmlu-v6-leadin"


def _code_fingerprint() -> str:
    """SHA-256 (first 12 hex) of the code that produces answers and energy numbers:
    this file plus every Code/common/*.py.  Any edit to them -- even a comment --
    changes CODE_VERSION, so a resumed pass whose saved settings carry another
    version is moved aside (*.stale_<time>) and re-run instead of being reused.
    Line endings are normalised so a CRLF checkout gives the same fingerprint."""
    here = Path(__file__).resolve().parent
    files = [Path(__file__).resolve()] + sorted((here / "common").glob("*.py"))
    h = hashlib.sha256()
    for f in files:
        h.update(f.relative_to(here).as_posix().encode() + b"\0")
        h.update(f.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()[:12]


# e.g. "2026-10-energy-windows-v4-resume+3f9c2a1b7d04" (label kept for humans, hash for safety)
CODE_VERSION = f"{CODE_VERSION_LABEL}+{_code_fingerprint()}"


# ============================================================
# Device & dtype helpers
# ============================================================
def get_device(device_override: Optional[str] = None) -> str:
    if device_override == "cuda" and torch.cuda.is_available():
        return "cuda"
    if device_override == "mps":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        print("Warning: MPS requested but not available; using CPU")
        return "cpu"
    if device_override == "cpu":
        return "cpu"
    if device_override == "cuda":
        print("Warning: --device cuda requested but CUDA is not available; auto-detecting")
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_default_dtype(device: str) -> torch.dtype:
    if device == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float16 if device == "mps" else torch.float32


def device_sync(device: str):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        try:
            torch.mps.synchronize()
        except Exception:
            pass


# ============================================================
# Model configurations
# ============================================================
MODELS = {
    "phi3-mini": {
        "name": "microsoft/Phi-3-mini-4k-instruct",
        "type": "instruct",
        # Transformers has a native Phi-3 implementation. The repo's own remote
        # modelling_phi3.py is written for older transformers and crashes in
        # generate() ('DynamicCache' object has no attribute 'seen_tokens').
        "trust_remote_code": False,
        "legacy_template": "<user>\n{prompt}<end>\n<assistant>",
        "max_context": 4096,
    },
    "tinyllama": {
        "name": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "type": "chat",
        "legacy_template": "<system>\nYou are a helpful assistant.</s>\n<user>\n{prompt}</s>\n<assistant>",
        "max_context": 2048,
    },
    "gemma-2b": {
        "name": "google/gemma-2b",
        "type": "base",
        "legacy_template": "{prompt}",
        "max_context": 8192,
        "gated": True,
    },
    "qwen2.5-3b": {
        "name": "Qwen/Qwen2.5-3B",
        "type": "base",
        "legacy_template": "{prompt}",
        "max_context": 32768,
    },
    "olmo-1b": {
        "name": "allenai/OLMo-1B-hf",
        "type": "base",
        "legacy_template": "{prompt}",
        "max_context": 2048,
    },
    "mobilellm": {
        "name": "facebook/MobileLLM-1B",
        "type": "base",
        "legacy_template": "{prompt}",
        "max_context": 2048,
        "gated": True,
        # MobileLLM's repo does not ship a usable fast tokenizer; it uses the
        # LLaMA-2 SentencePiece vocabulary.
        "tokenizer_override": "hf-internal-testing/llama-tokenizer",
    },
    # ---- newer models (added for the revision; all base / pre-trained checkpoints) ----
    # All have native Transformers implementations, so remote code is not trusted.
    # Qwen3 needs transformers >= 4.51; Gemma 3 >= 4.50 (4.53+ for gemma-3-4b-pt with
    # AutoModelForCausalLM); Llama 3.2 and Gemma 3 are gated: accept the licence on
    # huggingface.co with the account whose HF_TOKEN the jobs use.
    "qwen3-1.7b": {
        "name": "Qwen/Qwen3-1.7B-Base",
        "type": "base",
        "legacy_template": "{prompt}",
        "max_context": 32768,
        "trust_remote_code": False,
    },
    "qwen3-4b": {
        "name": "Qwen/Qwen3-4B-Base",
        "type": "base",
        "legacy_template": "{prompt}",
        "max_context": 32768,
        "trust_remote_code": False,
    },
    "llama3.2-1b": {
        "name": "meta-llama/Llama-3.2-1B",
        "type": "base",
        "legacy_template": "{prompt}",
        "max_context": 131072,
        "gated": True,
        "trust_remote_code": False,
    },
    "llama3.2-3b": {
        "name": "meta-llama/Llama-3.2-3B",
        "type": "base",
        "legacy_template": "{prompt}",
        "max_context": 131072,
        "gated": True,
        "trust_remote_code": False,
    },
    "gemma3-1b": {
        "name": "google/gemma-3-1b-pt",
        "type": "base",
        "legacy_template": "{prompt}",
        "max_context": 32768,
        "gated": True,
        "trust_remote_code": False,
    },
    "gemma3-4b": {
        # Multimodal checkpoint (text decoder + SigLIP vision tower).  Only text is fed;
        # the vision tower stays loaded but idle.  Its parameters are recorded separately
        # in run_metadata (num_parameters_text excludes them).
        "name": "google/gemma-3-4b-pt",
        "type": "base",
        "legacy_template": "{prompt}",
        "max_context": 131072,
        "gated": True,
        "trust_remote_code": False,
    },
}


# ============================================================
# CPU energy estimate (only used for --device cpu; TDP heuristic)
# ============================================================
def estimate_cpu_energy(duration_s: float, cpu_percent_avg: Optional[float]) -> Tuple[float, float]:
    cpu_count = psutil.cpu_count(logical=True) or 1
    tdp = 15 if cpu_count <= 4 else (65 if cpu_count <= 16 else 125)
    util = (cpu_percent_avg / 100.0) if cpu_percent_avg else 0.8
    power = tdp * util * 0.9
    return power * duration_s, power


class CPUMonitor:
    def __init__(self, interval: float = 0.1):
        self.interval = interval
        self.vals: List[float] = []
        self._stop = threading.Event()
        self._thread = None

    def _loop(self):
        psutil.cpu_percent(interval=None)
        while not self._stop.wait(self.interval):
            self.vals.append(psutil.cpu_percent(interval=None))

    def start(self):
        self.vals = []
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> float:
        self._stop.set()
        if self._thread:
            self._thread.join()
        return sum(self.vals) / len(self.vals) if self.vals else 0.0


# ============================================================
# Model loading
# ============================================================
def load_model_and_tokenizer(model_key: str, device: str):
    cfg = MODELS[model_key]
    name = cfg["name"]
    print(f"\nLoading model: {name}")
    dtype = get_default_dtype(device)
    tok_name = cfg.get("tokenizer_override", name)
    remote = cfg.get("trust_remote_code", True)
    tokenizer = AutoTokenizer.from_pretrained(tok_name, trust_remote_code=remote, legacy=True) \
        if "tokenizer_override" in cfg else AutoTokenizer.from_pretrained(tok_name, trust_remote_code=remote)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Keep the END of a long prompt (the question / "Answer:" cue) if it must be cut.
    tokenizer.truncation_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        name, dtype=dtype, low_cpu_mem_usage=True, trust_remote_code=remote
    ).to(device)
    model.eval()
    print(f"Model loaded: {name} on {device} ({dtype})")
    return tokenizer, model, cfg, str(dtype)


def model_revision(name: str) -> str:
    """Commit hash of the downloaded snapshot, for the run metadata."""
    try:
        from huggingface_hub import snapshot_download

        p = snapshot_download(name, local_files_only=True)
        return Path(p).name
    except Exception:
        return "unknown"


# ============================================================
# Prompt rendering
# ============================================================
def render_prompt(task_prompt: str, dtype: str, tokenizer, model_cfg: Dict, legacy: bool) -> Tuple[str, bool, str]:
    """Returns (text, add_special_tokens, template_name)."""
    if dtype == "code_generation":
        # HumanEval prompts are completion-style; no chat template (as in run 1).
        return task_prompt, True, "none"
    if legacy:
        return model_cfg["legacy_template"].format(prompt=task_prompt), True, "legacy"
    if model_cfg["type"] in ("chat", "instruct") and getattr(tokenizer, "chat_template", None):
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": task_prompt}], tokenize=False, add_generation_prompt=True
        )
        # The rendered template already contains BOS where the model expects it.
        return text, False, "hf_chat_template"
    return task_prompt, True, "none"


# HumanEval stop sequences of the official Codex evaluation (Chen et al., 2021):
# generation ends at the first top-level line after the function body.
CODE_STOP_STRINGS = ["\nclass", "\ndef", "\n#", "\nif", "\nprint"]

CODE_INSTRUCTION = (
    "Complete the following Python function. Reply with the complete function "
    "(including its signature) in a single ```python code block, and nothing else.\n\n"
    "```python\n{prompt}```"
)


def code_prompt_mode(model_cfg: Dict, args) -> str:
    """How HumanEval is posed to a model.

    completion -- standard HumanEval: the raw prompt (signature + docstring) and the
                  model writes the body; generation stops at the Codex stop sequences.
                  Default for base (not instruction-tuned) models.
    instruct   -- the prompt inside an instruction, wrapped in the model's chat
                  template; the answer is taken from the ```python block.
                  Default for chat/instruct models.
    legacy     -- run 1's instruction header + "# Your solution:" with no chat
                  template (base models mostly looped or stopped immediately on it).
    """
    if args.code_prompt != "auto":
        return args.code_prompt
    return "instruct" if model_cfg["type"] in ("chat", "instruct") else "completion"


def build_prompt(row, dtype: str, tokenizer, model_cfg: Dict, args) -> Tuple[str, bool, str]:
    """(text, add_special_tokens, template_name) for one generative request."""
    if dtype == "code_generation":
        mode = code_prompt_mode(model_cfg, args)
        if mode == "completion":
            return str(row["prompt"]), True, "code_completion"
        if mode == "instruct" and getattr(tokenizer, "chat_template", None):
            msg = CODE_INSTRUCTION.format(prompt=str(row["prompt"]))
            text = tokenizer.apply_chat_template([{"role": "user", "content": msg}], tokenize=False,
                                                 add_generation_prompt=True)
            return text, False, "code_instruct_chat_template"
        return T.generation_prompt(row, dtype, args.summ_max_chars), True, "code_legacy"
    return render_prompt(T.generation_prompt(row, dtype, args.summ_max_chars), dtype, tokenizer, model_cfg,
                         args.legacy_templates)


# ============================================================
# Generation
# ============================================================
def generation_kwargs(dtype: str, cfg: Dict, args, tokenizer, model_cfg: Optional[Dict] = None) -> Tuple[Dict, str]:
    if cfg["multiple_choice"]:
        max_new = args.mc_max_new_tokens or cfg["max_new_tokens"]
        kw, dec = {"max_new_tokens": max_new, "do_sample": False}, "greedy"
    elif dtype == "code_generation":
        max_new = args.code_max_new_tokens or cfg["max_new_tokens"]
        if args.code_decoding == "greedy":
            kw, dec = {"max_new_tokens": max_new, "do_sample": False}, "greedy"
        else:
            kw = {"max_new_tokens": max_new, "do_sample": True, "temperature": args.code_temperature, "top_p": 0.95}
            dec = f"sample(T={args.code_temperature},p=0.95)"
        if model_cfg is not None and code_prompt_mode(model_cfg, args) == "completion":
            kw["stop_strings"] = CODE_STOP_STRINGS
            dec += "+codex_stops"
    else:
        kw = {"max_new_tokens": cfg["max_new_tokens"], "do_sample": True, "temperature": 0.7, "top_p": 0.9}
        dec = "sample(T=0.7,p=0.9)"
    # Short-answer tasks: stop at the end of the first answer line (lm-eval style
    # "until: ['\n']").  Otherwise base models keep generating new questions until
    # max_new_tokens, so their energy measures the token budget, not the answer.
    if args.answer_stops and (cfg["multiple_choice"] or dtype == "question_answer"):
        kw["_answer_stops"] = ["\n"]
        dec += "+stop_newline"
    # Base models have no end-of-turn signal for "Summary:", so they copy or repeat
    # text until max_new_tokens (Gemma/OLMo/MobileLLM: 80-100% in the smoke test).
    # Stop at the end of the first summary paragraph; lead-in lines ending in ':'
    # and blank lines are skipped.  Chat/instruct models stop on their own (EOS).
    if (dtype == "text_summarization" and args.summ_stops and model_cfg is not None
            and model_cfg.get("type") == "base"):
        kw["_answer_stops"] = ["\n"]
        kw["_skip_leadin"] = True
        dec += "+stop_first_paragraph"
    kw["pad_token_id"] = tokenizer.pad_token_id
    kw["eos_token_id"] = tokenizer.eos_token_id
    return kw, dec


_SENTENCE = re.compile(r"[^.!?\n]+[.!?]")


def repeated_sentence_index(body: str, min_words: int = 4) -> Optional[int]:
    """Start of the first sentence (>= min_words words) that repeats an earlier
    sentence of the same generation, comparing lower-cased words only; None if
    nothing repeats.  Base models often restate their summary in a loop."""
    seen = set()
    for m in _SENTENCE.finditer(body):
        key = " ".join(re.findall(r"[a-z0-9]+", m.group(0).lower()))
        if len(key.split()) >= min_words:
            if key in seen:
                return m.start()
            seen.add(key)
    return None


def answer_cut_index(body: str, stops: List[str], skip_leadin: bool = False) -> Optional[int]:
    """Index in ``body`` (generated text without leading whitespace) where the answer
    ends, i.e. the first stop string -- or None if no qualifying stop yet.

    skip_leadin=True (summarization, base models): a stop is ignored when the line
    it ends is empty or only a lead-in ending with ':' (e.g. MobileLLM's
    "The following text is a summary of the text above:"), so the summary that
    follows the lead-in is kept.  In that mode the answer also ends where the
    model starts repeating a sentence it already wrote (repeated_sentence_index)."""
    rep_i = repeated_sentence_index(body) if skip_leadin else None
    i = _first_stop(body, stops, skip_leadin)
    cands = [x for x in (i, rep_i) if x is not None]
    return min(cands) if cands else None


def _first_stop(body: str, stops: List[str], skip_leadin: bool) -> Optional[int]:
    pos = 0
    while True:
        hits = [(i, st) for st in stops for i in [body.find(st, pos)] if i != -1]
        if not hits:
            return None
        i, st = min(hits)
        line = body[:i].rsplit("\n", 1)[-1].strip()
        # A line that is empty or only a lead-in ending with ':' (e.g. TinyLlama's
        # "Answer:" followed by the letter on the NEXT line) does not end the answer.
        # Before 2026-11-15 this applied only to summaries, so "Answer:\nA" was cut to
        # "Answer:" and scored as invalid.
        if line == "" or line.endswith(":"):
            pos = i + len(st)
            continue
        return i


class StopAfterAnswer(StoppingCriteria):
    """Stops generation once the newly generated text contains a qualifying stop
    string (see answer_cut_index), ignoring leading whitespace so an answer that
    starts with a newline is not cut to nothing.  Used for short answers (MC, QA)
    and for base-model summaries, where base models otherwise keep writing new
    questions or repeat the summary until the token limit."""

    def __init__(self, tokenizer, prompt_len: int, stops: List[str], skip_leadin: bool = False):
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len
        self.stops = stops
        self.skip_leadin = skip_leadin

    def __call__(self, input_ids, scores, **kwargs):
        text = self.tokenizer.decode(input_ids[0, self.prompt_len:], skip_special_tokens=True).lstrip()
        done = answer_cut_index(text, self.stops, self.skip_leadin) is not None
        return torch.full((input_ids.shape[0],), done, dtype=torch.bool, device=input_ids.device)


def cut_after_answer(text: str, stops: List[str], skip_leadin: bool = False) -> str:
    """Trim generated text at the end of the answer (first qualifying stop string)."""
    body = text.lstrip()
    i = answer_cut_index(body, stops, skip_leadin)
    out = body if i is None else body[:i].rstrip()
    if skip_leadin:
        # drop lead-in lines such as "The following text is a summary of the text above:"
        lines = out.split("\n")
        while len(lines) > 1 and (lines[0].strip() == "" or lines[0].strip().endswith(":")):
            lines.pop(0)
        out = "\n".join(lines).strip()
    return out


def run_generation(model, tokenizer, text: str, add_special: bool, gen_kw: Dict,
                   max_input_tokens: int, device: str, seed: int):
    full_len = len(tokenizer(text, add_special_tokens=add_special)["input_ids"])
    enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_input_tokens,
                    add_special_tokens=add_special)
    enc = {k: v.to(device) for k, v in enc.items()}
    if gen_kw.get("do_sample"):
        torch.manual_seed(seed)
        if device == "cuda":
            torch.cuda.manual_seed_all(seed)
    device_sync(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        gen_kw = dict(gen_kw)
        answer_stops = gen_kw.pop("_answer_stops", None)
        skip_leadin = gen_kw.pop("_skip_leadin", False)
        extra = {"tokenizer": tokenizer} if "stop_strings" in gen_kw else {}
        if answer_stops:
            extra["stopping_criteria"] = StoppingCriteriaList(
                [StopAfterAnswer(tokenizer, enc["input_ids"].shape[1], answer_stops, skip_leadin)])
        out = model.generate(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], **gen_kw, **extra)
    device_sync(device)
    t1 = time.perf_counter()
    n_in = enc["input_ids"].shape[1]
    new_ids = out[0, n_in:]
    # Decode prompt+answer and remove the decoded prompt, instead of decoding the new
    # tokens alone: SentencePiece/LLaMA tokenizers (MobileLLM, TinyLlama) drop the
    # leading space of the first token when it is decoded on its own, which turned a
    # 4-space HumanEval body indent into 3 spaces (IndentationError).
    full_text = tokenizer.decode(out[0].to("cpu"), skip_special_tokens=True)
    prompt_text = tokenizer.decode(enc["input_ids"][0].to("cpu"), skip_special_tokens=True)
    if full_text.startswith(prompt_text):
        text_out = full_text[len(prompt_text):]
    else:
        text_out = tokenizer.decode(new_ids.to("cpu"), skip_special_tokens=True)
    if answer_stops:
        text_out = cut_after_answer(text_out, answer_stops, skip_leadin)
    n_out = int(new_ids.shape[0])
    return {
        "t0": t0,
        "t1": t1,
        # Completion-style code (HumanEval base models): the output is the function
        # body and its first line's indentation is part of the program, so only
        # trailing whitespace is removed.  (.strip() here removed the first line's
        # 4-space indent and made every base-model program an IndentationError.)
        "text": text_out.rstrip() if "stop_strings" in gen_kw else text_out.strip(),
        "input_tokens": int(n_in),
        "output_tokens": n_out,
        "truncated": full_len > max_input_tokens,
        "hit_max_new": n_out >= gen_kw["max_new_tokens"],
    }


def run_loglik(model, tokenizer, row, dtype: str, max_len: int, device: str):
    ctx, conts = T.loglik_request(row, dtype)
    device_sync(device)
    t0 = time.perf_counter()
    res = score_choices(model, tokenizer, ctx, conts, max_length=max_len)
    device_sync(device)
    t1 = time.perf_counter()
    res.update(t0=t0, t1=t1)
    return res


# ============================================================
# Datasets
# ============================================================
def load_dataset(csv_path: str):
    df = T.load_dataset_file(csv_path)
    dtype = T.detect_dataset_type(df)
    cfg = T.DATASET_CONFIGS[dtype]
    in_col = cfg["input_column"]
    before = len(df)
    df = df[df[in_col].notna() & df[in_col].astype(str).str.strip().ne("")]
    if dtype == "question_answer":
        # Ask each question with at least one reference answer exactly once.  NQ-Open
        # already has one row per question (all accepted answers in `Answers`), so this
        # is a no-op there; it mattered for the run-1 file, which had one row per
        # annotator and 242 rows without an answer.
        if "Answers" not in df.columns:
            print("  WARNING: this QA file has no `Answers` column, so it is not the NQ-Open file. "
                  "Run `python Datasets/prepare_nq_open.py` first (CHANGES.md 2.17).")
        n0 = len(df)
        df = df[df["Answer"].notna() & df["Answer"].astype(str).str.strip().ne("")]
        df = df.drop_duplicates(subset=[in_col], keep="first")
        print(f"  QA: kept {len(df)} unique answerable questions (of {n0} rows)")
    df = df.reset_index().rename(columns={"index": "_orig_index"})
    print(f"Loaded {csv_path}: type={dtype}, {len(df)} valid rows (of {before})")
    return df, dtype, cfg


def select_samples(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    if n == -1 or n >= len(df):
        return df.reset_index(drop=True)
    return df.sample(n=n, random_state=seed).reset_index(drop=True)


# ============================================================
# Output helpers
# ============================================================
class RowSink:
    """Raw per-pass output: one CSV per (model, dataset, scoring, run), appended
    each time an energy window closes, so a crash loses at most one window.

    Resume (default): if the job is resubmitted, the existing CSV is reloaded and
    the pass continues where it stopped.
      * <scoring>_run<r>.settings.json  -- the settings the pass was started with.
        If they differ now (other code version, token budget, dataset file, ...),
        the old files are moved aside (*.stale_<time>) and the pass restarts, so
        results produced under different settings are never mixed.
      * <scoring>_run<r>.done           -- written when the pass finished; a done
        pass is skipped entirely (no idle measurement, no warm-up).
      * Energy windows are kept or redone as a whole: a window is kept only if
        all of its rows are present (the last line of a killed job may be cut
        off) and none of them recorded an error.  Dropping part of a window would
        break the window energy total.
    """

    def __init__(self, out_dir: str, model_key: str, dataset: str, scoring: str, run_idx: int,
                 settings: Dict, resume: bool = True):
        d = Path(out_dir) / model_key / dataset
        d.mkdir(parents=True, exist_ok=True)
        stem = f"{scoring}_run{run_idx}"
        self.path = d / f"{stem}.csv"
        self.settings_path = d / f"{stem}.settings.json"
        self.done_path = d / f"{stem}.done"
        self.rows: List[Dict] = []
        self.done_ids = set()
        self.label = f"{model_key}|{dataset}|{scoring}|run{run_idx}"
        settings = json.loads(json.dumps(settings, default=str))

        old_settings = None
        if self.settings_path.exists():
            try:
                old_settings = json.loads(self.settings_path.read_text())
            except Exception:
                old_settings = None

        if not resume:
            self._clear()
        elif self.path.exists() or self.done_path.exists():
            if old_settings != settings:
                stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
                for f in [self.path, self.settings_path, self.done_path]:
                    if f.exists():
                        f.rename(f.with_name(f.name + f".stale_{stamp}"))
                print(f"[resume] {self.label}: settings changed since the last attempt; "
                      f"old output moved aside (*.stale_{stamp}), starting this pass from scratch.")
            else:
                self._load_existing()
        self.settings_path.write_text(json.dumps(settings, indent=2))

    def _clear(self):
        for f in [self.path, self.settings_path, self.done_path]:
            if f.exists():
                f.unlink()

    def _load_existing(self):
        if not self.path.exists():
            if self.done_path.exists():
                self.done_path.unlink()
            return
        df = pd.read_csv(self.path, low_memory=False, on_bad_lines="skip", keep_default_na=False, na_values=[""])
        n_before = len(df)
        if "Sample_ID" in df.columns:
            df = df[pd.to_numeric(df["Sample_ID"], errors="coerce").notna()]
        has_err = df["Error"].fillna("").astype(str).str.len() > 0 if "Error" in df.columns else pd.Series(False, index=df.index)
        if "Energy_Window_ID" in df.columns and "Window_Num_Samples" in df.columns:
            g = df.groupby("Energy_Window_ID")
            n_rows = g["Sample_ID"].transform("size")
            n_exp = pd.to_numeric(g["Window_Num_Samples"].transform("first"), errors="coerce")
            err_win = has_err.groupby(df["Energy_Window_ID"]).transform("any")
            keep = (n_rows == n_exp) & ~err_win
        else:
            keep = ~has_err
        df = df[keep]
        dropped = n_before - len(df)
        # rewrite the file cleanly (atomic), without cut-off lines or dropped windows
        tmp = self.path.with_name(self.path.name + ".tmp")
        df.to_csv(tmp, index=False)
        os.replace(tmp, self.path)
        if dropped and self.done_path.exists():
            self.done_path.unlink()  # something must be redone, so the pass is not finished
        self.rows = df.to_dict("records")
        self.done_ids = set(int(x) for x in df["Sample_ID"]) if len(df) else set()
        msg = f"[resume] {self.label}: {len(self.done_ids)} samples already done"
        if dropped:
            msg += f"; {dropped} rows from incomplete/errored windows will be redone"
        print(msg)

    @property
    def complete(self) -> bool:
        return self.done_path.exists()

    def mark_complete(self):
        self.done_path.write_text(datetime.now().isoformat())

    def write(self, rows: List[Dict]):
        if not rows:
            return
        pd.DataFrame(rows).to_csv(self.path, mode="a", header=not self.path.exists(), index=False)
        self.rows.extend(rows)


def file_fingerprint(path: str) -> str:
    """SHA-1 of a dataset file, so a resumed pass is only continued on identical data."""
    import hashlib

    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pass_settings(args, model_cfg: Dict, dataset_name: str, dataset_sha1: str, scoring: str, run_idx: int,
                  dtype: Optional[str] = None) -> Dict:
    """Everything that changes what a pass produces.  A pass only resumes if this is identical."""
    # Only the options that affect THIS pass, so e.g. changing the multiple-choice
    # token budget does not restart HumanEval or summarization passes on resume.
    keys = ["num_samples", "random_seed", "max_input_tokens", "energy_window_s", "energy_attribution",
            "power_poll_ms", "warmup", "idle_duration_s", "idle_settle_s"]
    if scoring == "generative":
        if dtype in ("mmlu", "piqa", "social_iqa"):
            keys += ["mc_max_new_tokens", "legacy_templates"]
        elif dtype == "code_generation":
            keys += ["code_max_new_tokens", "code_decoding", "code_temperature"]
        elif dtype == "text_summarization":
            keys += ["summ_max_chars", "legacy_templates"]
        elif dtype == "question_answer":
            keys += ["legacy_templates"]
    return {
        "code_version": CODE_VERSION,
        "model": model_cfg["name"],
        "dataset": dataset_name,
        "dataset_sha1": dataset_sha1,
        "scoring": scoring,
        "run": run_idx,
        **({"answer_stops": args.answer_stops}
           if scoring == "generative" and dtype in ("mmlu", "piqa", "social_iqa", "question_answer") else {}),
        **({"qa_unique_answerable": True} if dtype == "question_answer" else {}),
        **({"summ_stop_first_paragraph": args.summ_stops}
           if dtype == "text_summarization" and model_cfg.get("type") == "base" else {}),
        **({"code_prompt": code_prompt_mode(model_cfg, args),
            "code_stop_strings": CODE_STOP_STRINGS if code_prompt_mode(model_cfg, args) == "completion" else None}
           if dtype == "code_generation" else {}),
        **{k: getattr(args, k) for k in keys},
    }


def base_row(run_idx, model_key, model_cfg, dataset_name, dtype, scoring, sample_idx, row, device, gpu_name):
    in_col = T.DATASET_CONFIGS[dtype]["input_column"]
    return {
        "Run_Number": run_idx,
        "Model": model_key,
        "Model_Name": model_cfg["name"],
        "Dataset": dataset_name,
        "Dataset_Type": dtype,
        "Scoring_Method": scoring,
        "Sample_ID": sample_idx + 1,
        "Item_ID": T.item_id(row, dtype, dataset_name, int(row["_orig_index"])),
        "Input": str(row.get(in_col, ""))[:200],
        "Expected_Output": T.expected_output(row, dtype),
        "Gold_Index": T.gold_index(row, dtype),
        "Entry_Point": str(row.get("entry_point", "")) if dtype == "code_generation" else "",
        "Compute_Device": device,
        "GPU_Name": gpu_name,
        "Code_Version": CODE_VERSION,
    }


# ============================================================
# One (model, dataset, scoring, run) pass
# ============================================================
def run_pass(model, tokenizer, model_key, model_cfg, samples, dtype, cfg, dataset_name, scoring,
             run_idx, args, device, gpu_monitor, idle_w, cpu_monitor, sink: "RowSink") -> List[Dict]:
    # The start time goes into the window IDs so windows from a resumed attempt
    # never collide with windows written by an earlier attempt of the same pass.
    attempt = datetime.now().strftime("%Y%m%d%H%M%S")
    meter = EnergyWindowMeter(
        gpu_monitor if device == "cuda" else None,
        idle_w,
        min_window_s=args.energy_window_s,
        attribution=args.energy_attribution,
        window_prefix=f"{model_key}|{dataset_name}|{scoring}|r{run_idx}|a{attempt}|w",
    )
    max_in = min(model_cfg["max_context"] - (cfg["max_new_tokens"] if scoring == "generative" else 0) - 50,
                 args.max_input_tokens)
    gen_kw, decoding = generation_kwargs(dtype, cfg, args, tokenizer, model_cfg)

    # ---- warm-up (not recorded): CUDA kernels, allocator, caches ----
    for w in range(min(args.warmup, len(samples))):
        r = samples.iloc[w]
        if scoring == "generative":
            text, add_sp, _ = build_prompt(r, dtype, tokenizer, model_cfg, args)
            run_generation(model, tokenizer, text, add_sp, gen_kw, max_in, device, seed=0)
        else:
            run_loglik(model, tokenizer, r, dtype, max_in, device)

    todo = [i for i in range(len(samples)) if (i + 1) not in sink.done_ids]
    progress = tqdm(todo, desc=f"{model_key}|{dataset_name}|{scoring}|run{run_idx}",
                    unit="sample", mininterval=10, file=sys.stdout,
                    initial=len(samples) - len(todo), total=len(samples))
    for idx in progress:
        row = samples.iloc[idx]
        out = base_row(run_idx, model_key, model_cfg, dataset_name, dtype, scoring, idx, row, device,
                       gpu_monitor.gpu_name if gpu_monitor else "")
        meter.ensure_open()
        if device == "cpu":
            cpu_monitor.start()
        try:
            if scoring == "generative":
                text, add_sp, tmpl = build_prompt(row, dtype, tokenizer, model_cfg, args)
                seed = args.random_seed * 1_000_003 + run_idx * 100_003 + idx
                g = run_generation(model, tokenizer, text, add_sp, gen_kw, max_in, device, seed)
                t0, t1 = g["t0"], g["t1"]
                out.update(
                    Generated_Output=g["text"] if g["text"] else "",
                    Input_Tokens=g["input_tokens"],
                    Output_Tokens=g["output_tokens"],
                    Input_Truncated=g["truncated"],
                    Hit_Max_New_Tokens=g["hit_max_new"],
                    Max_New_Tokens=gen_kw["max_new_tokens"],
                    Decoding=decoding,
                    Prompt_Template=tmpl,
                    Seed=seed if gen_kw.get("do_sample") else "",
                )
            else:
                ll = run_loglik(model, tokenizer, row, dtype, max_in, device)
                t0, t1 = ll["t0"], ll["t1"]
                out.update(
                    Generated_Output=str(ll["pred"] + 1),
                    Pred_Index=ll["pred"],
                    Pred_Index_Norm=ll["pred_norm"],
                    LL_Choices=json.dumps([round(x, 5) for x in ll["loglik"]]),
                    LL_Is_Greedy=json.dumps(ll["is_greedy"]),
                    LL_Cont_Tokens=json.dumps(ll["cont_tokens"]),
                    LL_Cont_Bytes=json.dumps(ll["cont_bytes"]),
                    Input_Tokens=ll["tokens_processed"],
                    Output_Tokens=0,
                    Input_Truncated=ll["context_tokens"] > max_in,
                    Decoding="loglik",
                    Prompt_Template="none",
                )
            out["Error"] = ""
        except Exception as e:  # keep going, but make the failure visible
            t0 = t1 = time.perf_counter()
            out.update(Generated_Output="", Error=f"{type(e).__name__}: {e}", Input_Tokens=0, Output_Tokens=0)
            print(f"Error on {model_key}/{dataset_name} sample {idx + 1}: {e}")
        latency_s = t1 - t0
        out["Latency_ms"] = round(latency_s * 1000.0, 3)
        if device == "cpu":
            cpu_pct = cpu_monitor.stop()
            e, p = estimate_cpu_energy(latency_s, cpu_pct)
            out.update(CPU_Energy_Joules=round(e, 4), CPU_Power_Watts=round(p, 2), CPU_Usage_Percent=round(cpu_pct, 1))
        out["Timestamp"] = datetime.now().isoformat()
        meter.add_sample(out, t0, t1)
        if meter.should_close():
            sink.write(meter.close())
        if idx % 50 == 0:
            progress.set_postfix({"lat_ms": f"{out['Latency_ms']:.1f}"})
    sink.write(meter.close())
    return sink.rows


# ============================================================
# Attribution calibration (validation of the per-sample approximation)
# ============================================================
def run_attribution_calibration(model, tokenizer, model_key, model_cfg, samples, dtype, cfg, dataset_name,
                                args, device, gpu_monitor, idle_w) -> List[Dict]:
    """For N randomly chosen items, run the same item R times back to back
    inside its own energy window.  Window net energy / R is a high-accuracy
    reference for that item's per-sample energy, against which the
    attributed per-sample estimates of the main run are compared
    (Metric_Code/energy_attribution_validation.py).  Greedy decoding makes
    the R repetitions identical computations."""
    if not (gpu_monitor and gpu_monitor.available):
        return []
    rng = random.Random(args.random_seed)
    picks = rng.sample(range(len(samples)), min(args.calibrate_n, len(samples)))
    gen_kw, decoding = generation_kwargs(dtype, cfg, args, tokenizer, model_cfg)
    gen_kw = dict(gen_kw, do_sample=False)
    gen_kw.pop("temperature", None)
    gen_kw.pop("top_p", None)
    max_in = min(model_cfg["max_context"] - cfg["max_new_tokens"] - 50, args.max_input_tokens)
    out_rows = []
    for idx in tqdm(picks, desc=f"calibration {model_key}|{dataset_name}"):
        row = samples.iloc[idx]
        text, add_sp, _ = build_prompt(row, dtype, tokenizer, model_cfg, args)
        meter = EnergyWindowMeter(gpu_monitor, idle_w, min_window_s=1e9, attribution="time",
                                  window_prefix=f"calib|{model_key}|{dataset_name}|")
        meter.ensure_open()
        lat = []
        for r in range(args.calibrate_reps):
            g = run_generation(model, tokenizer, text, add_sp, gen_kw, max_in, device, seed=0)
            meter.add_sample({"Input_Tokens": g["input_tokens"], "Output_Tokens": g["output_tokens"]}, g["t0"], g["t1"])
            lat.append(g["t1"] - g["t0"])
        rows = meter.close()
        w = rows[0]
        out_rows.append({
            "Model": model_key,
            "Dataset": dataset_name,
            "Sample_ID": idx + 1,
            "Item_ID": T.item_id(row, dtype, dataset_name, int(row["_orig_index"])),
            "Reps": args.calibrate_reps,
            "Reference_Net_Energy_J": w["Window_Net_Energy_J"] / args.calibrate_reps,
            "Reference_Gross_Energy_J": w["Window_Gross_Energy_J"] / args.calibrate_reps,
            "Window_Duration_s": w["Window_Duration_s"],
            "Mean_Latency_ms": 1000 * float(np.mean(lat)),
            "Std_Latency_ms": 1000 * float(np.std(lat)),
            "Output_Tokens": w.get("Output_Tokens"),
            "GPU_Idle_Power_Watts": idle_w,
            "Timestamp": datetime.now().isoformat(),
        })
    return out_rows


# ============================================================
# Main loop
# ============================================================
def run_benchmark(args, model_keys: List[str], dataset_paths: List[str], device: str):
    all_rows: List[Dict] = []
    calib_rows: List[Dict] = []
    gpu_monitor = GPUMonitor(poll_interval_s=args.power_poll_ms / 1000.0) if device == "cuda" else None
    cpu_monitor = CPUMonitor()
    meta = run_metadata(args, device, gpu_monitor)

    # Load every dataset once (not once per model).
    datasets = []
    for dataset_path in dataset_paths:
        df, dtype, cfg = load_dataset(dataset_path)
        samples = select_samples(df, args.num_samples, args.random_seed)
        scorings = ["generative", "loglik"] if args.scoring == "both" else [args.scoring]
        scorings = [s for s in scorings if s == "generative" or T.supports_loglik(dtype)]
        datasets.append((os.path.basename(dataset_path), file_fingerprint(dataset_path), samples, dtype, cfg, scorings))

    for model_key in model_keys:
        model_cfg = MODELS[model_key]
        # ---- work out which passes still need doing before loading the model ----
        plan = []
        for dataset_name, sha1, samples, dtype, cfg, scorings in datasets:
            for scoring in scorings:
                for run_idx in range(1, args.num_runs + 1):
                    sink = RowSink(args.output, model_key, dataset_name, scoring, run_idx,
                                   pass_settings(args, model_cfg, dataset_name, sha1, scoring, run_idx, dtype),
                                   resume=not args.no_resume)
                    if sink.complete:
                        print(f"[resume] {sink.label}: already finished, skipping")
                        all_rows.extend(sink.rows)
                    else:
                        plan.append((dataset_name, samples, dtype, cfg, scoring, run_idx, sink))
            calib_path = Path(args.output) / model_key / dataset_name / "calibration.csv"
            if args.calibrate_n > 0 and device == "cuda":
                if calib_path.exists() and not args.no_resume:
                    calib_rows.extend(pd.read_csv(calib_path).to_dict("records"))
                else:
                    plan.append((dataset_name, samples, dtype, cfg, "calibration", 0, calib_path))
        if not plan:
            print(f"[resume] {model_key}: all passes finished, model not loaded")
            continue

        try:
            tokenizer, model, model_cfg, dtype_str = load_model_and_tokenizer(model_key, device)
        except Exception as e:
            print(f"Skipping {model_key}: failed to load ({e})")
            continue
        n_total = sum(p.numel() for p in model.parameters())
        n_vision = sum(p.numel() for n, p in model.named_parameters()
                       if "vision" in n or "multi_modal_projector" in n)
        meta["models"][model_key] = {"name": model_cfg["name"], "revision": model_revision(model_cfg["name"]),
                                     "dtype": dtype_str, "num_parameters": int(n_total),
                                     "num_parameters_text": int(n_total - n_vision), "idle": {}}

        for dataset_name, samples, dtype, cfg, scoring, run_idx, target in plan:
            if scoring == "calibration":
                idle = gpu_monitor.measure_idle_power(args.idle_duration_s, args.idle_settle_s)
                rows = run_attribution_calibration(model, tokenizer, model_key, model_cfg, samples, dtype,
                                                   cfg, dataset_name, args, device, gpu_monitor,
                                                   idle["idle_power_w"])
                pd.DataFrame(rows).to_csv(target, index=False)
                calib_rows.extend(rows)
                continue
            sink = target
            idle_w = 0.0
            if gpu_monitor is not None and gpu_monitor.available:
                idle = gpu_monitor.measure_idle_power(args.idle_duration_s, args.idle_settle_s)
                idle_w = idle["idle_power_w"]
                meta["models"][model_key]["idle"][f"{dataset_name}|{scoring}|run{run_idx}"] = idle
                print(f"  idle baseline: {idle_w:.2f} W ({idle['idle_method']}, {idle['idle_duration_s']:.1f}s)")
            rows = run_pass(model, tokenizer, model_key, model_cfg, samples, dtype, cfg, dataset_name,
                            scoring, run_idx, args, device, gpu_monitor, idle_w, cpu_monitor, sink)
            sink.mark_complete()
            all_rows.extend(rows)

        del model, tokenizer
        import gc

        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    if gpu_monitor is not None:
        gpu_monitor.shutdown()
    return pd.DataFrame(all_rows), pd.DataFrame(calib_rows), meta


def run_metadata(args, device, gpu_monitor) -> Dict:
    def git(cmd):
        try:
            return subprocess.check_output(["git"] + cmd, cwd=slm_paths.project_root(),
                                           stderr=subprocess.DEVNULL).decode().strip()
        except Exception:
            return "unknown"

    meta = {
        "code_version": CODE_VERSION,
        "git_commit": git(["rev-parse", "HEAD"]),
        "git_dirty": git(["status", "--porcelain"]) != "",
        "started": datetime.now().isoformat(),
        "args": vars(args),
        "host": platform.node(),
        "python": sys.version,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": device,
        "models": {},
    }
    try:
        import transformers

        meta["transformers"] = transformers.__version__
    except Exception:
        pass
    if gpu_monitor is not None and gpu_monitor.available:
        meta["gpu_name"] = gpu_monitor.gpu_name
        meta["energy_counter_supported"] = gpu_monitor.counter_supported
        meta["instant_power_supported"] = gpu_monitor.instant_power_supported
        meta["counter_update_period_s"] = gpu_monitor.probe_counter_update_period()
        try:
            import pynvml

            meta["nvidia_driver"] = pynvml.nvmlSystemGetDriverVersion()
            if isinstance(meta["nvidia_driver"], bytes):
                meta["nvidia_driver"] = meta["nvidia_driver"].decode()
            h = pynvml.nvmlDeviceGetHandleByIndex(0)
            meta["power_limit_w"] = pynvml.nvmlDeviceGetEnforcedPowerLimit(h) / 1000.0
        except Exception:
            pass
    return meta


# ============================================================
# Saving
# ============================================================
KEY_COLS = ["Model", "Dataset", "Scoring_Method"]


def save_results(results_df: pd.DataFrame, calib_df: pd.DataFrame, meta: Dict, output_dir: str,
                 final_dir: Optional[str]) -> str:
    os.makedirs(output_dir, exist_ok=True)
    model_tag = "-".join(sorted(results_df["Model"].unique()))
    csv_path = os.path.join(output_dir, f"benchmark_results_{model_tag}.csv")
    # Also merge with the copy in final_dir, so a run over only some datasets (or from a
    # different scratch dir) adds to / replaces those rows instead of wiping the rest.
    final_copy = os.path.join(final_dir, os.path.basename(csv_path)) if final_dir else None
    if not os.path.exists(csv_path) and final_copy and os.path.exists(final_copy):
        csv_path_existing = final_copy
    else:
        csv_path_existing = csv_path
    if os.path.exists(csv_path_existing):
        existing = pd.read_csv(csv_path_existing, low_memory=False, keep_default_na=False, na_values=[""])
        if "Scoring_Method" not in existing.columns:
            existing["Scoring_Method"] = "generative"
        new_keys = set(map(tuple, results_df[KEY_COLS].drop_duplicates().values))
        keep = ~existing[KEY_COLS].apply(tuple, axis=1).isin(new_keys)
        merged = pd.concat([existing[keep], results_df], ignore_index=True)
        print(f"Merging into {csv_path}: replaced {sorted(new_keys)}")
    else:
        merged = results_df
    merged.to_csv(csv_path, index=False)

    meta["finished"] = datetime.now().isoformat()
    meta_path = os.path.join(output_dir, f"run_metadata_{model_tag}.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2, default=str)

    calib_path = None
    if calib_df is not None and len(calib_df):
        calib_path = os.path.join(output_dir, f"energy_calibration_{model_tag}.csv")
        calib_df.to_csv(calib_path, index=False)

    if final_dir:
        import shutil

        os.makedirs(final_dir, exist_ok=True)
        for p in [csv_path, meta_path, calib_path]:
            if p:
                shutil.copy2(p, os.path.join(final_dir, os.path.basename(p)))
        print(f"Copied combined results to {final_dir}")
    print(f"Results saved to {csv_path}")
    return csv_path


def print_summary(df: pd.DataFrame):
    print("\n" + "=" * 70 + "\nBENCHMARK SUMMARY\n" + "=" * 70)
    cols = [c for c in ["Latency_ms", "GPU_Energy_Joules_IdleCorrected", "Output_Tokens"] if c in df.columns]
    print(df.groupby(["Model", "Dataset", "Scoring_Method"])[cols].mean().round(3).to_string())
    if "Error" in df.columns:
        n_err = (df["Error"].fillna("").astype(str).str.len() > 0).sum()
        print(f"\nRows with errors: {n_err}")


# ============================================================
# CLI
# ============================================================
def main():
    p = argparse.ArgumentParser(description="SLM capability + GPU energy benchmark")
    p.add_argument("--models", nargs="+", default=["phi3-mini"], help='Model keys or "all"')
    p.add_argument("--datasets", nargs="+", required=True)
    p.add_argument("--num-samples", type=int, default=-1, help="-1 = all")
    p.add_argument("--num-runs", type=int, default=1, help="Repeat every pass N times (variance estimation)")
    p.add_argument("--output", type=str, default=None)
    p.add_argument("--final-dir", type=str, default=None)
    p.add_argument("--random-seed", type=int, default=42)
    p.add_argument("--list-models", action="store_true")
    p.add_argument("--device", choices=["cpu", "mps", "cuda"], default=None)
    # scoring
    p.add_argument("--scoring", choices=["generative", "loglik", "both"], default="both",
                   help="Scoring for multiple-choice tasks; other tasks are always generative")
    p.add_argument("--mc-max-new-tokens", type=int, default=None,
                   help="Generation budget for multiple-choice answers (default 8; run 1 used 3)")
    p.add_argument("--code-max-new-tokens", type=int, default=None, help="default 512 (run 1 used 300)")
    p.add_argument("--code-decoding", choices=["greedy", "sample"], default="greedy")
    p.add_argument("--code-temperature", type=float, default=0.2)
    p.add_argument("--no-summ-stops", dest="summ_stops", action="store_false",
                   help="Do not stop base-model summaries at the end of the first paragraph")
    p.add_argument("--no-answer-stops", dest="answer_stops", action="store_false",
                   help="Do not stop multiple-choice / QA generations at the first newline "
                        "(default: stop there, as lm-eval does)")
    p.add_argument("--code-prompt", choices=["auto", "completion", "instruct", "legacy"], default="auto",
                   help="HumanEval prompt: auto = standard completion prompt with Codex stop sequences for base "
                        "models, instruction in the chat template for chat/instruct models; legacy = run 1's prompt")
    p.add_argument("--summ-max-chars", type=int, default=1500,
                   help="Characters of the article kept in the summarization prompt (run 1: 1500)")
    p.add_argument("--max-input-tokens", type=int, default=1500)
    p.add_argument("--legacy-templates", action="store_true",
                   help="Use run 1's hand-written chat templates instead of the tokenizer's own")
    # energy
    p.add_argument("--energy-window-s", type=float, default=5.0,
                   help="Minimum length of an energy window (counter refreshes ~every 0.1 s)")
    p.add_argument("--energy-attribution", choices=["power", "time"], default="power")
    p.add_argument("--power-poll-ms", type=float, default=10.0,
                   help="Power polling interval for per-sample attribution; 0 disables polling")
    p.add_argument("--idle-duration-s", type=float, default=10.0)
    p.add_argument("--idle-settle-s", type=float, default=5.0)
    p.add_argument("--warmup", type=int, default=3, help="Unrecorded warm-up samples per pass")
    p.add_argument("--calibrate-n", type=int, default=0,
                   help="Items per dataset for the attribution-validation experiment (0 = off)")
    p.add_argument("--calibrate-reps", type=int, default=50)
    p.add_argument("--no-resume", action="store_true",
                   help="Ignore partial output from an earlier attempt and start every pass from scratch "
                        "(default: resume where the last attempt stopped; see RowSink)")
    args = p.parse_args()

    if args.output is None:
        args.output = str(slm_paths.raw_results_dir())
    if args.final_dir is None:
        args.final_dir = str(slm_paths.home_dir() / "combined_results")

    if args.list_models:
        for k, c in MODELS.items():
            print(f" {k:12} {c['name']}{' (gated)' if c.get('gated') else ''}")
        return

    device = get_device(args.device)
    random.seed(args.random_seed)
    np.random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)

    model_keys = [k for k in MODELS if not MODELS[k].get("gated")] if "all" in args.models else args.models
    model_keys = [k for k in model_keys if k in MODELS or print(f"Unknown model {k}, skipping")]
    dataset_paths = [d for d in args.datasets if os.path.exists(d) or print(f"Dataset not found: {d}")]
    if not model_keys or not dataset_paths:
        print("Nothing to run.")
        return
    if device != "cuda":
        print("NOTE: GPU energy is only measured with --device cuda.")

    results, calib, meta = run_benchmark(args, model_keys, dataset_paths, device)
    if len(results):
        save_results(results, calib, meta, args.output, args.final_dir)
        print_summary(results)
    else:
        print("No results generated.")


if __name__ == "__main__":
    main()
