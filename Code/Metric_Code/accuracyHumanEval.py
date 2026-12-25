"""
HumanEval functional correctness (pass@1).

Run 1's scorer exec'd the dataset's `test` string, which only *defines*
`check(candidate)` and never calls it, so "pass@1" equalled the
function-defined rate.  It also exec'd the completion without the prompt
(missing imports such as `from typing import List`) inside a sandbox that had
no `__import__`, so any `import` line failed.

This scorer follows the official human-eval harness (Chen et al., 2021):

    program = prompt + completion + "\\n" + test + "\\n" + f"check({entry_point})"

executed in a separate Python process with a timeout; a sample passes iff the
process exits with status 0.  Two completions are scored:

  * raw        -- the generated text as is
  * sanitized  -- markdown fences removed, prompt echo removed, and the text cut
                  at the first top-level test/driver line (if __name__, print(,
                  assert, ...).  Reported as the headline pass@1.

WARNING: this executes model-generated code.  Run it on a disposable compute
node / container, never on a personal machine.
"""

import argparse
import ast
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import paths as slm_paths
from common.load_results import load_all_benchmark_results

STOP_PATTERNS = [
    r"^if __name__",
    r"^print\(",
    r"^assert ",
    r"^```",
    r"^# ?[Tt]est",
    r"^# ?[Ee]xample",
    r"^check\(",
]


def strip_prompt_echo(completion: str) -> str:
    """Some decoders return the instruction preamble; keep what follows the
    '# Your solution:' cue if it is present."""
    marker = "# Your solution:"
    if marker in completion:
        completion = completion.split(marker, 1)[1]
    return completion


def sanitize(completion: str) -> str:
    c = strip_prompt_echo(str(completion))
    fence = re.search(r"```(?:python|py)?\s*\n(.*?)(```|$)", c, flags=re.DOTALL)
    if fence:
        c = fence.group(1)
    out = []
    for line in c.split("\n"):
        if any(re.match(p, line) for p in STOP_PATTERNS):
            break
        out.append(line)
    return "\n".join(out).rstrip() + "\n"


# Codex stop sequences; generation for completion-style prompts stops at these,
# but generate() keeps the stop text itself at the end of the output.
CODE_STOP_STRINGS = ["\nclass", "\ndef", "\n#", "\nif", "\nprint"]


def cut_at_stops(completion: str) -> str:
    cut = len(completion)
    for stop in CODE_STOP_STRINGS:
        i = completion.find(stop)
        if i != -1:
            cut = min(cut, i)
    return completion[:cut]


def restore_body_indent(completion: str) -> str:
    """Completion-style outputs are the function body.  Results produced before the
    fix in gpu_energy_benchmark.run_generation had their first line's indentation
    stripped; re-indent that line to the 4-space level of every HumanEval body.
    A no-op for correctly saved outputs."""
    lines = completion.split("\n")
    if lines and lines[0].strip():
        indent = len(lines[0]) - len(lines[0].lstrip(" "))
        # Fewer than 4 spaces: either stripped (0) or the first space lost by a
        # SentencePiece tokenizer (3, MobileLLM).  HumanEval bodies sit at 4 spaces.
        if indent < 4 and not lines[0].startswith("\t"):
            lines[0] = "    " + lines[0].lstrip(" ")
    return "\n".join(lines)


def extract_fence(completion: str) -> str:
    """Code inside the first ```python block, if any (chat/instruct answers)."""
    m = re.search(r"```(?:python|py)?\s*\n(.*?)(```|$)", completion, flags=re.DOTALL)
    return m.group(1) if m else completion


def build_program(prompt: str, completion: str, test: str, entry_point: str) -> str:
    return f"{prompt}\n{completion}\n\n{test}\n\ncheck({entry_point})\n"


def run_program(program: str, timeout_s: float) -> str:
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "prog.py")
        with open(path, "w") as f:
            f.write(program)

        def limits():  # POSIX only: cap memory at 2 GB and forbid core dumps
            try:
                import resource

                resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
                resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
            except Exception:
                pass

        try:
            r = subprocess.run([sys.executable, "-I", path], cwd=d, capture_output=True, timeout=timeout_s,
                               preexec_fn=limits if os.name == "posix" else None)
        except subprocess.TimeoutExpired:
            return "timeout"
        if r.returncode == 0:
            return "passed"
        err = r.stderr.decode(errors="replace").strip().splitlines()
        last = err[-1] if err else f"exit {r.returncode}"
        return "failed: " + last[:200]


def syntax_ok(prompt: str, completion: str) -> bool:
    try:
        ast.parse(f"{prompt}\n{completion}")
        return True
    except Exception:
        return False


def defines_entry_point(completion: str, entry_point: str) -> bool:
    """Did the model itself write a top-level def of the requested function?"""
    try:
        tree = ast.parse(completion)
    except Exception:
        return False
    return any(isinstance(n, ast.FunctionDef) and n.name == entry_point for n in tree.body)


def attach_problems(he: pd.DataFrame, problems: pd.DataFrame) -> pd.DataFrame:
    """Join each result row to its HumanEval problem.  New results carry
    Item_ID (= task_id); run-1 results only kept the first 200 characters of
    the prompt in Input, which is unique across the 164 problems."""
    he = he.copy()
    if "Item_ID" in he.columns and he["Item_ID"].astype(str).str.startswith("HumanEval/").all():
        return he.merge(problems, left_on="Item_ID", right_on="task_id", how="left")
    # Line endings differ (the results CSVs store \r\n), so normalise first.
    norm = lambda s: s.astype(str).str.replace("\r\n", "\n", regex=False).str[:150]
    problems = problems.assign(_key=norm(problems["prompt"]))
    assert problems["_key"].is_unique
    return he.assign(_key=norm(he["Input"])).merge(problems, on="_key", how="left")


def main():
    ap = argparse.ArgumentParser(description="HumanEval pass@1 for every model in the results")
    ap.add_argument("--results-dir", type=str, default=None)
    ap.add_argument("--dataset", type=str, default=None, help="HumanEval.csv (default: Datasets/HumanEval.csv)")
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--timeout", type=float, default=10.0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = ap.parse_args()

    df = load_all_benchmark_results(results_dir=args.results_dir)
    he = df[df["Dataset_Type"] == "code_generation"].copy()
    if len(he) == 0:
        print("No code_generation rows found.")
        return
    problems = pd.read_csv(args.dataset or slm_paths.datasets_dir() / "HumanEval.csv")
    he = attach_problems(he, problems)
    missing = he["task_id"].isna().sum()
    if missing:
        print(f"WARNING: {missing} result rows could not be matched to a HumanEval problem; they count as failures.")

    gen = he["Generated_Output"].fillna("").astype(str).str.replace("\r\n", "\n", regex=False)
    # Completion-style prompts (base models): the output is the function body; cut it at
    # the first Codex stop sequence exactly as the official harness does.
    if "Prompt_Template" in he.columns:
        is_completion = he["Prompt_Template"].astype(str).eq("code_completion")
        gen = gen.where(~is_completion, gen.map(lambda c: restore_body_indent(cut_at_stops(c))))
    # "raw" = only the unavoidable extraction (prompt echo removed, code taken out of a
    # ```python block); "sanitized" additionally cuts trailing test/driver code.
    he["completion_raw"] = gen.map(lambda c: extract_fence(strip_prompt_echo(c)))
    he["completion_sanitized"] = gen.map(sanitize)

    jobs = []
    for i, r in he.iterrows():
        if pd.isna(r["task_id"]):
            continue
        for kind in ["raw", "sanitized"]:
            jobs.append((i, kind, build_program(r["prompt"], r[f"completion_{kind}"], r["test"], r["entry_point"])))

    with ThreadPoolExecutor(args.workers) as ex:
        results = list(tqdm(ex.map(lambda j: run_program(j[2], args.timeout), jobs), total=len(jobs)))
    for (i, kind, _), res in zip(jobs, results):
        he.loc[i, f"result_{kind}"] = res
    for kind in ["raw", "sanitized"]:
        he[f"passed_{kind}"] = he.get(f"result_{kind}", pd.Series(index=he.index, dtype=object)).eq("passed")

    he["syntax_ok"] = [syntax_ok(p, c) if isinstance(p, str) else False
                       for p, c in zip(he["prompt"], he["completion_sanitized"])]
    he["defines_entry_point"] = [defines_entry_point(c, e) if isinstance(e, str) else False
                                 for c, e in zip(he["completion_sanitized"], he["entry_point"])]
    # With completion-style prompts the model only writes the body (the signature is in
    # the prompt), so "did the model define the function itself" does not apply.
    if "Prompt_Template" in he.columns:
        he["defines_entry_point"] = he["defines_entry_point"].astype(object).where(
            ~he["Prompt_Template"].astype(str).eq("code_completion"), None)
        he["defines_entry_point"] = pd.to_numeric(he["defines_entry_point"].map(
            lambda v: float(v) if v is not None else float("nan")))

    group_cols = ["Model"] + (["Run_Number"] if "Run_Number" in he.columns else [])
    rows = []
    for keys, g in he.groupby(group_cols):
        keys = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(group_cols, keys))
        row.update({
            "n": len(g),
            "pass@1": round(g["passed_sanitized"].mean(), 4),
            "pass@1_raw": round(g["passed_raw"].mean(), 4),
            "syntax_rate": round(g["syntax_ok"].mean(), 4),
            "function_defined_rate": round(g["defines_entry_point"].mean(), 4),
            "timeout_rate": round(g["result_sanitized"].eq("timeout").mean(), 4),
        })
        if "Hit_Max_New_Tokens" in g.columns:
            row["hit_max_new_tokens_rate"] = round(g["Hit_Max_New_Tokens"].astype(bool).mean(), 4)
        rows.append(row)
    summary = pd.DataFrame(rows)
    # Average over runs (pass@1 with greedy decoding is deterministic; with
    # sampling, the mean over runs is the unbiased pass@1 estimate).
    if "Run_Number" in summary.columns and summary["Run_Number"].nunique() > 1:
        num = [c for c in summary.columns if c not in ("Model", "Run_Number", "n")]
        agg = summary.groupby("Model")[num].mean().round(4).reset_index()
        agg["runs"] = summary.groupby("Model").size().values
        summary = agg
    print(summary.to_string(index=False))

    out_csv = Path(args.out) if args.out else slm_paths.metrics_dir() / "accuracy_humaneval.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_csv, index=False)
    keep = [c for c in ["Model", "Run_Number", "task_id", "entry_point", "result_raw", "result_sanitized",
                        "syntax_ok", "defines_entry_point", "Output_Tokens", "Hit_Max_New_Tokens"] if c in he.columns]
    he[keep].to_csv(out_csv.parent / "humaneval_per_item.csv", index=False)
    print(f"Saved {out_csv} and per-item results")


if __name__ == "__main__":
    main()
