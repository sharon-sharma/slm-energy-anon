"""
Task/dataset definitions: detection, generation prompts, log-likelihood
requests and gold labels.  Kept free of torch so it can be unit-tested and
reused by the scoring scripts.
"""

from typing import Dict, List, Optional, Tuple

import pandas as pd

# --------------------------------------------------------------------------
# Dataset configurations
# --------------------------------------------------------------------------
DATASET_CONFIGS: Dict[str, Dict] = {
    "code_generation": {
        "description": "HumanEval (164 Python problems, unit-test graded)",
        "input_column": "prompt",
        "output_column": "test",
        "id_column": "task_id",
        "task_type": "code_generation",
        "max_new_tokens": 512,
        "multiple_choice": False,
    },
    "mmlu": {
        "description": "MMLU official test split (cais/mmlu, Datasets/prepare_mmlu.py), 14,042 questions, 57 subjects, 4-way multiple choice",
        "input_column": "prompt",
        "output_column": "answer",
        "task_type": "multiple_choice",
        "max_new_tokens": 8,  # generative mode (was a hard-coded 3)
        "multiple_choice": True,
        "num_choices": 4,
    },
    "piqa": {
        "description": "PIQA validation split (Bisk et al., 2020), 2-way physical commonsense",
        "input_column": "goal",
        "output_column": "label",
        "id_column": "id",
        "task_type": "multiple_choice",
        "max_new_tokens": 8,
        "multiple_choice": True,
        "num_choices": 2,
    },
    "social_iqa": {
        "description": "Social IQA dev split (Sap et al., 2019), 3-way social commonsense",
        "input_column": "context",
        "output_column": "label",
        "task_type": "multiple_choice",
        "max_new_tokens": 8,
        "multiple_choice": True,
        "num_choices": 3,
    },
    "question_answer": {
        "description": "NaturalQuestions-Open, 3,610 closed-book questions (Datasets/prepare_nq_open.py)",
        "input_column": "Question",
        "output_column": "Answer",
        "id_column": "id",
        "task_type": "qa",
        "max_new_tokens": 128,
        "multiple_choice": False,
    },
    "text_summarization": {
        "description": "CNN/DailyMail v3.0.0 test split (news summarization; Datasets/prepare_cnn_dailymail.py)",
        "input_column": "text",
        "output_column": "summary",
        "id_column": "id",
        "task_type": "summarization",
        "max_new_tokens": 512,
        "multiple_choice": False,
        "max_input_chars": 1500,
    },
}

MMLU_LETTERS = ["A", "B", "C", "D"]


def _cols(df: pd.DataFrame) -> List[str]:
    return [c.lower().strip().lstrip("﻿") for c in df.columns]


def detect_dataset_type(df: pd.DataFrame) -> str:
    cols = _cols(df)
    if "prompt" in cols and "test" in cols and "entry_point" in cols:
        return "code_generation"
    if "prompt" in cols and all(o in cols for o in ["a", "b", "c", "d"]) and "answer" in cols:
        return "mmlu"
    if all(c in cols for c in ["goal", "sol1", "sol2"]):
        return "piqa"
    if "context" in cols and all(c in cols for c in ["answera", "answerb", "answerc"]):
        return "social_iqa"
    if any(x in cols for x in ["document", "article", "text"]) and "summary" in cols:
        return "text_summarization"
    if "question" in cols and "answer" in cols:
        return "question_answer"
    raise ValueError(f"Could not detect dataset type from columns {list(df.columns)}")


def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip BOMs/whitespace from column names."""
    df = df.copy()
    df.columns = [c.strip().lstrip("﻿") for c in df.columns]
    return df


def load_dataset_file(csv_path: str) -> pd.DataFrame:
    """Read a dataset CSV/TSV.  The separator sniffing and lenient decoding are
    kept so the run-1 QuestionAnswer.csv (tab separated, not UTF-8 clean) can
    still be read."""
    last_err = None
    for sep in [",", "\t"]:
        try:
            # keep_default_na=False: only empty cells are missing.  By default pandas turns the
            # strings "N/A", "NA", "None", "null", ... into NaN, which silently dropped the NQ-Open
            # question whose only accepted answer is "N/A" and would blank MMLU options such as "None".
            df = pd.read_csv(csv_path, sep=sep, encoding_errors="replace", on_bad_lines="skip",
                             keep_default_na=False, na_values=[""])
            if len(df.columns) > 1:
                return normalise_columns(df)
        except Exception as e:  # pragma: no cover
            last_err = e
    raise ValueError(f"Could not read {csv_path}: {last_err}")


# --------------------------------------------------------------------------
# Gold labels
# --------------------------------------------------------------------------
def gold_index(row: pd.Series, dtype: str) -> Optional[int]:
    """0-based index of the correct choice for multiple-choice tasks."""
    if dtype == "mmlu":
        a = str(row["answer"]).strip().upper()
        return MMLU_LETTERS.index(a) if a in MMLU_LETTERS else None
    if dtype == "piqa":
        return int(row["label"])  # PIQA labels are 0/1
    if dtype == "social_iqa":
        return int(row["label"]) - 1  # Social IQA labels are 1/2/3
    return None


def expected_output(row: pd.Series, dtype: str) -> str:
    """What gets written to the Expected_Output column."""
    if dtype == "mmlu":
        return str(row["answer"]).strip().upper()
    if dtype in ("piqa", "social_iqa"):
        g = gold_index(row, dtype)
        return str(g + 1)  # 1-based choice number, as the generative prompt asks for
    cfg = DATASET_CONFIGS[dtype]
    return str(row.get(cfg["output_column"], ""))


def item_id(row: pd.Series, dtype: str, dataset_name: str, orig_index: int) -> str:
    cfg = DATASET_CONFIGS[dtype]
    col = cfg.get("id_column")
    if col and col in row.index and pd.notna(row[col]):
        return str(row[col])
    return f"{dataset_name}:{orig_index}"


# --------------------------------------------------------------------------
# Generation prompts (the "generative" scoring method)
# --------------------------------------------------------------------------
_MC_HEADER = (
    "You must answer this multiple-choice question.\n\n"
    "Respond with exactly one {what}.\n"
    "Do not write anything else. No explanation. No sentences. No punctuation.\n\n"
    "Format your answer like this:\n"
    "{example}\n\n"
)


def generation_prompt(row: pd.Series, dtype: str, max_input_chars: Optional[int] = None) -> str:
    """Task prompt *before* any chat template is applied.  The MMLU, Social
    IQA, code, QA and summarization prompts are unchanged from the first run
    so that the generative scores stay comparable."""
    if dtype == "mmlu":
        choices = "\n".join(f"{c}: {row[c]}" for c in MMLU_LETTERS)
        return (
            _MC_HEADER.format(what="character: A, B, C, or D", example="A")
            + f"Question:\nAnswer the following question:\n{row['prompt']}\n\n"
            + f"Choices:\n{choices}\n\n"
            + "Answer:"
        )
    if dtype == "piqa":
        return (
            _MC_HEADER.format(what="digit: 1 or 2", example="1")
            + f"Goal: {row['goal']}\n"
            + f"Choices:\n1. {row['sol1']}\n2. {row['sol2']}\n\n"
            + "Answer:"
        )
    if dtype == "social_iqa":
        choices = "\n".join(f"{i}. {row[c]}" for i, c in enumerate(["answerA", "answerB", "answerC"], 1))
        return (
            _MC_HEADER.format(what="digit: 1, 2, or 3", example="1")
            + f"Context: {row['context']}\n"
            + f"Question: {row['question']}\n"
            + f"Choices:\n{choices}\n\n"
            + "Answer:"
        )
    if dtype == "code_generation":
        return (
            "You are a Python code generator.\n"
            "Write ONLY valid Python code.\n"
            "Do NOT write explanations.\n"
            "Do NOT write markdown.\n"
            "Do NOT write comments.\n"
            "Define ONLY the function requested.\n\n"
            f"{row['prompt']}\n\n"
            "# Your solution:\n"
        )
    if dtype == "text_summarization":
        text = str(row["text"])
        limit = max_input_chars if max_input_chars is not None else DATASET_CONFIGS[dtype]["max_input_chars"]
        if limit and len(text) > limit:
            text = text[:limit] + "..."
        return f"Summarize the following text:\n{text}\n\nSummary:"
    if dtype == "question_answer":
        # NQ-Open questions are lower-case and have no question mark ("who sang
        # ... 2018"); add one, as lm-eval's nq_open prompt does.
        q = str(row["Question"]).strip()
        if not q.endswith("?"):
            q += "?"
        return f"Question: {q}\nAnswer:"
    raise ValueError(dtype)


# --------------------------------------------------------------------------
# Log-likelihood requests (the "loglik" scoring method)
# Formats follow EleutherAI lm-evaluation-harness (zero-shot).
# --------------------------------------------------------------------------
def _fmt_subject(s) -> str:
    """'high_school_biology' -> 'high school biology'; missing or empty -> 'general knowledge'."""
    if s is None or (isinstance(s, float) and s != s) or not str(s).strip():
        return "general knowledge"
    return " ".join(str(s).split("_"))


def loglik_request(row: pd.Series, dtype: str) -> Tuple[str, List[str]]:
    """Return (context, [continuation per choice])."""
    if dtype == "mmlu":
        ctx = (
            f"The following are multiple choice questions (with answers) about "
            f"{_fmt_subject(row.get('subject', 'general knowledge'))}.\n\n"
            f"{str(row['prompt']).strip()}\n"
            + "".join(f"{c}. {str(row[c]).strip()}\n" for c in MMLU_LETTERS)
            + "Answer:"
        )
        return ctx, [f" {c}" for c in MMLU_LETTERS]
    if dtype == "piqa":
        return f"Question: {row['goal']}\nAnswer:", [f" {row['sol1']}", f" {row['sol2']}"]
    if dtype == "social_iqa":
        return (
            f"Q: {row['context']} {row['question']}\nA:",
            [f" {row[c]}" for c in ["answerA", "answerB", "answerC"]],
        )
    raise ValueError(f"No log-likelihood formulation for {dtype}")


def supports_loglik(dtype: str) -> bool:
    return DATASET_CONFIGS.get(dtype, {}).get("multiple_choice", False)


# --------------------------------------------------------------------------
# Answer extraction for generative multiple choice (used by scoring scripts)
# --------------------------------------------------------------------------
import re


def extract_choice_number(text, num_choices: int) -> Optional[int]:
    """1-based choice from a generation for numbered-choice tasks (PIQA,
    Social IQA).  Returns None if no valid choice is found."""
    t = re.sub(r"<[^>\n]+>", " ", str(text))
    hi = str(num_choices)
    m = re.search(rf"\b([1-{hi}])\b", t)
    if m:
        return int(m.group(1))
    # Upper-case only: the legacy scorer also accepted lower-case a/b/c,
    # which matches the English article "a" inside free text.
    letters = "ABC"[:num_choices]
    m = re.search(rf"\b([{letters}])\b", t)
    if m:
        return letters.index(m.group(1)) + 1
    return None


def extract_choice_strict(text, valid: List[str]) -> Optional[str]:
    """Strict extraction: the first non-blank token of the generation must be
    one of ``valid`` (e.g. A-D or 1-2), not followed by another letter/digit (so 'A', 'A.', 'A:', '2<|end|>' count; 'Answer', 'a person', '12' do not).
    Anything else counts as an invalid (unparseable) answer."""
    t = re.sub(r"<[^>\n]+>", " ", str(text)).strip()
    t = re.sub(r"^(answer|the answer is)\s*[:\-]?\s*", "", t, flags=re.IGNORECASE)
    m = re.match(r"^\(?([A-Za-z0-9])\)?(?![A-Za-z0-9])", t)
    if m and m.group(1) in valid:  # case-sensitive: "a person..." is not "A"
        return m.group(1)
    return None
