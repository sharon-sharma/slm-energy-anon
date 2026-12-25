# Datasets

| File | Task | Items | Source / split | Format | Scored by |
|---|---|---|---|---|---|
| `MMLU.csv` | 57-subject knowledge, 4-way MC | 14,042 | **Official MMLU test split** (Hendrycks et al., 2021): Hugging Face [`cais/mmlu`](https://huggingface.co/datasets/cais/mmlu), config `all`, split `test`. Built by `prepare_mmlu.py`, which refuses to write the file unless the split has exactly 14,042 questions, 57 subjects and four options each, and records the HF revision and SHA-256 in `MMLU.provenance.json`. Licence MIT. **Replaces** the earlier file used up to results_final_V3 (14,051 rows = 13,869 unique questions from a stripped copy, 182 duplicates, 823 rows without a subject; see CHANGES.md 2.18). | id, prompt, A, B, C, D, answer (letter), subject | accuracy (generative + log-likelihood) |
| `PIQA.csv` | Physical commonsense, 2-way MC | 1,838 | **PIQA validation split** (Bisk et al., 2020). The test labels are hidden, so validation is the standard evaluation split. Downloaded from `github.com/ybisk/ybisk.github.io/piqa/data` (commit `21edab4`). SHA-256: `valid.jsonl` 93503cc9…ef72d, `valid-labels.lst` b4192dc3…bceb. Licence AFL-3.0. | id, goal, sol1, sol2, label (0/1) | accuracy (generative + log-likelihood acc_norm) |
| `SocialIQA.csv` | Social commonsense, 3-way MC | 1,954 | Social IQA dev split (Sap et al., 2019). **This file was `PIQA.csv` in run 1**; it was renamed when the real PIQA was added. | context, question, answerA–C, label (1–3) | accuracy (generative + log-likelihood acc_norm) |
| `HumanEval.csv` | Python code generation | 164 | HumanEval (Chen et al., 2021) | task_id, prompt, canonical_solution, test, entry_point | pass@1 (official execution protocol) |
| `Summarization.csv` | News summarization | 11,490 | **CNN/DailyMail v3.0.0, test split** (Hugging Face [`abisee/cnn_dailymail`](https://huggingface.co/datasets/abisee/cnn_dailymail), config `3.0.0`, non-anonymised). Built by `prepare_cnn_dailymail.py`, which checks that the article ids are exactly the official test list (`cnn_dailymail_test_ids.txt`, from `url_lists/all_test.txt` of [abisee/cnn-dailymail](https://github.com/abisee/cnn-dailymail) @ `b15ad0a`) and records the HF revision in `Summarization.provenance.json`. Licence Apache-2.0. Replaces the earlier Kaggle repack (see CHANGES.md 2.13). | id, text (= article), summary (= highlights) | ROUGE-1/2/L |
| `QuestionAnswer.csv` | Closed-book open-domain QA | 3,610 (up to results_final_V3 the loader skipped `nq_open-validation-2890`, whose only accepted answer is the literal string "N/A"; fixed, see CHANGES.md 2.18) | **NaturalQuestions-Open (NQ-Open)**, the standard open-domain evaluation split (Kwiatkowski et al., 2019; Lee et al., 2019). Hugging Face [`google-research-datasets/nq_open`](https://huggingface.co/datasets/google-research-datasets/nq_open), config `nq_open`, split `validation`, revision `5dd9790` (pinned). Built by `prepare_nq_open.py`, which checks the split has exactly 3,610 questions and records the revision in `QuestionAnswer.provenance.json`. Licence CC BY-SA 3.0. Replaces the run-1 Wikipedia QA file, whose questions often needed the missing article (CHANGES.md 2.17). | id, Question, Answer (first accepted answer), Answers (JSON list of all accepted answers) | exact match against any accepted answer (+ F1) |

To regenerate `MMLU.csv` (once, on the cluster): `python Datasets/prepare_mmlu.py`.

To regenerate `PIQA.csv`:

```python
import json, pandas as pd
rows = [json.loads(l) for l in open("valid.jsonl")]
labels = [int(x) for x in open("valid-labels.lst").read().split()]
df = pd.DataFrame(rows); df["label"] = labels
df.insert(0, "id", [f"piqa-valid-{i}" for i in range(len(df))])
df[["id", "goal", "sol1", "sol2", "label"]].to_csv("PIQA.csv", index=False)
```

## Citation for the summarization data

CNN/DailyMail, version 3.0.0 (test split, 11,490 articles), as distributed in the Hugging Face dataset `abisee/cnn_dailymail`:

```bibtex
@inproceedings{hermann2015teaching,
  title     = {Teaching Machines to Read and Comprehend},
  author    = {Hermann, Karl Moritz and Ko{\v{c}}isk{\'y}, Tom{\'a}{\v{s}} and Grefenstette, Edward and
               Espeholt, Lasse and Kay, Will and Suleyman, Mustafa and Blunsom, Phil},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2015}
}

@inproceedings{see2017get,
  title     = {Get To The Point: Summarization with Pointer-Generator Networks},
  author    = {See, Abigail and Liu, Peter J. and Manning, Christopher D.},
  booktitle = {Proceedings of the 55th Annual Meeting of the Association for Computational Linguistics (ACL)},
  pages     = {1073--1083},
  year      = {2017}
}
```

Suggested text for the paper: *"For summarization we use the test split of CNN/DailyMail
v3.0.0 (11,490 articles; Hermann et al., 2015; See et al., 2017), obtained from the Hugging Face
dataset `abisee/cnn_dailymail` (revision `<hf_revision from Summarization.provenance.json>`)."*

## Citation for the QA data

NaturalQuestions-Open (NQ-Open), `validation` split (3,610 questions; used as the test set in the
open-domain QA literature), Hugging Face dataset `google-research-datasets/nq_open`, revision `5dd9790a`:

```bibtex
@article{kwiatkowski2019natural,
  title   = {Natural Questions: A Benchmark for Question Answering Research},
  author  = {Kwiatkowski, Tom and Palomaki, Jennimaria and Redfield, Olivia and Collins, Michael and
             Parikh, Ankur and Alberti, Chris and Epstein, Danielle and Polosukhin, Illia and Devlin, Jacob and
             Lee, Kenton and Toutanova, Kristina and Jones, Llion and Kelcey, Matthew and Chang, Ming-Wei and
             Dai, Andrew M. and Uszkoreit, Jakob and Le, Quoc and Petrov, Slav},
  journal = {Transactions of the Association for Computational Linguistics},
  volume  = {7},
  pages   = {452--466},
  year    = {2019}
}

@inproceedings{lee2019latent,
  title     = {Latent Retrieval for Weakly Supervised Open Domain Question Answering},
  author    = {Lee, Kenton and Chang, Ming-Wei and Toutanova, Kristina},
  booktitle = {Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics (ACL)},
  pages     = {6086--6096},
  year      = {2019}
}
```

Suggested text for the paper: *"For closed-book question answering we use NaturalQuestions-Open
(Kwiatkowski et al., 2019; Lee et al., 2019), the 3,610-question evaluation split of the Hugging Face
dataset `google-research-datasets/nq_open` (revision `5dd9790`). Models see only the question and are
scored by exact match against any of the accepted answers after SQuAD normalisation."*

## Preparing the summarization and QA files (once, on the cluster)

```bash
pip install -r requirements.txt            # includes pyarrow for the parquet download
python Datasets/prepare_cnn_dailymail.py   # writes Summarization.csv + Summarization.provenance.json
python Datasets/prepare_nq_open.py         # writes QuestionAnswer.csv + QuestionAnswer.provenance.json
```
