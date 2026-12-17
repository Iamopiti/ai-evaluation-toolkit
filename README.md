# AI Evaluation Toolkit

Small, dependency-free Python tools for the two jobs at the heart of AI training data work:

1. **Rubric-based response evaluation** — score an AI-generated response against weighted criteria (accuracy, factual correctness, tone, instruction-following) and get a normalised grade with per-criterion feedback.
2. **Annotation dataset quality checks** — scan a labelled dataset (CSV or JSONL) for missing labels, duplicate items, empty text, invalid labels and label imbalance before it is used for training.

Built by Oghenenyore Daniel Opiti, an AI data & quality evaluator (Mercor, Remotask, Appen/CrowdGen) based in Ughelli, Nigeria.

## Quick start

No installation needed — Python 3.9+ only.

### Score a response against a rubric

```bash
python -m ai_eval_toolkit rubric examples/rubric.json examples/scores.json
```

`rubric.json` defines the criteria and their weights; `scores.json` gives a 1–5 score per criterion. The tool validates both files, then prints the weighted score, percentage and grade.

### Check an annotation dataset

```bash
python -m ai_eval_toolkit check examples/annotations.csv --labels positive,negative,neutral
```

The checker reports row-level problems (missing or invalid labels, empty text, exact duplicates) and a label distribution summary, and exits non-zero if problems are found — handy in a data pipeline.

JSONL input works too:

```bash
python -m ai_eval_toolkit check examples/annotations.jsonl --labels positive,negative,neutral
```

## Project layout

```
ai_eval_toolkit/
    rubric.py      # weighted rubric scoring and validation
    dataset_qa.py  # annotation dataset quality checks (CSV/JSONL)
    __main__.py    # command-line interface
examples/          # sample rubric, scores and annotation files
tests/             # unittest suite
```

## Run the tests

```bash
python -m unittest discover -s tests
```

## Licence

MIT — see [LICENSE](LICENSE).
