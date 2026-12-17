"""Command-line interface: `python -m ai_eval_toolkit ...`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .dataset_qa import check_dataset, load_rows
from .rubric import evaluate


def _load_json(path: str):
    with Path(path).open(encoding="utf-8") as fh:
        return json.load(fh)


def cmd_rubric(args: argparse.Namespace) -> int:
    rubric = _load_json(args.rubric)
    scores = _load_json(args.scores)
    try:
        result = evaluate(rubric, scores)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    print("Criterion scores")
    for c in result.criteria:
        print(f"  {c.name:<24} score {c.score:g}/5  (weight {c.weight:g})")
    print(f"\nWeighted score: {result.weighted_score:.2f}/5")
    print(f"Percentage:     {result.percentage:.1f}%")
    print(f"Grade:          {result.grade}")
    weakest = result.weakest()
    print(f"Weakest area:   {weakest.name} ({weakest.score:g}/5)")
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    allowed = None
    if args.labels:
        allowed = {label.strip() for label in args.labels.split(",") if label.strip()}
    try:
        rows = load_rows(args.dataset)
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    report = check_dataset(rows, allowed_labels=allowed)
    print(f"Rows checked: {report.total_rows}")
    if report.label_counts:
        print("Label distribution:")
        for label, count in report.label_counts.most_common():
            share = count / report.total_rows * 100 if report.total_rows else 0
            print(f"  {label:<16} {count:>5}  ({share:.1f}%)")
    ratio = report.imbalance_ratio
    if ratio is not None and ratio >= 3:
        print(f"Warning: label imbalance ratio is {ratio:.1f}:1.")

    if report.ok:
        print("\nNo problems found.")
        return 0
    print(f"\n{len(report.problems)} problem(s) found:")
    for problem in report.problems:
        print(f"  - {problem}")
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ai_eval_toolkit",
        description="Rubric scoring and annotation dataset quality checks.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_rubric = sub.add_parser("rubric", help="Score a response against a weighted rubric.")
    p_rubric.add_argument("rubric", help="JSON file: list of {name, weight} criteria.")
    p_rubric.add_argument("scores", help="JSON file: {criterion name: score 1-5}.")
    p_rubric.set_defaults(func=cmd_rubric)

    p_check = sub.add_parser("check", help="Quality-check an annotation dataset (CSV/JSONL).")
    p_check.add_argument("dataset", help="CSV or JSONL file with text and label fields.")
    p_check.add_argument(
        "--labels",
        help="Comma-separated list of allowed labels, e.g. positive,negative,neutral.",
    )
    p_check.set_defaults(func=cmd_check)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
