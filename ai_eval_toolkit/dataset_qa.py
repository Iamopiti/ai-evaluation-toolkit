"""Quality checks for annotation datasets.

Reads a CSV or JSONL file of labelled items (``text`` and ``label``
fields by default) and reports the problems that most often slip into
training data: missing or invalid labels, empty text, exact duplicate
items, and a label distribution so the reviewer can spot imbalance.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class QAReport:
    total_rows: int = 0
    problems: list[str] = field(default_factory=list)
    label_counts: Counter = field(default_factory=Counter)

    @property
    def ok(self) -> bool:
        return not self.problems

    @property
    def imbalance_ratio(self) -> float | None:
        """Largest label count divided by the smallest, or None if <2 labels."""
        if len(self.label_counts) < 2:
            return None
        counts = self.label_counts.values()
        return max(counts) / min(counts)


def load_rows(path: str | Path) -> list[dict]:
    """Load rows from a .csv or .jsonl file."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open(newline="", encoding="utf-8") as fh:
            return list(csv.DictReader(fh))
    if suffix in (".jsonl", ".ndjson"):
        rows = []
        with path.open(encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Line {line_no} is not valid JSON: {exc.msg}") from exc
        return rows
    raise ValueError(f"Unsupported file type {suffix!r}; use .csv or .jsonl.")


def check_dataset(
    rows: list[dict],
    allowed_labels: set[str] | None = None,
    text_field: str = "text",
    label_field: str = "label",
) -> QAReport:
    """Run quality checks over loaded rows and return a report."""
    report = QAReport(total_rows=len(rows))
    seen_texts: dict[str, int] = {}

    for index, row in enumerate(rows, start=1):
        text = (row.get(text_field) or "").strip() if isinstance(row.get(text_field), str) else row.get(text_field)
        label = row.get(label_field)
        if isinstance(label, str):
            label = label.strip()

        if not text:
            report.problems.append(f"Row {index}: empty or missing {text_field!r}.")
        elif isinstance(text, str):
            key = " ".join(text.lower().split())
            if key in seen_texts:
                report.problems.append(
                    f"Row {index}: duplicate of row {seen_texts[key]}."
                )
            else:
                seen_texts[key] = index

        if not label:
            report.problems.append(f"Row {index}: missing {label_field!r}.")
        else:
            report.label_counts[label] += 1
            if allowed_labels is not None and label not in allowed_labels:
                report.problems.append(
                    f"Row {index}: label {label!r} is not one of {sorted(allowed_labels)}."
                )

    return report
