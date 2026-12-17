"""Weighted rubric scoring for AI response evaluation.

A rubric is a list of criteria, each with a name and a positive weight.
An evaluator scores a response from 1 (poor) to 5 (excellent) on every
criterion; this module validates the inputs and produces a weighted
score, a percentage and a letter grade.
"""

from __future__ import annotations

from dataclasses import dataclass

MIN_SCORE = 1
MAX_SCORE = 5


@dataclass
class CriterionResult:
    name: str
    weight: float
    score: float

    @property
    def weighted(self) -> float:
        return self.weight * self.score


@dataclass
class RubricResult:
    criteria: list[CriterionResult]

    @property
    def weighted_score(self) -> float:
        """Weighted average score on the 1-5 scale."""
        total_weight = sum(c.weight for c in self.criteria)
        return sum(c.weighted for c in self.criteria) / total_weight

    @property
    def percentage(self) -> float:
        return (self.weighted_score / MAX_SCORE) * 100

    @property
    def grade(self) -> str:
        pct = self.percentage
        if pct >= 90:
            return "A"
        if pct >= 75:
            return "B"
        if pct >= 60:
            return "C"
        if pct >= 45:
            return "D"
        return "F"

    def weakest(self) -> CriterionResult:
        """The criterion with the lowest score (first one wins ties)."""
        return min(self.criteria, key=lambda c: c.score)


def evaluate(rubric: list[dict], scores: dict) -> RubricResult:
    """Validate a rubric and scores, then return the scored result.

    ``rubric`` is a list of ``{"name": ..., "weight": ...}`` dicts and
    ``scores`` maps each criterion name to a number between 1 and 5.
    Raises ``ValueError`` with a plain-language message on bad input.
    """
    if not rubric:
        raise ValueError("Rubric must contain at least one criterion.")

    names = []
    for item in rubric:
        name = item.get("name")
        weight = item.get("weight")
        if not name or not isinstance(name, str):
            raise ValueError("Every criterion needs a name.")
        if name in names:
            raise ValueError(f"Duplicate criterion in rubric: {name!r}")
        if not isinstance(weight, (int, float)) or weight <= 0:
            raise ValueError(f"Criterion {name!r} needs a positive weight.")
        names.append(name)

    missing = [n for n in names if n not in scores]
    if missing:
        raise ValueError(f"Missing scores for: {', '.join(missing)}")
    unknown = [n for n in scores if n not in names]
    if unknown:
        raise ValueError(f"Scores given for unknown criteria: {', '.join(unknown)}")

    results = []
    for item in rubric:
        name = item["name"]
        score = scores[name]
        if not isinstance(score, (int, float)) or not (MIN_SCORE <= score <= MAX_SCORE):
            raise ValueError(
                f"Score for {name!r} must be between {MIN_SCORE} and {MAX_SCORE}, got {score!r}."
            )
        results.append(CriterionResult(name=name, weight=float(item["weight"]), score=float(score)))

    return RubricResult(criteria=results)
