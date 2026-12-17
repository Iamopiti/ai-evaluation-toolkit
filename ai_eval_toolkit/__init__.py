"""AI Evaluation Toolkit: rubric scoring and annotation dataset QA."""

from .dataset_qa import QAReport, check_dataset, load_rows
from .rubric import RubricResult, evaluate

__all__ = ["QAReport", "RubricResult", "check_dataset", "evaluate", "load_rows"]
__version__ = "0.1.0"
