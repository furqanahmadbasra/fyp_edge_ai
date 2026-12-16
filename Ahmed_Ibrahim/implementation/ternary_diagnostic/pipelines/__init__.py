"""Training and evaluation pipelines, one module per phase of the workflow.

    data         M0  scanning, patient-level splits, loaders
    teachers     1   FP32 teachers (and fine-tuned Bio_ClinicalBERT)
    students     2   ternary students: QAT + distillation
    alignment    3   projectors, shared adapter, prototypes
    calibration  4   temperatures and reliability heads on validation data
    fusion       5   availability-aware fusion, beta, final QAT fine-tune
    evaluation       branches, ICBHI score, seven subsets, size, latency
    export           deployable package
    baselines        Table 2 comparisons
"""

from .context import RunContext
from .run import PHASES, run_phase, run_pipeline

__all__ = ["PHASES", "RunContext", "run_phase", "run_pipeline"]
