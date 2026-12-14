"""Per-instance metrics. Validity is checked against constraints, never by matching a
reference solution."""

from __future__ import annotations

from dataclasses import dataclass

from ..tasks.base import Task


@dataclass
class InstanceResult:
    solved: bool
    violations: int
    satisfaction_rate: float
    forward_passes: int | None = None
    inference_seconds: float | None = None
    repair_steps: int | None = None
    repair_seconds: float | None = None


def score(task: Task, instance, assignment: list[int], **timing) -> InstanceResult:
    v = task.count_violations(instance, assignment)
    return InstanceResult(
        solved=v == 0,
        violations=v,
        satisfaction_rate=task.satisfaction_rate(instance, assignment),
        **timing,
    )


def violation_reduction(model_violations: list[int], random_violations: list[int]) -> float:
    """Mean random-assignment violations / mean draft violations. Success target: >= 10."""
    m = sum(model_violations) / len(model_violations)
    r = sum(random_violations) / len(random_violations)
    return float("inf") if m == 0 else r / m
