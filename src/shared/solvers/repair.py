"""Repair: turns a near-valid draft into a valid solution.

The same repair is run from every starting point (random, greedy heuristic, each
model's draft) so the application metric compares starts, not repair algorithms.
Planned: min-conflicts local search.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from ..tasks.base import Task


@dataclass
class RepairResult:
    assignment: list[int]
    solved: bool
    steps: int
    seconds: float


def min_conflicts(
    task: Task, instance, start: list[int], rng: random.Random, max_steps: int = 100_000
) -> RepairResult:
    raise NotImplementedError("Plan step 1: implement min-conflicts repair")
