"""Shared interface for constraint-satisfaction tasks.

Every task maps an instance to a fixed-length integer assignment (one value per
variable). Evaluation checks *validity* against the constraints rather than
equality to a reference solution, since many instances have several solutions.
"""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Generic, TypeVar

Instance = TypeVar("Instance")
Assignment = Sequence[int]


class Task(ABC, Generic[Instance]):
    name: str

    @abstractmethod
    def num_variables(self, instance: Instance) -> int: ...

    @abstractmethod
    def domain_size(self, instance: Instance) -> int:
        """Values are integers in ``[0, domain_size)``."""

    @abstractmethod
    def num_constraints(self, instance: Instance) -> int: ...

    @abstractmethod
    def count_violations(self, instance: Instance, assignment: Assignment) -> int:
        """Number of violated constraints. Out-of-domain values count as violations."""

    # --- generation / labeling (implemented per task) ---------------------------------

    def generate(self, rng: random.Random, **difficulty) -> Instance:
        raise NotImplementedError

    def solve(self, instance: Instance) -> list[int] | None:
        """Exact solver used for training labels and the runtime reference."""
        raise NotImplementedError

    # --- shared helpers ------------------------------------------------------------------

    def is_valid(self, instance: Instance, assignment: Assignment) -> bool:
        return (
            len(assignment) == self.num_variables(instance)
            and self.count_violations(instance, assignment) == 0
        )

    def satisfaction_rate(self, instance: Instance, assignment: Assignment) -> float:
        n = self.num_constraints(instance)
        return 1.0 - self.count_violations(instance, assignment) / n if n else 1.0

    def random_assignment(self, instance: Instance, rng: random.Random) -> list[int]:
        d = self.domain_size(instance)
        return [rng.randrange(d) for _ in range(self.num_variables(instance))]

    def _check_length(self, instance: Instance, assignment: Assignment) -> None:
        n = self.num_variables(instance)
        if len(assignment) != n:
            raise ValueError(f"{self.name}: expected {n} values, got {len(assignment)}")
