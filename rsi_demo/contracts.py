"""Interfaces for integrating search methods and execution tools independently.

A complete co-optimization pipeline such as DOSA should first emit a candidate
with native cost/provenance; canonical scoring still goes through Evaluator.
"""
from typing import Any, Protocol, Sequence


class Optimizer(Protocol):
    def ask(self, method: str, history: Sequence[dict], mutation_rate: float = 0.4
            ) -> tuple[tuple[int, int, int] | None, dict[str, Any]]:
        """Propose in canonical design space; history provides the tell operation."""
        ...


class Evaluator(Protocol):
    protocol_hash: str
    protocol: dict

    def evaluate(self, task: dict, candidate: Sequence[int], directory,
                 remaining_seconds: float, chosen_rows: list | None = None,
                 experiment_id: str | None = None) -> dict:
        """Return completed/failed, metrics (or None), native costs and artifacts.

        A partial network result must be failed with metrics=None.
        chosen_rows requests fixed-mapping verification rather than a new search.
        """
        ...
