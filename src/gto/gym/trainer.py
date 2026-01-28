"""Training loop for CFR algorithm."""

from dataclasses import dataclass
from typing import Callable, Any

from gto.brain.cfr import CFRSolver
from gto.core.protocols import PersistenceAdapter


@dataclass
class TrainingMetrics:
    iteration: int
    num_info_sets: int
    exploitability: float | None = None


class Trainer:
    def __init__(
        self,
        solver: CFRSolver,
        persistence: PersistenceAdapter | None = None,
    ):
        self.solver = solver
        self.persistence = persistence

    def train(
        self,
        iterations: int,
        callback: Callable[[TrainingMetrics], None] | None = None,
        callback_interval: int = 100,
        compute_exploitability: bool = False,
        exploitability_interval: int = 1000,
    ) -> None:
        for i in range(iterations):
            self.solver.train_iteration()

            if callback and (i + 1) % callback_interval == 0:
                exploitability = None
                if compute_exploitability and (i + 1) % exploitability_interval == 0:
                    from gto.gym.evaluator import Evaluator

                    evaluator = Evaluator(self.solver.engine, self.solver.store)
                    exploitability = evaluator.compute_exploitability()

                metrics = TrainingMetrics(
                    iteration=self.solver.iteration,
                    num_info_sets=len(self.solver.store.keys()),
                    exploitability=exploitability,
                )
                callback(metrics)

    def save(self, path: str) -> None:
        if self.persistence is None:
            raise ValueError("No persistence adapter configured")

        data = {
            "iteration": self.solver.iteration,
            "info_sets": self.solver.store.to_dict(),
        }
        self.persistence.save(data, path)

    def load(self, path: str) -> None:
        if self.persistence is None:
            raise ValueError("No persistence adapter configured")

        data = self.persistence.load(path)
        self.solver._iteration = data["iteration"]
        self.solver.store.from_dict(data["info_sets"])
