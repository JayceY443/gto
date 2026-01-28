"""Tests for CFR algorithm implementation."""

import pytest

from gto.core.types import Action, Card
from gto.physics.kuhn import KuhnPoker
from gto.memory.infoset import InMemoryInfoSetStore
from gto.brain.cfr import CFRSolver
from gto.gym.trainer import Trainer
from gto.gym.evaluator import Evaluator


class TestCFR:
    def test_cfr_single_iteration(self) -> None:
        engine = KuhnPoker()
        store = InMemoryInfoSetStore()
        solver = CFRSolver(engine, store)

        solver.train_iteration()

        assert solver.iteration == 1
        assert len(store) > 0

    def test_cfr_convergence(self) -> None:
        """Test that CFR converges to Nash equilibrium for Kuhn Poker."""
        engine = KuhnPoker()
        store = InMemoryInfoSetStore()
        solver = CFRSolver(engine, store)

        for _ in range(1000):
            solver.train_iteration()

        evaluator = Evaluator(engine, store)
        exploitability = evaluator.compute_exploitability()

        assert exploitability < 0.05

    def test_trainer_integration(self) -> None:
        engine = KuhnPoker()
        store = InMemoryInfoSetStore()
        solver = CFRSolver(engine, store)
        trainer = Trainer(solver)

        metrics_log = []

        def callback(metrics):
            metrics_log.append(metrics)

        trainer.train(iterations=100, callback=callback, callback_interval=50)

        assert solver.iteration == 100
        assert len(metrics_log) == 2

    def test_kuhn_nash_equilibrium(self) -> None:
        """
        Verify known Nash equilibrium properties for Kuhn Poker.

        In Nash equilibrium:
        - Player 0 with K: bet with probability alpha in [0, 1/3]
        - Player 0 with Q: always check
        - Player 0 with J: bet with probability alpha/3 (bluff)
        """
        engine = KuhnPoker()
        store = InMemoryInfoSetStore()
        solver = CFRSolver(engine, store)

        for _ in range(5000):
            solver.train_iteration()

        evaluator = Evaluator(engine, store)

        q_key = None
        for key in store.keys():
            if "Q" in key or "Card(2" in key:
                if ":" in key and key.split(":")[1] == "":
                    q_key = key
                    break

        if q_key:
            strategy = store.get_average_strategy(q_key)
            bet_action = Action.bet(1)
            check_action = Action.check()

            if bet_action in strategy:
                assert strategy[bet_action] < 0.15

        exploitability = evaluator.compute_exploitability()
        assert exploitability < 0.02

    def test_game_value(self) -> None:
        """Kuhn Poker has a theoretical game value of -1/18 for player 0."""
        engine = KuhnPoker()
        store = InMemoryInfoSetStore()
        solver = CFRSolver(engine, store)

        for _ in range(10000):
            solver.train_iteration()

        evaluator = Evaluator(engine, store)
        game_value = evaluator.get_game_value()

        theoretical_p0_value = -1.0 / 18.0
        assert abs(game_value[0] - theoretical_p0_value) < 0.02


class TestInfoSetStore:
    def test_get_or_create(self) -> None:
        store = InMemoryInfoSetStore()
        actions = [Action.check(), Action.bet(1)]

        data = store.get_or_create("test_key", actions)

        assert data is not None
        assert len(data.regret_sum) == 2

    def test_update_regrets(self) -> None:
        store = InMemoryInfoSetStore()
        actions = [Action.check(), Action.bet(1)]
        store.get_or_create("test_key", actions)

        regrets = {Action.check(): 1.0, Action.bet(1): -1.0}
        store.update_regrets("test_key", regrets)

        strategy = store.get_current_strategy("test_key", actions)
        assert strategy[Action.check()] > strategy[Action.bet(1)]

    def test_serialization(self) -> None:
        store = InMemoryInfoSetStore()
        actions = [Action.check(), Action.bet(1)]
        store.get_or_create("test_key", actions)
        store.update_regrets("test_key", {Action.check(): 1.0, Action.bet(1): 0.5})

        data = store.to_dict()

        new_store = InMemoryInfoSetStore()
        new_store.from_dict(data)

        assert "test_key" in new_store
        old_strategy = store.get_average_strategy("test_key")
        new_strategy = new_store.get_average_strategy("test_key")

        for action in actions:
            assert abs(old_strategy[action] - new_strategy[action]) < 1e-10
