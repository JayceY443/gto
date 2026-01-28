"""Tests for strategy evaluation and exploitability calculation."""

import pytest

from gto.core.types import Action, Card
from gto.physics.kuhn import KuhnPoker
from gto.physics.leduc import LeducPoker
from gto.memory.infoset import InMemoryInfoSetStore
from gto.brain.cfr import CFRSolver
from gto.gym.evaluator import Evaluator


class TestEvaluatorBasics:
    """Basic functionality tests for Evaluator."""

    def test_evaluator_initialization(self) -> None:
        engine = KuhnPoker()
        store = InMemoryInfoSetStore()
        evaluator = Evaluator(engine, store)

        assert evaluator.engine is engine
        assert evaluator.store is store
        assert evaluator._num_players == 2

    def test_game_value_untrained(self) -> None:
        """Untrained strategy should have zero-sum game value."""
        engine = KuhnPoker()
        store = InMemoryInfoSetStore()
        solver = CFRSolver(engine, store)

        solver.train_iteration()

        evaluator = Evaluator(engine, store)
        game_value = evaluator.compute_game_value()

        assert len(game_value) == 2
        assert abs(game_value[0] + game_value[1]) < 1e-10

    def test_exploitability_non_negative(self) -> None:
        """Exploitability should always be non-negative."""
        engine = KuhnPoker()
        store = InMemoryInfoSetStore()
        solver = CFRSolver(engine, store)

        for _ in range(100):
            solver.train_iteration()

        evaluator = Evaluator(engine, store)
        exploitability = evaluator.compute_exploitability()

        assert exploitability >= -1e-10

    def test_best_response_at_least_game_value(self) -> None:
        """Best response value should be >= game value for each player."""
        engine = KuhnPoker()
        store = InMemoryInfoSetStore()
        solver = CFRSolver(engine, store)

        for _ in range(500):
            solver.train_iteration()

        evaluator = Evaluator(engine, store)
        game_value = evaluator.compute_game_value()

        for player in range(2):
            br_value = evaluator.compute_best_response_value(player)
            assert br_value >= game_value[player] - 1e-6


class TestKuhnPokerEvaluation:
    """Tests specific to Kuhn Poker evaluation."""

    def test_kuhn_theoretical_game_value(self) -> None:
        """Kuhn Poker has a theoretical game value of -1/18 for player 0."""
        engine = KuhnPoker()
        store = InMemoryInfoSetStore()
        solver = CFRSolver(engine, store)

        for _ in range(10000):
            solver.train_iteration()

        evaluator = Evaluator(engine, store)
        game_value = evaluator.compute_game_value()

        theoretical_value = -1.0 / 18.0
        assert abs(game_value[0] - theoretical_value) < 0.01

    def test_kuhn_exploitability_convergence(self) -> None:
        """Exploitability should decrease as CFR converges."""
        engine = KuhnPoker()
        store = InMemoryInfoSetStore()
        solver = CFRSolver(engine, store)
        evaluator = Evaluator(engine, store)

        exploits = []
        for i in range(5000):
            solver.train_iteration()
            if (i + 1) % 1000 == 0:
                exploits.append(evaluator.compute_exploitability())

        assert exploits[-1] < exploits[0]
        assert exploits[-1] < 0.01

    def test_kuhn_enumerate_game_states(self) -> None:
        """Kuhn Poker should enumerate 6 initial states (3P2 permutations)."""
        engine = KuhnPoker()
        store = InMemoryInfoSetStore()
        evaluator = Evaluator(engine, store)

        states = list(evaluator._enumerate_game_states())
        assert len(states) == 6

        total_prob = sum(prob for _, _, prob in states)
        assert abs(total_prob - 1.0) < 1e-10

        for state, board, _ in states:
            assert board is None


class TestLeducPokerEvaluation:
    """Tests specific to Leduc Poker evaluation."""

    def test_leduc_has_community_cards(self) -> None:
        """Leduc Poker should be identified as having community cards."""
        engine = LeducPoker()
        store = InMemoryInfoSetStore()
        evaluator = Evaluator(engine, store)

        assert evaluator._has_community_cards()

    def test_leduc_enumerate_game_states(self) -> None:
        """Leduc should enumerate 120 states (30 deals × 4 board cards)."""
        engine = LeducPoker()
        store = InMemoryInfoSetStore()
        evaluator = Evaluator(engine, store)

        states = list(evaluator._enumerate_game_states())
        assert len(states) == 120

        total_prob = sum(prob for _, _, prob in states)
        assert abs(total_prob - 1.0) < 1e-10

        for state, board, _ in states:
            assert board is not None

    def test_leduc_zero_sum_game_value(self) -> None:
        """Leduc Poker should have zero-sum game value."""
        engine = LeducPoker()
        store = InMemoryInfoSetStore()
        solver = CFRSolver(engine, store)

        for _ in range(100):
            solver.train_iteration()

        evaluator = Evaluator(engine, store)
        game_value = evaluator.compute_game_value()

        assert abs(game_value[0] + game_value[1]) < 1e-10

    def test_leduc_player0_disadvantage(self) -> None:
        """In Leduc Poker, player 0 (first to act) has position disadvantage."""
        engine = LeducPoker()
        store = InMemoryInfoSetStore()
        solver = CFRSolver(engine, store)

        for _ in range(1000):
            solver.train_iteration()

        evaluator = Evaluator(engine, store)
        game_value = evaluator.compute_game_value()

        assert game_value[0] < 0
        assert game_value[1] > 0

    def test_leduc_exploitability_positive(self) -> None:
        """Leduc Poker exploitability should be positive and decreasing."""
        engine = LeducPoker()
        store = InMemoryInfoSetStore()
        solver = CFRSolver(engine, store)

        for _ in range(500):
            solver.train_iteration()

        evaluator = Evaluator(engine, store)
        exploitability = evaluator.compute_exploitability()

        assert exploitability >= 0
        assert exploitability < 0.5

    def test_leduc_best_response_consistency(self) -> None:
        """Best response values should be consistent across multiple calls."""
        engine = LeducPoker()
        store = InMemoryInfoSetStore()
        solver = CFRSolver(engine, store)

        for _ in range(200):
            solver.train_iteration()

        evaluator = Evaluator(engine, store)

        br0_first = evaluator.compute_best_response_value(0)
        br0_second = evaluator.compute_best_response_value(0)
        br1_first = evaluator.compute_best_response_value(1)
        br1_second = evaluator.compute_best_response_value(1)

        assert abs(br0_first - br0_second) < 1e-10
        assert abs(br1_first - br1_second) < 1e-10


class TestStrategyHelpers:
    """Tests for strategy helper methods."""

    def test_get_strategy_with_trained_data(self) -> None:
        """Should return trained strategy when available."""
        engine = KuhnPoker()
        store = InMemoryInfoSetStore()
        solver = CFRSolver(engine, store)

        for _ in range(100):
            solver.train_iteration()

        evaluator = Evaluator(engine, store)

        for info_key in store.keys():
            actions = [Action.check(), Action.bet(1)]
            strategy = evaluator._get_strategy(info_key, actions)
            assert len(strategy) > 0
            assert abs(sum(strategy.values()) - 1.0) < 1e-6

    def test_get_strategy_uniform_fallback(self) -> None:
        """Should return uniform strategy for unknown info sets."""
        engine = KuhnPoker()
        store = InMemoryInfoSetStore()
        evaluator = Evaluator(engine, store)

        actions = [Action.check(), Action.bet(1), Action.fold()]
        strategy = evaluator._get_strategy("unknown_key", actions)

        assert len(strategy) == 3
        for prob in strategy.values():
            assert abs(prob - 1.0 / 3.0) < 1e-10

    def test_get_strategy_empty_actions(self) -> None:
        """Should handle empty action list gracefully."""
        engine = KuhnPoker()
        store = InMemoryInfoSetStore()
        evaluator = Evaluator(engine, store)

        strategy = evaluator._get_strategy("any_key", [])
        assert len(strategy) == 0


class TestBackwardCompatibility:
    """Tests for backward compatibility methods."""

    def test_get_game_value_alias(self) -> None:
        """get_game_value should be an alias for compute_game_value."""
        engine = KuhnPoker()
        store = InMemoryInfoSetStore()
        solver = CFRSolver(engine, store)

        for _ in range(100):
            solver.train_iteration()

        evaluator = Evaluator(engine, store)

        old_method = evaluator.get_game_value()
        new_method = evaluator.compute_game_value()

        for player in range(2):
            assert abs(old_method[player] - new_method[player]) < 1e-10
