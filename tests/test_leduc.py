"""Tests for Leduc Poker implementation."""

import pytest

from gto.core.types import Action, ActionType, Card
from gto.physics.leduc import LeducPoker
from gto.memory.infoset import InMemoryInfoSetStore
from gto.brain.cfr import CFRSolver
from gto.gym.evaluator import Evaluator


class TestLeducPoker:
    def test_initial_state(self) -> None:
        engine = LeducPoker()
        state = engine.get_initial_state()

        assert state.current_player == 0
        assert state.pot == 2
        assert not state.is_terminal
        assert len(state.private_cards) == 2
        assert state.street == 0
        assert len(state.board_cards) == 0

    def test_legal_actions_initial(self) -> None:
        engine = LeducPoker()
        state = engine.get_initial_state()
        actions = engine.get_legal_actions(state)

        assert len(actions) == 2
        assert Action.check() in actions
        assert Action.bet(2) in actions

    def test_check_check_advances_to_flop(self) -> None:
        engine = LeducPoker()
        state = engine.get_initial_state_with_cards(
            (Card(3, 0), Card(1, 1)), Card(2, 0)
        )

        state = engine.apply_action_with_board(state, Action.check(), None)
        assert state.current_player == 1

        state = engine.apply_action_with_board(state, Action.check(), Card(2, 0))
        assert state.street == 1
        assert len(state.board_cards) == 1

    def test_bet_call_advances_to_flop(self) -> None:
        engine = LeducPoker()
        state = engine.get_initial_state_with_cards(
            (Card(3, 0), Card(1, 1)), None
        )

        state = engine.apply_action_with_board(state, Action.bet(2), None)
        state = engine.apply_action_with_board(state, Action.call(), Card(2, 0))

        assert state.street == 1
        assert len(state.board_cards) == 1

    def test_fold_terminal(self) -> None:
        engine = LeducPoker()
        state = engine.get_initial_state_with_cards((Card(3, 0), Card(1, 1)), None)

        state = engine.apply_action_with_board(state, Action.bet(2), None)
        state = engine.apply_action_with_board(state, Action.fold(), None)

        assert state.is_terminal
        assert state.payoffs[0] == 1.0
        assert state.payoffs[1] == -1.0

    def test_showdown_pair_wins(self) -> None:
        engine = LeducPoker()
        state = engine.get_initial_state_with_cards(
            (Card(2, 0), Card(3, 1)), Card(2, 1)
        )

        state = engine.apply_action_with_board(state, Action.check(), None)
        state = engine.apply_action_with_board(state, Action.check(), Card(2, 1))

        assert state.street == 1

        state = engine.apply_action_with_board(state, Action.check(), None)
        state = engine.apply_action_with_board(state, Action.check(), None)

        assert state.is_terminal
        assert state.payoffs[0] > 0
        assert state.payoffs[1] < 0

    def test_showdown_high_card_wins(self) -> None:
        engine = LeducPoker()
        state = engine.get_initial_state_with_cards(
            (Card(3, 0), Card(1, 1)), Card(2, 0)
        )

        state = engine.apply_action_with_board(state, Action.check(), None)
        state = engine.apply_action_with_board(state, Action.check(), Card(2, 0))
        state = engine.apply_action_with_board(state, Action.check(), None)
        state = engine.apply_action_with_board(state, Action.check(), None)

        assert state.is_terminal
        assert state.payoffs[0] > 0

    def test_info_set_key_format(self) -> None:
        engine = LeducPoker()
        state = engine.get_initial_state_with_cards(
            (Card(3, 0), Card(1, 1)), None
        )

        key_p0 = engine.get_info_set_key(state, 0)
        key_p1 = engine.get_info_set_key(state, 1)

        assert "K" in key_p0
        assert "J" in key_p1
        assert ":" in key_p0

        state = engine.apply_action_with_board(state, Action.check(), None)
        state = engine.apply_action_with_board(state, Action.check(), Card(2, 0))

        key_with_board = engine.get_info_set_key(state, 0)
        assert "|" in key_with_board
        assert "Q" in key_with_board

    def test_max_raises_per_round(self) -> None:
        engine = LeducPoker()
        state = engine.get_initial_state_with_cards(
            (Card(3, 0), Card(1, 1)), None
        )

        state = engine.apply_action_with_board(state, Action.bet(2), None)
        actions = engine.get_legal_actions(state)
        assert Action.raise_to(2) in actions

        state = engine.apply_action_with_board(state, Action.raise_to(2), None)
        actions = engine.get_legal_actions(state)
        assert Action.raise_to(2) not in actions
        assert Action.call() in actions
        assert Action.fold() in actions

    def test_enumerate_deals(self) -> None:
        engine = LeducPoker()
        deals = list(engine.iter_initial_states())

        assert len(deals) == 30
        total_prob = sum(prob for _, prob in deals)
        assert abs(total_prob - 1.0) < 1e-10


class TestLeducCFR:
    def test_cfr_single_iteration(self) -> None:
        engine = LeducPoker()
        store = InMemoryInfoSetStore()
        solver = CFRSolver(engine, store)

        solver.train_iteration()

        assert solver.iteration == 1
        assert len(store) > 0

    def test_cfr_convergence(self) -> None:
        """Test that CFR converges for Leduc Poker (may need more iterations)."""
        engine = LeducPoker()
        store = InMemoryInfoSetStore()
        solver = CFRSolver(engine, store)

        for _ in range(500):
            solver.train_iteration()

        evaluator = Evaluator(engine, store)
        exploitability = evaluator.compute_exploitability()

        assert exploitability < 0.5

    def test_leduc_has_more_info_sets_than_kuhn(self) -> None:
        from gto.physics.kuhn import KuhnPoker

        kuhn_engine = KuhnPoker()
        kuhn_store = InMemoryInfoSetStore()
        kuhn_solver = CFRSolver(kuhn_engine, kuhn_store)

        leduc_engine = LeducPoker()
        leduc_store = InMemoryInfoSetStore()
        leduc_solver = CFRSolver(leduc_engine, leduc_store)

        for _ in range(100):
            kuhn_solver.train_iteration()
            leduc_solver.train_iteration()

        assert len(leduc_store) > len(kuhn_store)
