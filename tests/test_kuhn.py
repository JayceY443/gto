"""Tests for Kuhn Poker implementation."""

import pytest

from gto.core.types import Action, ActionType, Card
from gto.physics.kuhn import KuhnPoker
from gto.physics.deck import Deck


class TestDeck:
    def test_kuhn_deck(self) -> None:
        deck = Deck.kuhn_deck()
        assert len(deck) == 3
        assert Card(1) in deck.remaining()
        assert Card(2) in deck.remaining()
        assert Card(3) in deck.remaining()

    def test_deal(self) -> None:
        deck = Deck.kuhn_deck()
        cards, new_deck = deck.deal(2)
        assert len(cards) == 2
        assert len(new_deck) == 1

    def test_deal_specific(self) -> None:
        deck = Deck.kuhn_deck()
        new_deck = deck.deal_specific((Card(1), Card(2)))
        assert len(new_deck) == 1
        assert Card(3) in new_deck.remaining()


class TestKuhnPoker:
    def test_initial_state(self) -> None:
        engine = KuhnPoker()
        state = engine.get_initial_state()

        assert state.current_player == 0
        assert state.pot == 2
        assert not state.is_terminal
        assert len(state.private_cards) == 2

    def test_legal_actions_initial(self) -> None:
        engine = KuhnPoker()
        state = engine.get_initial_state()
        actions = engine.get_legal_actions(state)

        assert len(actions) == 2
        assert Action.check() in actions
        assert Action.bet(1) in actions

    def test_check_check_showdown(self) -> None:
        engine = KuhnPoker()
        state = engine.get_initial_state_with_cards((Card(3), Card(1)))

        state = engine.apply_action(state, Action.check())
        assert state.current_player == 1
        assert not state.is_terminal

        state = engine.apply_action(state, Action.check())
        assert state.is_terminal
        assert state.payoffs[0] == 1.0
        assert state.payoffs[1] == -1.0

    def test_bet_call_showdown(self) -> None:
        engine = KuhnPoker()
        state = engine.get_initial_state_with_cards((Card(1), Card(3)))

        state = engine.apply_action(state, Action.bet(1))
        assert not state.is_terminal

        state = engine.apply_action(state, Action.call())
        assert state.is_terminal
        assert state.payoffs[0] == -2.0
        assert state.payoffs[1] == 2.0

    def test_bet_fold(self) -> None:
        engine = KuhnPoker()
        state = engine.get_initial_state_with_cards((Card(1), Card(3)))

        state = engine.apply_action(state, Action.bet(1))
        state = engine.apply_action(state, Action.fold())

        assert state.is_terminal
        assert state.payoffs[0] == 1.0
        assert state.payoffs[1] == -1.0

    def test_check_bet_call(self) -> None:
        engine = KuhnPoker()
        state = engine.get_initial_state_with_cards((Card(2), Card(3)))

        state = engine.apply_action(state, Action.check())
        state = engine.apply_action(state, Action.bet(1))
        state = engine.apply_action(state, Action.call())

        assert state.is_terminal
        assert state.payoffs[0] == -2.0
        assert state.payoffs[1] == 2.0

    def test_info_set_key(self) -> None:
        engine = KuhnPoker()
        state = engine.get_initial_state_with_cards((Card(3), Card(1)))

        key_p0 = engine.get_info_set_key(state, 0)
        key_p1 = engine.get_info_set_key(state, 1)

        assert "K" in key_p0 or "3" in key_p0
        assert "J" in key_p1 or "1" in key_p1

    def test_enumerate_deals(self) -> None:
        engine = KuhnPoker()
        deals = list(engine.iter_initial_states())

        assert len(deals) == 6
        total_prob = sum(prob for _, prob in deals)
        assert abs(total_prob - 1.0) < 1e-10
