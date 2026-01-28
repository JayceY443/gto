"""Kuhn Poker implementation.

Kuhn Poker Rules:
- 3 cards: J(1), Q(2), K(3)
- 2 players, each antes 1 chip
- Each player is dealt 1 card
- Actions: check, bet(1), call, fold
- Higher card wins
"""

from dataclasses import dataclass
from typing import Iterator
import itertools

from gto.core.types import Action, ActionType, GameState, GameConfig, PlayerState, Card
from .base import BaseGameEngine
from .deck import Deck


@dataclass
class KuhnState:
    cards: tuple[Card, Card]
    history: tuple[Action, ...]
    pot: int
    bets: tuple[int, int]


class KuhnPoker(BaseGameEngine):
    ANTE = 1
    BET_SIZE = 1

    def __init__(self) -> None:
        config = GameConfig(
            game_type="kuhn",
            num_players=2,
            stack_size=2,
            ante=self.ANTE,
            bet_sizes=[1.0],
        )
        super().__init__(config)
        self._deck = Deck.kuhn_deck()

    def get_initial_state(self) -> GameState:
        shuffled = self._deck.shuffle_remaining()
        cards = (shuffled[0], shuffled[1])
        return self._create_state(cards, ())

    def get_initial_state_with_cards(self, cards: tuple[Card, Card]) -> GameState:
        return self._create_state(cards, ())

    def _create_state(self, cards: tuple[Card, Card], history: tuple[Action, ...]) -> GameState:
        players = [
            PlayerState(stack=self.config.stack_size - self.ANTE, bet=self.ANTE),
            PlayerState(stack=self.config.stack_size - self.ANTE, bet=self.ANTE),
        ]

        current_player = len(history) % 2
        pot = 2 * self.ANTE
        bets = [self.ANTE, self.ANTE]

        for i, action in enumerate(history):
            acting_player = i % 2
            if action.type == ActionType.BET:
                bets[acting_player] += self.BET_SIZE
                players[acting_player].stack -= self.BET_SIZE
                players[acting_player].bet += self.BET_SIZE
                pot += self.BET_SIZE
            elif action.type == ActionType.CALL:
                call_amount = max(bets) - bets[acting_player]
                bets[acting_player] += call_amount
                players[acting_player].stack -= call_amount
                players[acting_player].bet += call_amount
                pot += call_amount
            elif action.type == ActionType.FOLD:
                players[acting_player].folded = True

        is_terminal, payoffs = self._check_terminal(cards, history, pot, bets)

        return GameState(
            config=self.config,
            current_player=current_player,
            players=players,
            pot=pot,
            history=history,
            private_cards=((cards[0],), (cards[1],)),
            board_cards=(),
            deck_dealt=frozenset(cards),
            street=0,
            is_terminal=is_terminal,
            payoffs=payoffs,
            extra={"bets": tuple(bets)},
        )

    def _check_terminal(
        self, cards: tuple[Card, Card], history: tuple[Action, ...], pot: int, bets: list[int]
    ) -> tuple[bool, dict[int, float]]:
        if len(history) == 0:
            return False, {}

        last_action = history[-1]

        if last_action.type == ActionType.FOLD:
            winner = 1 - ((len(history) - 1) % 2)
            payoffs = {0: 0.0, 1: 0.0}
            payoffs[winner] = float(pot - bets[winner])
            payoffs[1 - winner] = float(-bets[1 - winner])
            return True, payoffs

        if len(history) >= 2:
            if history[-1].type == ActionType.CHECK and history[-2].type == ActionType.CHECK:
                return True, self._showdown_payoffs(cards, pot, bets)

            if history[-1].type == ActionType.CALL:
                return True, self._showdown_payoffs(cards, pot, bets)

        return False, {}

    def _showdown_payoffs(self, cards: tuple[Card, Card], pot: int, bets: list[int]) -> dict[int, float]:
        winner = 0 if cards[0].rank > cards[1].rank else 1
        payoffs = {0: 0.0, 1: 0.0}
        payoffs[winner] = float(pot - bets[winner])
        payoffs[1 - winner] = float(-bets[1 - winner])
        return payoffs

    def get_legal_actions(self, state: GameState) -> list[Action]:
        if state.is_terminal:
            return []

        history = state.history
        if len(history) == 0:
            return [Action.check(), Action.bet(self.BET_SIZE)]

        last_action = history[-1]

        if last_action.type == ActionType.CHECK:
            return [Action.check(), Action.bet(self.BET_SIZE)]

        if last_action.type == ActionType.BET:
            return [Action.fold(), Action.call()]

        return []

    def apply_action(self, state: GameState, action: Action) -> GameState:
        cards = (state.private_cards[0][0], state.private_cards[1][0])
        new_history = state.history + (action,)
        return self._create_state(cards, new_history)

    def get_info_set_key(self, state: GameState, player: int) -> str:
        card = state.private_cards[player][0]
        history_str = self._history_to_string(state.history)
        return f"{card}:{history_str}"

    def _enumerate_deals(self) -> Iterator[tuple[GameState, float]]:
        cards = list(self._deck.cards)
        for p1_card, p2_card in itertools.permutations(cards, 2):
            state = self._create_state((p1_card, p2_card), ())
            prob = 1.0 / 6.0
            yield state, prob
