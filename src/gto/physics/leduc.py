"""Leduc Poker implementation.

Leduc Poker Rules:
- 6 cards: 2 suits × 3 ranks (J=1, Q=2, K=3)
- 2 players, each antes 1 chip
- 2 betting rounds: preflop and flop
- Round 1: Each player dealt 1 private card, bet limit = 2
- Round 2: 1 community card dealt, bet limit = 4
- Max 2 bets per round (bet + raise)
- Pair beats non-pair, higher card wins ties
"""

from dataclasses import dataclass
from typing import Iterator
import itertools

from gto.core.types import Action, ActionType, GameState, GameConfig, PlayerState, Card
from .base import BaseGameEngine
from .deck import Deck


class LeducPoker(BaseGameEngine):
    ANTE = 1
    ROUND1_BET = 2
    ROUND2_BET = 4
    MAX_RAISES_PER_ROUND = 2

    def __init__(self) -> None:
        config = GameConfig(
            game_type="leduc",
            num_players=2,
            stack_size=13,
            ante=self.ANTE,
            bet_sizes=[1.0],
        )
        super().__init__(config)
        self._deck = self._create_leduc_deck()

    def _create_leduc_deck(self) -> Deck:
        cards = tuple(Card(rank, suit) for suit in range(2) for rank in range(1, 4))
        return Deck(cards=cards)

    def get_initial_state(self) -> GameState:
        shuffled = self._deck.shuffle_remaining()
        cards = (shuffled[0], shuffled[1])
        return self._create_state(cards, None, ())

    def get_initial_state_with_cards(
        self, private_cards: tuple[Card, Card], board_card: Card | None = None
    ) -> GameState:
        return self._create_state(private_cards, board_card, ())

    def _create_state(
        self,
        private_cards: tuple[Card, Card],
        board_card: Card | None,
        history: tuple[Action, ...],
    ) -> GameState:
        street = 0 if board_card is None else 1
        bet_size = self.ROUND1_BET if street == 0 else self.ROUND2_BET

        players = [
            PlayerState(stack=self.config.stack_size - self.ANTE, bet=self.ANTE),
            PlayerState(stack=self.config.stack_size - self.ANTE, bet=self.ANTE),
        ]
        pot = 2 * self.ANTE
        bets = [self.ANTE, self.ANTE]
        round_bets = [0, 0]
        num_raises = 0
        current_street_start = 0

        for i, action in enumerate(history):
            if action.type == ActionType.FOLD:
                acting_player = i % 2
                players[acting_player].folded = True
                break

            if action.type == ActionType.CHECK:
                continue

            if action.type == ActionType.CALL:
                acting_player = i % 2
                call_amount = max(bets) - bets[acting_player]
                bets[acting_player] += call_amount
                players[acting_player].stack -= call_amount
                players[acting_player].bet += call_amount
                pot += call_amount
                round_bets[acting_player] += call_amount

                if self._is_round_complete(history[current_street_start : i + 1]):
                    round_bets = [0, 0]
                    num_raises = 0
                    current_street_start = i + 1

            if action.type == ActionType.BET or action.type == ActionType.RAISE:
                acting_player = i % 2
                amount = action.amount
                call_amount = max(bets) - bets[acting_player]
                total = call_amount + amount
                bets[acting_player] += total
                players[acting_player].stack -= total
                players[acting_player].bet += total
                pot += total
                round_bets[acting_player] += total
                num_raises += 1

        round_history = history[current_street_start:]
        current_player = self._get_current_player(round_history, street)

        dealt_cards = set(private_cards)
        if board_card:
            dealt_cards.add(board_card)

        is_terminal, payoffs = self._check_terminal(
            private_cards, board_card, history, pot, bets, street
        )

        board_cards = (board_card,) if board_card else ()

        return GameState(
            config=self.config,
            current_player=current_player,
            players=players,
            pot=pot,
            history=history,
            private_cards=((private_cards[0],), (private_cards[1],)),
            board_cards=board_cards,
            deck_dealt=frozenset(dealt_cards),
            street=street,
            is_terminal=is_terminal,
            payoffs=payoffs,
            extra={
                "bets": tuple(bets),
                "round_bets": tuple(round_bets),
                "num_raises": num_raises,
                "bet_size": bet_size,
            },
        )

    def _get_current_player(self, round_history: tuple[Action, ...], street: int) -> int:
        if not round_history:
            return 0
        return len(round_history) % 2

    def _is_round_complete(self, round_history: tuple[Action, ...]) -> bool:
        if len(round_history) < 2:
            return False

        last = round_history[-1]
        second_last = round_history[-2]

        if last.type == ActionType.CHECK and second_last.type == ActionType.CHECK:
            return True

        if last.type == ActionType.CALL:
            return True

        return False

    def _check_terminal(
        self,
        private_cards: tuple[Card, Card],
        board_card: Card | None,
        history: tuple[Action, ...],
        pot: int,
        bets: list[int],
        street: int,
    ) -> tuple[bool, dict[int, float]]:
        if not history:
            return False, {}

        round1_actions, round2_actions = self._split_history_by_round(history)

        for i, action in enumerate(round1_actions):
            if action.type == ActionType.FOLD:
                folder = i % 2
                winner = 1 - folder
                payoffs = {0: 0.0, 1: 0.0}
                payoffs[winner] = float(pot - bets[winner])
                payoffs[folder] = float(-bets[folder])
                return True, payoffs

        for i, action in enumerate(round2_actions):
            if action.type == ActionType.FOLD:
                folder = i % 2
                winner = 1 - folder
                payoffs = {0: 0.0, 1: 0.0}
                payoffs[winner] = float(pot - bets[winner])
                payoffs[folder] = float(-bets[folder])
                return True, payoffs

        if street == 0 and self._is_round_complete(round1_actions):
            return False, {}

        if street == 1 and self._is_round_complete(round2_actions):
            return True, self._showdown_payoffs(private_cards, board_card, pot, bets)

        return False, {}

    def _split_history_by_round(
        self, history: tuple[Action, ...]
    ) -> tuple[tuple[Action, ...], tuple[Action, ...]]:
        round1: list[Action] = []
        round2: list[Action] = []
        in_round2 = False

        for i, action in enumerate(history):
            if not in_round2:
                round1.append(action)
                if self._is_round_complete(tuple(round1)):
                    in_round2 = True
            else:
                round2.append(action)

        return tuple(round1), tuple(round2)

    def _showdown_payoffs(
        self,
        private_cards: tuple[Card, Card],
        board_card: Card | None,
        pot: int,
        bets: list[int],
    ) -> dict[int, float]:
        winner = self._determine_winner(private_cards, board_card)
        payoffs = {0: 0.0, 1: 0.0}
        if winner == -1:
            payoffs[0] = 0.0
            payoffs[1] = 0.0
        else:
            payoffs[winner] = float(pot - bets[winner])
            payoffs[1 - winner] = float(-bets[1 - winner])
        return payoffs

    def _determine_winner(
        self, private_cards: tuple[Card, Card], board_card: Card | None
    ) -> int:
        if board_card is None:
            if private_cards[0].rank > private_cards[1].rank:
                return 0
            elif private_cards[0].rank < private_cards[1].rank:
                return 1
            return -1

        p0_pair = private_cards[0].rank == board_card.rank
        p1_pair = private_cards[1].rank == board_card.rank

        if p0_pair and not p1_pair:
            return 0
        if p1_pair and not p0_pair:
            return 1

        if private_cards[0].rank > private_cards[1].rank:
            return 0
        elif private_cards[0].rank < private_cards[1].rank:
            return 1
        return -1

    def get_legal_actions(self, state: GameState) -> list[Action]:
        if state.is_terminal:
            return []

        round1_actions, round2_actions = self._split_history_by_round(state.history)
        current_round_actions = round2_actions if state.street == 1 else round1_actions
        bet_size = state.extra.get("bet_size", self.ROUND1_BET)

        has_bet = any(
            a.type in (ActionType.BET, ActionType.RAISE) for a in current_round_actions
        )
        num_raises = sum(
            1 for a in current_round_actions if a.type in (ActionType.BET, ActionType.RAISE)
        )

        if not has_bet:
            return [Action.check(), Action.bet(bet_size)]

        if num_raises >= self.MAX_RAISES_PER_ROUND:
            return [Action.fold(), Action.call()]

        return [Action.fold(), Action.call(), Action.raise_to(bet_size)]

    def apply_action(self, state: GameState, action: Action) -> GameState:
        private_cards = (state.private_cards[0][0], state.private_cards[1][0])
        new_history = state.history + (action,)

        round1_actions, _ = self._split_history_by_round(new_history)
        round1_complete = self._is_round_complete(round1_actions)

        board_card = state.board_cards[0] if state.board_cards else None

        if round1_complete and board_card is None:
            dealt = set(private_cards)
            remaining = [c for c in self._deck.cards if c not in dealt]
            import random

            board_card = random.choice(remaining)

        return self._create_state(private_cards, board_card, new_history)

    def apply_action_with_board(
        self, state: GameState, action: Action, board_card: Card | None
    ) -> GameState:
        private_cards = (state.private_cards[0][0], state.private_cards[1][0])
        new_history = state.history + (action,)

        round1_actions, _ = self._split_history_by_round(new_history)
        round1_complete = self._is_round_complete(round1_actions)

        current_board = state.board_cards[0] if state.board_cards else None

        if round1_complete and current_board is None:
            current_board = board_card

        return self._create_state(private_cards, current_board, new_history)

    def get_info_set_key(self, state: GameState, player: int) -> str:
        card = state.private_cards[player][0]
        board = state.board_cards[0] if state.board_cards else None

        card_str = self._card_to_str(card)
        board_str = self._card_to_str(board) if board else ""
        history_str = self._history_to_string(state.history)

        if board_str:
            return f"{card_str}|{board_str}:{history_str}"
        return f"{card_str}:{history_str}"

    def _card_to_str(self, card: Card) -> str:
        rank_names = {1: "J", 2: "Q", 3: "K"}
        return rank_names.get(card.rank, str(card.rank))

    def _enumerate_deals(self) -> Iterator[tuple[GameState, float]]:
        cards = list(self._deck.cards)
        for p0_card, p1_card in itertools.permutations(cards, 2):
            state = self._create_state((p0_card, p1_card), None, ())
            prob = 1.0 / 30.0
            yield state, prob

    def iter_initial_states_with_board(
        self,
    ) -> Iterator[tuple[GameState, Card | None, float]]:
        cards = list(self._deck.cards)
        for p0_card, p1_card in itertools.permutations(cards, 2):
            remaining = [c for c in cards if c != p0_card and c != p1_card]
            for board_card in remaining:
                state = self._create_state((p0_card, p1_card), None, ())
                prob = 1.0 / (30.0 * 4.0)
                yield state, board_card, prob
