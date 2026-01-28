"""Core type definitions for GTO framework."""

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any


class ActionType(Enum):
    FOLD = auto()
    CHECK = auto()
    CALL = auto()
    BET = auto()
    RAISE = auto()


@dataclass(frozen=True)
class Card:
    rank: int
    suit: int = 0

    def __str__(self) -> str:
        rank_names = {1: "J", 2: "Q", 3: "K"}
        if self.rank in rank_names:
            return rank_names[self.rank]
        return str(self.rank)

    def __repr__(self) -> str:
        return f"Card({self.rank}, {self.suit})"


@dataclass(frozen=True)
class Action:
    type: ActionType
    amount: int = 0

    def __str__(self) -> str:
        if self.type == ActionType.BET or self.type == ActionType.RAISE:
            return f"{self.type.name}({self.amount})"
        return self.type.name

    def __repr__(self) -> str:
        return f"Action({self.type.name}, {self.amount})"

    def to_key(self) -> str:
        if self.type in (ActionType.BET, ActionType.RAISE):
            return f"{self.type.name.lower()}_{self.amount}"
        return self.type.name.lower()

    @classmethod
    def fold(cls) -> "Action":
        return cls(ActionType.FOLD)

    @classmethod
    def check(cls) -> "Action":
        return cls(ActionType.CHECK)

    @classmethod
    def call(cls) -> "Action":
        return cls(ActionType.CALL)

    @classmethod
    def bet(cls, amount: int) -> "Action":
        return cls(ActionType.BET, amount)

    @classmethod
    def raise_to(cls, amount: int) -> "Action":
        return cls(ActionType.RAISE, amount)


@dataclass
class PlayerState:
    stack: int
    bet: int = 0
    folded: bool = False
    all_in: bool = False


@dataclass
class GameConfig:
    game_type: str
    num_players: int
    stack_size: int
    ante: int = 0
    small_blind: int = 0
    big_blind: int = 0
    bet_sizes: list[float] = field(default_factory=lambda: [1.0])

    def __post_init__(self) -> None:
        if not self.bet_sizes:
            self.bet_sizes = [1.0]


@dataclass
class GameState:
    config: GameConfig
    current_player: int
    players: list[PlayerState]
    pot: int
    history: tuple[Action, ...] = field(default_factory=tuple)
    private_cards: tuple[tuple[Card, ...], ...] = field(default_factory=tuple)
    board_cards: tuple[Card, ...] = field(default_factory=tuple)
    deck_dealt: frozenset[Card] = field(default_factory=frozenset)
    street: int = 0
    is_terminal: bool = False
    payoffs: dict[int, float] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    def copy(self, **changes: Any) -> "GameState":
        return GameState(
            config=changes.get("config", self.config),
            current_player=changes.get("current_player", self.current_player),
            players=changes.get("players", [PlayerState(p.stack, p.bet, p.folded, p.all_in) for p in self.players]),
            pot=changes.get("pot", self.pot),
            history=changes.get("history", self.history),
            private_cards=changes.get("private_cards", self.private_cards),
            board_cards=changes.get("board_cards", self.board_cards),
            deck_dealt=changes.get("deck_dealt", self.deck_dealt),
            street=changes.get("street", self.street),
            is_terminal=changes.get("is_terminal", self.is_terminal),
            payoffs=changes.get("payoffs", dict(self.payoffs)),
            extra=changes.get("extra", dict(self.extra)),
        )
