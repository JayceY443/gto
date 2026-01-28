"""Deck management with immutable design for probability calculations."""

from dataclasses import dataclass, field
from typing import Iterator
import random

from gto.core.types import Card


@dataclass(frozen=True)
class Deck:
    cards: tuple[Card, ...]
    dealt: frozenset[Card] = field(default_factory=frozenset)

    @classmethod
    def kuhn_deck(cls) -> "Deck":
        return cls(cards=(Card(1), Card(2), Card(3)))

    @classmethod
    def standard_deck(cls) -> "Deck":
        cards = tuple(Card(rank, suit) for suit in range(4) for rank in range(2, 15))
        return cls(cards=cards)

    def remaining(self) -> tuple[Card, ...]:
        return tuple(c for c in self.cards if c not in self.dealt)

    def deal(self, n: int = 1) -> tuple[tuple[Card, ...], "Deck"]:
        remaining = self.remaining()
        if n > len(remaining):
            raise ValueError(f"Cannot deal {n} cards, only {len(remaining)} remaining")
        dealt_cards = tuple(remaining[:n])
        new_dealt = self.dealt | frozenset(dealt_cards)
        return dealt_cards, Deck(self.cards, new_dealt)

    def deal_specific(self, cards: tuple[Card, ...]) -> "Deck":
        for card in cards:
            if card not in self.cards:
                raise ValueError(f"Card {card} not in deck")
            if card in self.dealt:
                raise ValueError(f"Card {card} already dealt")
        return Deck(self.cards, self.dealt | frozenset(cards))

    def card_probability(self, card: Card) -> float:
        remaining = self.remaining()
        if card in remaining:
            return 1.0 / len(remaining)
        return 0.0

    def __len__(self) -> int:
        return len(self.remaining())

    def __iter__(self) -> Iterator[Card]:
        return iter(self.remaining())

    def shuffle_remaining(self) -> tuple[Card, ...]:
        remaining = list(self.remaining())
        random.shuffle(remaining)
        return tuple(remaining)
