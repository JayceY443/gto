"""Base game engine with common functionality."""

from abc import ABC, abstractmethod
from typing import Iterator
import itertools

from gto.core.types import Action, GameState, GameConfig, Card


class BaseGameEngine(ABC):
    def __init__(self, config: GameConfig):
        self._config = config

    @property
    def num_players(self) -> int:
        return self._config.num_players

    @property
    def config(self) -> GameConfig:
        return self._config

    @abstractmethod
    def get_initial_state(self) -> GameState:
        ...

    @abstractmethod
    def get_legal_actions(self, state: GameState) -> list[Action]:
        ...

    @abstractmethod
    def apply_action(self, state: GameState, action: Action) -> GameState:
        ...

    def is_terminal(self, state: GameState) -> bool:
        return state.is_terminal

    def get_payoffs(self, state: GameState) -> dict[int, float]:
        return state.payoffs

    @abstractmethod
    def get_info_set_key(self, state: GameState, player: int) -> str:
        ...

    def iter_initial_states(self) -> Iterator[tuple[GameState, float]]:
        """Iterate over all possible initial states with their probabilities."""
        for state, prob in self._enumerate_deals():
            yield state, prob

    @abstractmethod
    def _enumerate_deals(self) -> Iterator[tuple[GameState, float]]:
        ...

    def _history_to_string(self, history: tuple[Action, ...]) -> str:
        return "".join(a.to_key()[0] for a in history)
