"""Protocol definitions for GTO framework extensibility."""

from typing import Protocol, runtime_checkable, Any

from .types import Action, GameState, GameConfig


@runtime_checkable
class GameEngine(Protocol):
    @property
    def num_players(self) -> int:
        ...

    @property
    def config(self) -> GameConfig:
        ...

    def get_initial_state(self) -> GameState:
        ...

    def get_legal_actions(self, state: GameState) -> list[Action]:
        ...

    def apply_action(self, state: GameState, action: Action) -> GameState:
        ...

    def is_terminal(self, state: GameState) -> bool:
        ...

    def get_payoffs(self, state: GameState) -> dict[int, float]:
        ...

    def get_info_set_key(self, state: GameState, player: int) -> str:
        ...


@runtime_checkable
class InfoSetStore(Protocol):
    def get_or_create(self, key: str, actions: list[Action]) -> Any:
        ...

    def update_regrets(self, key: str, regrets: dict[Action, float]) -> None:
        ...

    def update_strategy_sum(self, key: str, strategy: dict[Action, float], weight: float) -> None:
        ...

    def get_current_strategy(self, key: str, actions: list[Action]) -> dict[Action, float]:
        ...

    def get_average_strategy(self, key: str) -> dict[Action, float]:
        ...

    def keys(self) -> list[str]:
        ...

    def to_dict(self) -> dict[str, Any]:
        ...

    def from_dict(self, data: dict[str, Any]) -> None:
        ...


@runtime_checkable
class PersistenceAdapter(Protocol):
    def save(self, data: dict[str, Any], path: str) -> None:
        ...

    def load(self, path: str) -> dict[str, Any]:
        ...


@runtime_checkable
class StateAbstractor(Protocol):
    def abstract(self, info_key: str) -> str:
        ...


@runtime_checkable
class SamplingStrategy(Protocol):
    def should_sample(self, state: GameState) -> bool:
        ...

    def sample_action(self, actions: list[Action], probs: dict[Action, float]) -> Action:
        ...
