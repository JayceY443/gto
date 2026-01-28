"""Opponent style models for simulation and exploitation training."""

from enum import Enum
from typing import Any
import random

from gto.core.types import Action, ActionType, GameState
from gto.core.protocols import InfoSetStore


class OpponentStyle(Enum):
    LAG = "loose_aggressive"
    TAG = "tight_aggressive"
    LP = "loose_passive"
    TP = "tight_passive"
    GTO = "gto"


class StyleConfig:
    CONFIGS: dict[OpponentStyle, dict[str, float]] = {
        OpponentStyle.LAG: {
            "vpip": 0.8,
            "pfr": 0.6,
            "aggression": 0.7,
            "bluff_frequency": 0.4,
        },
        OpponentStyle.TAG: {
            "vpip": 0.3,
            "pfr": 0.25,
            "aggression": 0.8,
            "bluff_frequency": 0.2,
        },
        OpponentStyle.LP: {
            "vpip": 0.7,
            "pfr": 0.15,
            "aggression": 0.2,
            "bluff_frequency": 0.1,
        },
        OpponentStyle.TP: {
            "vpip": 0.2,
            "pfr": 0.1,
            "aggression": 0.3,
            "bluff_frequency": 0.05,
        },
    }

    @classmethod
    def get(cls, style: OpponentStyle) -> dict[str, float]:
        return cls.CONFIGS.get(style, {})


class StyledOpponent:
    def __init__(
        self,
        style: OpponentStyle,
        base_store: InfoSetStore | None = None,
        noise: float = 0.1,
    ):
        self.style = style
        self.base_store = base_store
        self.noise = noise
        self.config = StyleConfig.get(style)

    def get_action(self, state: GameState, actions: list[Action], info_key: str) -> Action:
        if self.style == OpponentStyle.GTO and self.base_store:
            return self._gto_action(actions, info_key)

        probs = self._style_adjusted_probs(state, actions, info_key)
        return self._sample_action(actions, probs)

    def get_action_distribution(self, state: GameState, actions: list[Action], info_key: str) -> dict[Action, float]:
        if self.style == OpponentStyle.GTO and self.base_store:
            try:
                return self.base_store.get_average_strategy(info_key)
            except KeyError:
                pass

        return self._style_adjusted_probs(state, actions, info_key)

    def _gto_action(self, actions: list[Action], info_key: str) -> Action:
        try:
            strategy = self.base_store.get_average_strategy(info_key)
            probs = [strategy.get(a, 0.0) for a in actions]
        except KeyError:
            probs = [1.0 / len(actions)] * len(actions)

        return self._sample_action(actions, dict(zip(actions, probs)))

    def _style_adjusted_probs(
        self, state: GameState, actions: list[Action], info_key: str
    ) -> dict[Action, float]:
        base_probs = self._get_base_probs(actions, info_key)
        adjusted = dict(base_probs)

        aggression = self.config.get("aggression", 0.5)
        bluff_freq = self.config.get("bluff_frequency", 0.2)

        card_rank = self._extract_card_rank(info_key)
        is_strong = card_rank == 3
        is_weak = card_rank == 1

        has_bet = any(a.type == ActionType.BET for a in actions)
        has_check = any(a.type == ActionType.CHECK for a in actions)
        has_call = any(a.type == ActionType.CALL for a in actions)
        has_fold = any(a.type == ActionType.FOLD for a in actions)

        if has_bet and has_check:
            bet_action = next(a for a in actions if a.type == ActionType.BET)
            check_action = next(a for a in actions if a.type == ActionType.CHECK)

            if is_strong:
                adjusted[bet_action] = 0.5 + 0.5 * aggression
                adjusted[check_action] = 1.0 - adjusted[bet_action]
            elif is_weak:
                adjusted[bet_action] = bluff_freq * aggression
                adjusted[check_action] = 1.0 - adjusted[bet_action]
            else:
                adjusted[bet_action] = 0.3 * aggression
                adjusted[check_action] = 1.0 - adjusted[bet_action]

        if has_call and has_fold:
            call_action = next(a for a in actions if a.type == ActionType.CALL)
            fold_action = next(a for a in actions if a.type == ActionType.FOLD)

            if is_strong:
                adjusted[call_action] = 0.95
                adjusted[fold_action] = 0.05
            elif is_weak:
                call_prob = 0.2 + 0.3 * (1 - aggression)
                adjusted[call_action] = call_prob
                adjusted[fold_action] = 1.0 - call_prob
            else:
                adjusted[call_action] = 0.6
                adjusted[fold_action] = 0.4

        adjusted = self._add_noise(adjusted)
        return self._normalize(adjusted)

    def _get_base_probs(self, actions: list[Action], info_key: str) -> dict[Action, float]:
        if self.base_store:
            try:
                return self.base_store.get_average_strategy(info_key)
            except KeyError:
                pass

        n = len(actions)
        return {a: 1.0 / n for a in actions}

    def _extract_card_rank(self, info_key: str) -> int:
        parts = info_key.split(":")
        if parts:
            card_str = parts[0]
            if card_str == "J" or "Card(1" in card_str:
                return 1
            elif card_str == "Q" or "Card(2" in card_str:
                return 2
            elif card_str == "K" or "Card(3" in card_str:
                return 3
        return 2

    def _add_noise(self, probs: dict[Action, float]) -> dict[Action, float]:
        noisy = {}
        for action, prob in probs.items():
            noise = random.gauss(0, self.noise)
            noisy[action] = max(0.001, prob + noise)
        return noisy

    def _normalize(self, probs: dict[Action, float]) -> dict[Action, float]:
        total = sum(probs.values())
        if total > 0:
            return {a: p / total for a, p in probs.items()}
        n = len(probs)
        return {a: 1.0 / n for a in probs}

    def _sample_action(self, actions: list[Action], probs: dict[Action, float]) -> Action:
        rand = random.random()
        cumulative = 0.0
        for action in actions:
            cumulative += probs.get(action, 0.0)
            if rand < cumulative:
                return action
        return actions[-1]


class OpponentPool:
    def __init__(self, base_store: InfoSetStore | None = None):
        self.opponents: dict[str, StyledOpponent] = {}
        self.base_store = base_store

        for style in OpponentStyle:
            if style != OpponentStyle.GTO or base_store:
                self.opponents[style.value] = StyledOpponent(style, base_store)

    def get_opponent(self, style: OpponentStyle | str) -> StyledOpponent:
        if isinstance(style, OpponentStyle):
            style = style.value

        if style not in self.opponents:
            raise ValueError(f"Unknown opponent style: {style}")

        return self.opponents[style]

    def get_random_opponent(self) -> StyledOpponent:
        return random.choice(list(self.opponents.values()))
