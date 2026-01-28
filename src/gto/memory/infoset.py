"""Information set storage for CFR algorithm."""

from dataclasses import dataclass, field
from typing import Any

from gto.core.types import Action


@dataclass
class InfoSetData:
    actions: list[Action]
    regret_sum: dict[str, float] = field(default_factory=dict)
    strategy_sum: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for action in self.actions:
            key = action.to_key()
            if key not in self.regret_sum:
                self.regret_sum[key] = 0.0
            if key not in self.strategy_sum:
                self.strategy_sum[key] = 0.0


def regret_matching(regret_sum: dict[str, float]) -> dict[str, float]:
    positive_regrets = {a: max(0.0, r) for a, r in regret_sum.items()}
    total = sum(positive_regrets.values())

    if total > 0:
        return {a: r / total for a, r in positive_regrets.items()}
    else:
        n = len(regret_sum)
        return {a: 1.0 / n for a in regret_sum}


class InMemoryInfoSetStore:
    def __init__(self) -> None:
        self._data: dict[str, InfoSetData] = {}

    def get_or_create(self, key: str, actions: list[Action]) -> InfoSetData:
        if key not in self._data:
            self._data[key] = InfoSetData(actions=actions)
        return self._data[key]

    def update_regrets(self, key: str, regrets: dict[Action, float]) -> None:
        if key not in self._data:
            raise KeyError(f"InfoSet {key} not found")

        data = self._data[key]
        for action, regret in regrets.items():
            action_key = action.to_key()
            data.regret_sum[action_key] += regret

    def update_strategy_sum(self, key: str, strategy: dict[Action, float], weight: float) -> None:
        if key not in self._data:
            raise KeyError(f"InfoSet {key} not found")

        data = self._data[key]
        for action, prob in strategy.items():
            action_key = action.to_key()
            data.strategy_sum[action_key] += weight * prob

    def get_current_strategy(self, key: str, actions: list[Action]) -> dict[Action, float]:
        data = self.get_or_create(key, actions)
        probs = regret_matching(data.regret_sum)
        return {action: probs[action.to_key()] for action in actions}

    def get_average_strategy(self, key: str) -> dict[Action, float]:
        if key not in self._data:
            raise KeyError(f"InfoSet {key} not found")

        data = self._data[key]
        total = sum(data.strategy_sum.values())

        if total > 0:
            probs = {action.to_key(): data.strategy_sum[action.to_key()] / total for action in data.actions}
        else:
            n = len(data.actions)
            probs = {action.to_key(): 1.0 / n for action in data.actions}

        return {action: probs[action.to_key()] for action in data.actions}

    def keys(self) -> list[str]:
        return list(self._data.keys())

    def to_dict(self) -> dict[str, Any]:
        result = {}
        for key, data in self._data.items():
            result[key] = {
                "actions": [{"type": a.type.name, "amount": a.amount} for a in data.actions],
                "regret_sum": dict(data.regret_sum),
                "strategy_sum": dict(data.strategy_sum),
            }
        return result

    def from_dict(self, data: dict[str, Any]) -> None:
        from gto.core.types import ActionType

        self._data.clear()
        for key, info in data.items():
            actions = [Action(ActionType[a["type"]], a["amount"]) for a in info["actions"]]
            info_data = InfoSetData(actions=actions)
            info_data.regret_sum = dict(info["regret_sum"])
            info_data.strategy_sum = dict(info["strategy_sum"])
            self._data[key] = info_data

    def __len__(self) -> int:
        return len(self._data)

    def __contains__(self, key: str) -> bool:
        return key in self._data
