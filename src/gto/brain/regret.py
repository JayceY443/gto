"""Regret matching utilities for CFR algorithm."""

from gto.core.types import Action


def regret_matching(regret_sum: dict[Action, float]) -> dict[Action, float]:
    positive_regrets = {a: max(0.0, r) for a, r in regret_sum.items()}
    total = sum(positive_regrets.values())

    if total > 0:
        return {a: r / total for a, r in positive_regrets.items()}
    else:
        n = len(regret_sum)
        return {a: 1.0 / n for a in regret_sum}


def regret_matching_plus(regret_sum: dict[Action, float]) -> dict[Action, float]:
    """CFR+ variant: floor regrets at zero before matching."""
    floored = {a: max(0.0, r) for a, r in regret_sum.items()}
    return regret_matching(floored)
