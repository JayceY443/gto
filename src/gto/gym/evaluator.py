"""Strategy evaluation and exploitability calculation.

This module provides tools for evaluating poker strategies:
- Exploitability: Measures how much an opponent can gain by deviating from the strategy
- Game Value: Expected payoff under the current strategy profile
- Best Response: Optimal counter-strategy against a fixed opponent strategy
"""

from collections import defaultdict
from typing import Iterator, Callable

from gto.core.types import Action, GameState, Card
from gto.core.protocols import GameEngine, InfoSetStore


class Evaluator:
    """Evaluates poker strategies by computing exploitability and game value.

    The evaluator supports both simple games (Kuhn Poker) and games with
    community cards (Leduc Poker) through a unified interface.
    """

    def __init__(self, engine: GameEngine, store: InfoSetStore):
        self.engine = engine
        self.store = store
        self._num_players = engine.num_players

    def compute_exploitability(self) -> float:
        """Compute the exploitability of the average strategy.

        Exploitability measures the maximum gain an opponent can achieve by
        playing a best response against the current strategy. For a Nash
        equilibrium, exploitability equals zero.

        Returns:
            Sum of (best_response_value - equilibrium_value) for each player.
            A non-negative value; lower is better.
        """
        game_value = self.compute_game_value()
        total = 0.0

        for player in range(self._num_players):
            br_value = self.compute_best_response_value(player)
            total += br_value - game_value[player]

        return total

    def compute_game_value(self) -> dict[int, float]:
        """Compute expected payoff for each player under the current strategy.

        Returns:
            Dictionary mapping player_id to expected value.
        """
        values = {p: 0.0 for p in range(self._num_players)}

        for state, board, prob in self._enumerate_game_states():
            state_values = self._traverse_for_expected_value(state, board, prob)
            for p, v in state_values.items():
                values[p] += v

        return values

    def compute_best_response_value(self, br_player: int) -> float:
        """Compute expected value when a player plays optimally at info set level.

        This uses a two-pass algorithm:
        1. Accumulate counterfactual values for each action at each info set
        2. Evaluate using the best action at each info set

        Args:
            br_player: The player computing the best response.

        Returns:
            Expected value for br_player when playing best response.
        """
        action_values = self._accumulate_action_values(br_player)
        br_strategy = self._derive_best_response_strategy(action_values)
        return self._evaluate_with_strategy(br_player, br_strategy)

    def _enumerate_game_states(self) -> Iterator[tuple[GameState, Card | None, float]]:
        """Enumerate all possible initial game states with probabilities.

        For games with community cards (Leduc), this includes all possible
        board card assignments. For simpler games (Kuhn), board is None.

        Yields:
            Tuples of (initial_state, predetermined_board_card, probability).
        """
        if self._has_community_cards():
            yield from self.engine.iter_initial_states_with_board()
        else:
            for state, prob in self.engine.iter_initial_states():
                yield state, None, prob

    def _has_community_cards(self) -> bool:
        """Check if the game has community cards (like Leduc)."""
        return (
            self.engine.config.game_type == "leduc"
            and hasattr(self.engine, "iter_initial_states_with_board")
        )

    def _get_strategy(self, info_key: str, actions: list[Action]) -> dict[Action, float]:
        """Get strategy for an info set, falling back to uniform if not found."""
        try:
            return self.store.get_average_strategy(info_key)
        except KeyError:
            n = len(actions)
            return {action: 1.0 / n for action in actions} if n > 0 else {}

    def _apply_action(
        self, state: GameState, action: Action, board: Card | None
    ) -> GameState:
        """Apply an action, using predetermined board card if applicable."""
        if self._has_community_cards():
            return self.engine.apply_action_with_board(state, action, board)
        return self.engine.apply_action(state, action)

    def _traverse_for_expected_value(
        self, state: GameState, board: Card | None, reach_prob: float
    ) -> dict[int, float]:
        """Traverse game tree computing expected values under current strategy."""
        if self.engine.is_terminal(state):
            payoffs = self.engine.get_payoffs(state)
            return {p: reach_prob * v for p, v in payoffs.items()}

        player = state.current_player
        actions = self.engine.get_legal_actions(state)
        info_key = self.engine.get_info_set_key(state, player)
        strategy = self._get_strategy(info_key, actions)

        values = {p: 0.0 for p in range(self._num_players)}

        for action in actions:
            prob = strategy.get(action, 0.0)
            if prob > 0:
                next_state = self._apply_action(state, action, board)
                action_values = self._traverse_for_expected_value(
                    next_state, board, reach_prob * prob
                )
                for p, v in action_values.items():
                    values[p] += v

        return values

    def _accumulate_action_values(
        self, br_player: int
    ) -> dict[str, dict[str, float]]:
        """First pass: accumulate CFV for each action at each BR player info set."""
        action_cfv: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))

        def compute_continuation_value(
            state: GameState, board: Card | None, opp_reach: float
        ) -> float:
            """Compute value assuming both players follow their average strategy."""
            if self.engine.is_terminal(state):
                return opp_reach * self.engine.get_payoffs(state)[br_player]

            player = state.current_player
            actions = self.engine.get_legal_actions(state)
            info_key = self.engine.get_info_set_key(state, player)
            strategy = self._get_strategy(info_key, actions)

            total = 0.0
            for action in actions:
                prob = strategy.get(action, 0.0)
                if prob > 0:
                    next_state = self._apply_action(state, action, board)
                    if player == br_player:
                        total += prob * compute_continuation_value(next_state, board, opp_reach)
                    else:
                        total += compute_continuation_value(next_state, board, opp_reach * prob)
            return total

        def traverse(state: GameState, board: Card | None, opp_reach: float) -> None:
            """Traverse tree, accumulating action values for BR player."""
            if self.engine.is_terminal(state):
                return

            player = state.current_player
            actions = self.engine.get_legal_actions(state)
            info_key = self.engine.get_info_set_key(state, player)

            if player == br_player:
                for action in actions:
                    next_state = self._apply_action(state, action, board)
                    cfv = compute_continuation_value(next_state, board, opp_reach)
                    action_cfv[info_key][action.to_key()] += cfv
                    traverse(next_state, board, opp_reach)
            else:
                strategy = self._get_strategy(info_key, actions)
                for action in actions:
                    prob = strategy.get(action, 0.0)
                    if prob > 0:
                        next_state = self._apply_action(state, action, board)
                        traverse(next_state, board, opp_reach * prob)

        for state, board, deal_prob in self._enumerate_game_states():
            traverse(state, board, deal_prob)

        return dict(action_cfv)

    def _derive_best_response_strategy(
        self, action_values: dict[str, dict[str, float]]
    ) -> dict[str, str]:
        """Derive best response strategy by selecting max-value action per info set."""
        br_strategy: dict[str, str] = {}

        for info_key, values in action_values.items():
            if values:
                br_strategy[info_key] = max(values.keys(), key=lambda a: values[a])

        return br_strategy

    def _evaluate_with_strategy(
        self, br_player: int, br_strategy: dict[str, str]
    ) -> float:
        """Second pass: compute expected value using the BR strategy."""

        def traverse(state: GameState, board: Card | None, opp_reach: float) -> float:
            if self.engine.is_terminal(state):
                return opp_reach * self.engine.get_payoffs(state)[br_player]

            player = state.current_player
            actions = self.engine.get_legal_actions(state)
            info_key = self.engine.get_info_set_key(state, player)

            if player == br_player:
                best_action_key = br_strategy.get(info_key)
                if best_action_key:
                    for action in actions:
                        if action.to_key() == best_action_key:
                            next_state = self._apply_action(state, action, board)
                            return traverse(next_state, board, opp_reach)
                if actions:
                    next_state = self._apply_action(state, actions[0], board)
                    return traverse(next_state, board, opp_reach)
                return 0.0
            else:
                strategy = self._get_strategy(info_key, actions)
                total = 0.0
                for action in actions:
                    prob = strategy.get(action, 0.0)
                    if prob > 0:
                        next_state = self._apply_action(state, action, board)
                        total += traverse(next_state, board, opp_reach * prob)
                return total

        total_value = 0.0
        for state, board, deal_prob in self._enumerate_game_states():
            total_value += traverse(state, board, deal_prob)

        return total_value

    def get_game_value(self) -> dict[int, float]:
        """Alias for compute_game_value for backward compatibility."""
        return self.compute_game_value()

    def print_strategy(self) -> None:
        """Print the average strategy for all information sets."""
        for info_key in sorted(self.store.keys()):
            strategy = self.store.get_average_strategy(info_key)
            print(f"{info_key}:")
            for action, prob in sorted(strategy.items(), key=lambda x: str(x[0])):
                print(f"  {action}: {prob:.4f}")
