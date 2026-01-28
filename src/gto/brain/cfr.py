"""Counterfactual Regret Minimization (CFR) implementation."""

from math import prod
from typing import Callable, Any

from gto.core.types import Action, GameState, Card
from gto.core.protocols import GameEngine, InfoSetStore


class CFRSolver:
    def __init__(self, engine: GameEngine, store: InfoSetStore):
        self.engine = engine
        self.store = store
        self._iteration = 0

    @property
    def iteration(self) -> int:
        return self._iteration

    def cfr(
        self,
        state: GameState,
        reach_probs: dict[int, float],
        chance_outcomes: list[tuple[Card, float]] | None = None,
    ) -> dict[int, float]:
        """
        Core CFR recursive function with chance node support.

        Args:
            state: Current game state
            reach_probs: Reach probabilities for each player
            chance_outcomes: For Leduc-style games, possible board cards with probs

        Returns:
            Counterfactual values for each player
        """
        if self.engine.is_terminal(state):
            return self.engine.get_payoffs(state)

        if self._is_chance_node(state):
            return self._handle_chance_node(state, reach_probs)

        current_player = state.current_player
        info_key = self.engine.get_info_set_key(state, current_player)
        actions = self.engine.get_legal_actions(state)

        strategy = self.store.get_current_strategy(info_key, actions)

        action_values: dict[Action, float] = {}
        node_value: dict[int, float] = {p: 0.0 for p in range(self.engine.num_players)}

        for action in actions:
            new_state = self._apply_action_for_cfr(state, action)
            new_reach = dict(reach_probs)
            new_reach[current_player] *= strategy[action]

            action_cfv = self.cfr(new_state, new_reach)
            action_values[action] = action_cfv[current_player]

            for p, v in action_cfv.items():
                node_value[p] += strategy[action] * v

        cf_reach = prod(reach_probs[p] for p in reach_probs if p != current_player)

        regrets = {action: cf_reach * (action_values[action] - node_value[current_player]) for action in actions}
        self.store.update_regrets(info_key, regrets)

        self.store.update_strategy_sum(info_key, strategy, reach_probs[current_player])

        return node_value

    def _is_chance_node(self, state: GameState) -> bool:
        """Check if we need to deal community cards (Leduc-style games)."""
        if state.config.game_type != "leduc":
            return False

        if state.street == 0 and not state.board_cards:
            round1_complete = self._check_round_complete(state)
            return round1_complete

        return False

    def _check_round_complete(self, state: GameState) -> bool:
        """Check if the current betting round is complete."""
        history = state.history
        if len(history) < 2:
            return False

        from gto.core.types import ActionType

        last = history[-1]
        second_last = history[-2]

        if last.type == ActionType.CHECK and second_last.type == ActionType.CHECK:
            return True
        if last.type == ActionType.CALL:
            return True

        return False

    def _handle_chance_node(self, state: GameState, reach_probs: dict[int, float]) -> dict[int, float]:
        """Handle chance node by enumerating all possible outcomes."""
        node_value: dict[int, float] = {p: 0.0 for p in range(self.engine.num_players)}

        dealt_cards = set()
        for cards in state.private_cards:
            dealt_cards.update(cards)

        if hasattr(self.engine, "_deck"):
            remaining = [c for c in self.engine._deck.cards if c not in dealt_cards]
        else:
            return node_value

        if not remaining:
            return node_value

        prob_per_card = 1.0 / len(remaining)

        for board_card in remaining:
            if hasattr(self.engine, "apply_action_with_board"):
                from gto.core.types import Action, ActionType

                dummy_action = Action(ActionType.CHECK)
                new_state = self._create_state_with_board(state, board_card)
            else:
                continue

            outcome_value = self.cfr(new_state, reach_probs)

            for p, v in outcome_value.items():
                node_value[p] += prob_per_card * v

        return node_value

    def _create_state_with_board(self, state: GameState, board_card: Card) -> GameState:
        """Create a new state with the given board card."""
        from gto.physics.leduc import LeducPoker

        if isinstance(self.engine, LeducPoker):
            private_cards = (state.private_cards[0][0], state.private_cards[1][0])
            return self.engine._create_state(private_cards, board_card, state.history)

        return state

    def _apply_action_for_cfr(self, state: GameState, action: Action) -> GameState:
        """Apply action, handling chance nodes for Leduc-style games."""
        if state.config.game_type == "leduc" and hasattr(self.engine, "apply_action_with_board"):
            return self.engine.apply_action_with_board(state, action, None)
        return self.engine.apply_action(state, action)

    def train_iteration(self) -> None:
        """Run one iteration of CFR over all possible deals."""
        for state, deal_prob in self.engine.iter_initial_states():
            reach_probs = {p: deal_prob for p in range(self.engine.num_players)}
            self.cfr(state, reach_probs)

        self._iteration += 1

    def get_strategy(self, info_key: str) -> dict[Action, float]:
        return self.store.get_average_strategy(info_key)


class MCCFRSolver(CFRSolver):
    """Monte Carlo CFR variant for larger games."""

    def __init__(
        self,
        engine: GameEngine,
        store: InfoSetStore,
        sample_fn: Callable[[list[Action], dict[Action, float]], Action] | None = None,
    ):
        super().__init__(engine, store)
        self._sample_fn = sample_fn or self._default_sample

    def _default_sample(self, actions: list[Action], probs: dict[Action, float]) -> Action:
        import random

        return random.choices(actions, weights=[probs[a] for a in actions])[0]

    def external_sampling_cfr(
        self,
        state: GameState,
        traverser: int,
    ) -> float:
        """
        External sampling MCCFR.

        Args:
            state: Current game state
            traverser: The player we're computing values for

        Returns:
            Counterfactual value for the traverser
        """
        if self.engine.is_terminal(state):
            return self.engine.get_payoffs(state)[traverser]

        current_player = state.current_player
        info_key = self.engine.get_info_set_key(state, current_player)
        actions = self.engine.get_legal_actions(state)

        strategy = self.store.get_current_strategy(info_key, actions)

        if current_player == traverser:
            action_values: dict[Action, float] = {}
            node_value = 0.0

            for action in actions:
                new_state = self.engine.apply_action(state, action)
                action_values[action] = self.external_sampling_cfr(new_state, traverser)
                node_value += strategy[action] * action_values[action]

            regrets = {action: action_values[action] - node_value for action in actions}
            self.store.update_regrets(info_key, regrets)
            self.store.update_strategy_sum(info_key, strategy, 1.0)

            return node_value
        else:
            sampled_action = self._sample_fn(actions, strategy)
            new_state = self.engine.apply_action(state, sampled_action)
            return self.external_sampling_cfr(new_state, traverser)

    def train_iteration(self) -> None:
        """Run one iteration of MCCFR with external sampling."""
        for traverser in range(self.engine.num_players):
            initial_state = self.engine.get_initial_state()
            self.external_sampling_cfr(initial_state, traverser)

        self._iteration += 1
