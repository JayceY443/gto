"""CLI script for interactive play against trained AI."""

import argparse
import random
import sys
import time
import threading

from gto.core.types import Action, GameState
from gto.core.protocols import GameEngine
from gto.physics.kuhn import KuhnPoker
from gto.physics.leduc import LeducPoker
from gto.memory.infoset import InMemoryInfoSetStore
from gto.memory.persistence import JsonAdapter, PickleAdapter
from gto.gym.evaluator import Evaluator


GAMES = {
    "kuhn": KuhnPoker,
    "leduc": LeducPoker,
}


class Spinner:
    def __init__(self, message: str = "AI thinking"):
        self.message = message
        self.frames = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
        self.running = False
        self.thread: threading.Thread | None = None

    def _spin(self) -> None:
        idx = 0
        while self.running:
            sys.stdout.write(f"\r{self.frames[idx]} {self.message}...")
            sys.stdout.flush()
            idx = (idx + 1) % len(self.frames)
            time.sleep(0.1)

    def start(self) -> None:
        self.running = True
        self.thread = threading.Thread(target=self._spin)
        self.thread.start()

    def stop(self) -> None:
        self.running = False
        if self.thread:
            self.thread.join()
        sys.stdout.write("\r" + " " * (len(self.message) + 10) + "\r")
        sys.stdout.flush()


class InteractiveSession:
    def __init__(self, engine: GameEngine, store: InMemoryInfoSetStore, human_player: int = 0):
        self.engine = engine
        self.store = store
        self.human_player = human_player
        self.evaluator = Evaluator(engine, store)
        self.game_name = engine.config.game_type.title()

    def play_hand(self) -> float:
        state = self.engine.get_initial_state()

        human_card = state.private_cards[self.human_player][0]
        ai_player = 1 - self.human_player

        print(f"\n{'='*40}")
        print(f"Your card: {human_card}")
        print(f"Pot: {state.pot}")

        last_street = state.street

        while not state.is_terminal:
            if state.street != last_street:
                if state.board_cards:
                    print(f"\n--- Board: {state.board_cards[0]} ---")
                last_street = state.street

            current = state.current_player
            actions = self.engine.get_legal_actions(state)

            if current == self.human_player:
                action = self._get_human_action(state, actions)
            else:
                action = self._get_ai_action(state, actions)
                print(f"AI: {action}")

            state = self.engine.apply_action(state, action)

        payoffs = state.payoffs
        human_payoff = payoffs[self.human_player]
        ai_card = state.private_cards[ai_player][0]

        if state.board_cards:
            print(f"\nBoard: {state.board_cards[0]}")
        print(f"AI had: {ai_card}")

        if human_payoff > 0:
            print(f"You won {human_payoff}!")
        elif human_payoff < 0:
            print(f"You lost {-human_payoff}.")
        else:
            print("Push.")

        return human_payoff

    def _get_human_action(self, state: GameState, actions: list[Action]) -> Action:
        if state.board_cards:
            print(f"Board: {state.board_cards[0]}")
        print(f"Pot: {state.pot}")
        print("\nYour turn. Available actions:")
        for i, action in enumerate(actions):
            print(f"  {i+1}. {action}")

        while True:
            try:
                choice = input("Choose action (number): ").strip()
                idx = int(choice) - 1
                if 0 <= idx < len(actions):
                    return actions[idx]
                print("Invalid choice, try again.")
            except ValueError:
                print("Please enter a number.")
            except EOFError:
                print("\nExiting...")
                raise SystemExit(0)

    def _get_ai_action(self, state: GameState, actions: list[Action]) -> Action:
        info_key = self.engine.get_info_set_key(state, state.current_player)

        try:
            strategy = self.store.get_average_strategy(info_key)
        except KeyError:
            n = len(actions)
            strategy = {action: 1.0 / n for action in actions}

        rand = random.random()
        cumulative = 0.0
        chosen_action = actions[-1]
        for action in actions:
            cumulative += strategy.get(action, 0.0)
            if rand < cumulative:
                chosen_action = action
                break

        think_time = random.uniform(0.5, 5.0)
        spinner = Spinner("AI thinking")
        spinner.start()
        time.sleep(think_time)
        spinner.stop()

        return chosen_action

    def play_session(self, num_hands: int = 10) -> None:
        print(f"Welcome to {self.game_name} Poker!")
        print("You're playing against a CFR-trained AI.\n")

        total_profit = 0.0

        for hand_num in range(1, num_hands + 1):
            print(f"\n--- Hand {hand_num}/{num_hands} ---")
            profit = self.play_hand()
            total_profit += profit
            print(f"Session profit: {total_profit:+.1f}")

        print(f"\n{'='*40}")
        print(f"Session complete! Total profit: {total_profit:+.1f}")
        print(f"Average profit per hand: {total_profit/num_hands:+.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Play poker against trained AI")
    parser.add_argument("-g", "--game", choices=list(GAMES.keys()), default="kuhn", help="Game type")
    parser.add_argument("-s", "--strategy", type=str, default=None, help="Strategy file to load")
    parser.add_argument("--format", choices=["json", "pickle"], default="json", help="Strategy file format")
    parser.add_argument("-n", "--hands", type=int, default=10, help="Number of hands to play")
    parser.add_argument("--position", type=int, choices=[0, 1], default=0, help="Your position (0=first, 1=second)")

    args = parser.parse_args()

    if args.strategy is None:
        args.strategy = f"{args.game}_strategy.json"

    game_class = GAMES[args.game]
    engine = game_class()
    store = InMemoryInfoSetStore()

    persistence = JsonAdapter() if args.format == "json" else PickleAdapter()

    try:
        data = persistence.load(args.strategy)
        store.from_dict(data["info_sets"])
        print(f"Loaded strategy from {args.strategy} ({data['iteration']} iterations)")
    except FileNotFoundError:
        print(f"Strategy file {args.strategy} not found. Using untrained AI (random play).")

    session = InteractiveSession(engine, store, human_player=args.position)
    session.play_session(num_hands=args.hands)


if __name__ == "__main__":
    main()
