"""CLI script for training GTO strategies."""

import argparse

from gto.physics.kuhn import KuhnPoker
from gto.physics.leduc import LeducPoker
from gto.memory.infoset import InMemoryInfoSetStore
from gto.memory.persistence import JsonAdapter, PickleAdapter
from gto.brain.cfr import CFRSolver
from gto.gym.trainer import Trainer, TrainingMetrics
from gto.gym.evaluator import Evaluator


GAMES = {
    "kuhn": KuhnPoker,
    "leduc": LeducPoker,
}


def print_progress(metrics: TrainingMetrics) -> None:
    exploit_str = f", exploitability={metrics.exploitability:.6f}" if metrics.exploitability is not None else ""
    print(f"Iteration {metrics.iteration}: {metrics.num_info_sets} info sets{exploit_str}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train GTO poker strategy using CFR")
    parser.add_argument("-g", "--game", choices=list(GAMES.keys()), default="kuhn", help="Game type")
    parser.add_argument("-i", "--iterations", type=int, default=10000, help="Number of training iterations")
    parser.add_argument("-o", "--output", type=str, default=None, help="Output file for strategy")
    parser.add_argument("--format", choices=["json", "pickle"], default="json", help="Output format")
    parser.add_argument("--interval", type=int, default=1000, help="Progress report interval")
    parser.add_argument("--exploitability", action="store_true", help="Compute exploitability during training")
    parser.add_argument("--print-strategy", action="store_true", help="Print final strategy")

    args = parser.parse_args()

    if args.output is None:
        args.output = f"{args.game}_strategy.json"

    game_class = GAMES[args.game]
    print(f"Initializing {args.game.title()} Poker CFR trainer...")

    engine = game_class()
    store = InMemoryInfoSetStore()
    solver = CFRSolver(engine, store)

    persistence = JsonAdapter() if args.format == "json" else PickleAdapter()
    trainer = Trainer(solver, persistence)

    print(f"Training for {args.iterations} iterations...")

    trainer.train(
        iterations=args.iterations,
        callback=print_progress,
        callback_interval=args.interval,
        compute_exploitability=args.exploitability,
        exploitability_interval=args.interval,
    )

    evaluator = Evaluator(engine, store)
    final_exploit = evaluator.compute_exploitability()
    game_value = evaluator.get_game_value()

    print(f"\nTraining complete!")
    print(f"Final exploitability: {final_exploit:.6f}")
    print(f"Game value: P0={game_value[0]:.4f}, P1={game_value[1]:.4f}")

    if args.print_strategy:
        print("\nFinal strategy:")
        evaluator.print_strategy()

    trainer.save(args.output)
    print(f"\nStrategy saved to {args.output}")


if __name__ == "__main__":
    main()
