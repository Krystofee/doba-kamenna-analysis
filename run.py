#!/usr/bin/env python3
"""
Stone Age (Doba Kamenná) – CLI entry point.

Usage:
  python run.py single [--seed N] [--players N]     Run a single verbose game
  python run.py tournament [--games N] [--seed N]    Run tournament (parallel)
"""
import argparse
import sys

from stone_age.runner import GameRunner


def main():
    parser = argparse.ArgumentParser(description="Stone Age Board Game Simulator")
    sub = parser.add_subparsers(dest="command", help="Command to run")

    # Single game
    p_single = sub.add_parser("single", help="Run a single verbose game")
    p_single.add_argument("--seed", type=int, default=42, help="Random seed")
    p_single.add_argument("--players", type=int, default=2, choices=[2, 3, 4])

    # Tournament
    p_tour = sub.add_parser("tournament", help="Run a tournament")
    p_tour.add_argument("--games", type=int, default=100, help="Number of games")
    p_tour.add_argument("--seed", type=int, default=42, help="Base random seed")
    p_tour.add_argument("--players", type=int, default=2, choices=[2, 3, 4])
    p_tour.add_argument("--no-parallel", action="store_true", help="Disable parallel execution")

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    strategies = _build_strategies(args.players)

    runner = GameRunner(
        num_players=args.players,
        strategies=strategies,
    )

    if args.command == "single":
        result = runner.run_single(seed=args.seed, verbose=True)
        print("\n" + result.summary())

    elif args.command == "tournament":
        print(f"Running tournament: {args.games} games, {args.players} players...")
        result = runner.run_tournament(
            num_games=args.games,
            parallel=not args.no_parallel,
            base_seed=args.seed,
            verbose=False,
        )
        print(result.summary())


def _build_strategies(num_players: int):
    """Build strategy pairs for the given player count."""
    if num_players == 2:
        return [
            ("RandomStrategy", "Random"),
            ("GreedyStrategy", "Greedy"),
        ]
    elif num_players == 3:
        return [
            ("RandomStrategy", "Random"),
            ("GreedyStrategy", "Greedy"),
            ("GreedyStrategy", "Greedy2"),
        ]
    else:  # 4
        return [
            ("RandomStrategy", "Random"),
            ("RandomStrategy", "Random2"),
            ("GreedyStrategy", "Greedy"),
            ("GreedyStrategy", "Greedy2"),
        ]


if __name__ == "__main__":
    main()
