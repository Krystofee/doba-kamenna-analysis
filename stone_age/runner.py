"""
Stone Age (Doba Kamenná) – Game runner with parallel execution support.
"""
from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Type

from stone_age.engine import GameResult, StoneAgeEngine
from stone_age.strategy import GreedyStrategy, RandomStrategy, Strategy
from stone_age.strategies import (
    CardCollector, BuilderRush, EngineBuilder,
    MultiplierSpecialist, FoodEngine, Opportunist,
    PeopleFirst, ToolsFirst, BalancedEarly,
)
from stone_age.strategies_v2 import (
    Hybrid, Tempo, ScoreMaximizer, AdaptivePhased, GoldRush,
)
from stone_age.strategies_v3 import WoodEngine
from stone_age.champion import Champion


@dataclass
class TournamentResult:
    """Aggregated results from multiple games."""
    num_games: int
    num_players: int
    strategy_names: List[str]
    wins: Dict[str, int]
    avg_scores: Dict[str, float]
    total_scores: Dict[str, int]
    avg_rounds: float
    games: List[GameResult]
    elapsed_seconds: float

    def summary(self) -> str:
        lines = [
            f"\n{'='*60}",
            f"TOURNAMENT RESULTS ({self.num_games} games, {self.num_players} players)",
            f"{'='*60}",
            f"Avg rounds per game: {self.avg_rounds:.1f}",
            f"Elapsed: {self.elapsed_seconds:.1f}s ({self.num_games / max(self.elapsed_seconds, 0.01):.1f} games/s)",
            "",
        ]
        # Sort by win rate
        sorted_strats = sorted(self.strategy_names, key=lambda n: -self.wins.get(n, 0))
        for name in sorted_strats:
            wins = self.wins.get(name, 0)
            pct = wins / self.num_games * 100
            avg = self.avg_scores.get(name, 0)
            lines.append(f"  {name:30s}  wins={wins:4d} ({pct:5.1f}%)  avg_score={avg:.1f}")
        lines.append(f"{'='*60}")
        return "\n".join(lines)


def _run_single_game(args: Tuple) -> GameResult:
    """Run a single game (pickleable for multiprocessing)."""
    num_players, strategy_configs, seed, verbose = args

    _STRATEGY_MAP = {
        "RandomStrategy": RandomStrategy,
        "GreedyStrategy": GreedyStrategy,
        "CardCollector": CardCollector,
        "BuilderRush": BuilderRush,
        "EngineBuilder": EngineBuilder,
        "MultiplierSpecialist": MultiplierSpecialist,
        "FoodEngine": FoodEngine,
        "Opportunist": Opportunist,
        "PeopleFirst": PeopleFirst,
        "ToolsFirst": ToolsFirst,
        "BalancedEarly": BalancedEarly,
        "Hybrid": Hybrid,
        "Tempo": Tempo,
        "ScoreMaximizer": ScoreMaximizer,
        "AdaptivePhased": AdaptivePhased,
        "GoldRush": GoldRush,
        "WoodEngine": WoodEngine,
        "Champion": Champion,
    }
    strategies: List[Strategy] = []
    for cls_name, name, s_seed in strategy_configs:
        cls = _STRATEGY_MAP.get(cls_name)
        if cls is None:
            raise ValueError(f"Unknown strategy: {cls_name}")
        strategies.append(cls(name, seed=s_seed))

    engine = StoneAgeEngine(
        num_players=num_players,
        strategies=strategies,
        seed=seed,
        verbose=verbose,
    )
    return engine.run()


class GameRunner:
    """
    Run Stone Age games, optionally in parallel.

    Usage:
        runner = GameRunner(num_players=2, strategies=[
            ("RandomStrategy", "Random"),
            ("GreedyStrategy", "Greedy"),
        ])
        result = runner.run_tournament(num_games=100, parallel=True)
        print(result.summary())
    """

    def __init__(
        self,
        num_players: int,
        strategies: List[Tuple[str, str]],  # (class_name, display_name)
    ):
        self.num_players = num_players
        assert len(strategies) == num_players
        self.strategies = strategies

    def run_single(
        self, seed: Optional[int] = None, verbose: bool = True,
    ) -> GameResult:
        """Run a single game."""
        strategy_configs = [
            (cls_name, name, (seed + i * 1000) if seed else None)
            for i, (cls_name, name) in enumerate(self.strategies)
        ]
        return _run_single_game((self.num_players, strategy_configs, seed, verbose))

    def run_tournament(
        self,
        num_games: int = 100,
        parallel: bool = True,
        max_workers: Optional[int] = None,
        base_seed: Optional[int] = None,
        verbose: bool = False,
    ) -> TournamentResult:
        """Run multiple games and aggregate results."""
        t0 = time.time()

        # Prepare game args
        game_args = []
        for g in range(num_games):
            seed = (base_seed + g) if base_seed is not None else None
            strategy_configs = [
                (cls_name, name, (seed + i * 1000) if seed else None)
                for i, (cls_name, name) in enumerate(self.strategies)
            ]
            game_args.append((self.num_players, strategy_configs, seed, verbose))

        # Execute
        results: List[GameResult] = []
        if parallel and num_games > 1:
            workers = max_workers or min(8, num_games)
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(_run_single_game, args) for args in game_args]
                for i, future in enumerate(as_completed(futures)):
                    result = future.result()
                    results.append(result)
                    if (i + 1) % max(1, num_games // 10) == 0:
                        print(f"  Progress: {i+1}/{num_games} games completed...")
        else:
            for i, args in enumerate(game_args):
                result = _run_single_game(args)
                results.append(result)
                if verbose:
                    print(f"\n{'─'*40}\nGame {i+1} finished: winner=P{result.winner}\n")

        elapsed = time.time() - t0

        # Aggregate
        strat_names = [name for _, name in self.strategies]
        wins: Dict[str, int] = {n: 0 for n in strat_names}
        total_scores: Dict[str, int] = {n: 0 for n in strat_names}

        total_rounds = 0
        for r in results:
            winner_name = r.strategy_names[r.winner]
            wins[winner_name] = wins.get(winner_name, 0) + 1
            for i, name in enumerate(r.strategy_names):
                total_scores[name] = total_scores.get(name, 0) + r.scores[i]
            total_rounds += r.num_rounds

        avg_scores = {n: total_scores[n] / num_games for n in strat_names}
        avg_rounds = total_rounds / num_games

        return TournamentResult(
            num_games=num_games,
            num_players=self.num_players,
            strategy_names=strat_names,
            wins=wins,
            avg_scores=avg_scores,
            total_scores=total_scores,
            avg_rounds=avg_rounds,
            games=results,
            elapsed_seconds=elapsed,
        )
