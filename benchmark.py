#!/usr/bin/env python3
"""
Stone Age – Champion strategy benchmark.

Tests Champion vs field of strong opponents across 2P/3P/4P.
Outputs METRIC line for autoresearch.
"""
import itertools
import sys
import time
from collections import defaultdict

from stone_age.runner import GameRunner

OPPONENTS = [
    "GreedyStrategy",
    "Opportunist",
    "ScoreMaximizer",
    "FoodEngine",
    "CardCollector",
]

SEED = 42


def run_1v1(champion_name="Champion"):
    """1v1 seat-swapped vs each opponent."""
    wins = 0
    total = 0
    for opp in OPPONENTS:
        r1 = GameRunner(2, [(champion_name, champion_name), (opp, opp)]).run_tournament(
            50, parallel=True, base_seed=SEED, verbose=False)
        r2 = GameRunner(2, [(opp, opp), (champion_name, champion_name)]).run_tournament(
            50, parallel=True, base_seed=SEED + 500, verbose=False)
        w = r1.wins.get(champion_name, 0) + r2.wins.get(champion_name, 0)
        wins += w
        total += 100
    return wins / total if total else 0


def run_3p(champion_name="Champion"):
    """3P: champion + 2 from opponent pool."""
    combos = list(itertools.combinations(OPPONENTS, 2))
    wins = 0
    total = 0
    games_per = 30
    for o1, o2 in combos:
        r = GameRunner(3, [(champion_name, champion_name), (o1, o1), (o2, o2)]).run_tournament(
            games_per, parallel=True, base_seed=SEED + total, verbose=False)
        wins += r.wins.get(champion_name, 0)
        total += games_per
    return wins / total if total else 0


def run_4p(champion_name="Champion"):
    """4P: champion + 3 from opponent pool."""
    combos = list(itertools.combinations(OPPONENTS, 3))
    wins = 0
    total = 0
    games_per = 20
    for opp_combo in combos:
        strats = [(champion_name, champion_name)] + [(o, o) for o in opp_combo]
        r = GameRunner(4, strats).run_tournament(
            games_per, parallel=True, base_seed=SEED + total, verbose=False)
        wins += r.wins.get(champion_name, 0)
        total += games_per
    return wins / total if total else 0


def main():
    t0 = time.time()

    wr_1v1 = run_1v1()
    wr_3p = run_3p()
    wr_4p = run_4p()

    combined = (wr_1v1 + wr_3p + wr_4p) / 3 * 100

    elapsed = time.time() - t0
    print(f"1v1={wr_1v1*100:.1f}%  3P={wr_3p*100:.1f}%  4P={wr_4p*100:.1f}%  "
          f"combined={combined:.1f}%  ({elapsed:.0f}s)")
    print(f"METRIC combined_win_pct={combined:.1f}")


if __name__ == "__main__":
    main()
