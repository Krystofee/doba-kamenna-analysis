#!/usr/bin/env python3
"""
Stone Age – Comprehensive Tournament.

Runs all strategy matchups in 1v1, 1v1v1, and 4-player formats.
Outputs ranked leaderboards for each format.
"""
import itertools
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List, Tuple

from stone_age.runner import GameRunner

# Competitive strategies (excluding clearly weak: Random, BuilderRush, PeopleFirst, GoldRush)
ALL_STRATEGIES = [
    "GreedyStrategy",
    "CardCollector",
    "MultiplierSpecialist",
    "FoodEngine",
    "Opportunist",
    "ToolsFirst",
    # v2 complex strategies
    "Hybrid",
    "Tempo",
    "ScoreMaximizer",
    "AdaptivePhased",
    # v3
    "WoodEngine",
]

GAMES_PER_MATCHUP = 200
BASE_SEED = 42


def run_1v1_round_robin():
    """Run all pairwise 1v1 matchups."""
    pairs = list(itertools.combinations(ALL_STRATEGIES, 2))
    print(f"\n{'='*70}")
    print(f"  1v1 ROUND ROBIN – {len(pairs)} matchups × {GAMES_PER_MATCHUP} games each")
    print(f"  ({len(pairs) * GAMES_PER_MATCHUP} total games)")
    print(f"{'='*70}\n")

    # Track stats
    wins: Dict[str, int] = defaultdict(int)
    total_scores: Dict[str, int] = defaultdict(int)
    games_played: Dict[str, int] = defaultdict(int)
    head2head: Dict[Tuple[str, str], int] = defaultdict(int)  # (winner, loser) -> wins

    t0 = time.time()
    matchup_results = []

    for i, (s1, s2) in enumerate(pairs):
        # Run both seat orders to remove first-player advantage
        half = GAMES_PER_MATCHUP // 2

        # s1 goes first
        runner1 = GameRunner(2, [(s1, s1), (s2, s2)])
        r1 = runner1.run_tournament(half, parallel=True, base_seed=BASE_SEED + i * 1000, verbose=False)

        # s2 goes first
        runner2 = GameRunner(2, [(s2, s2), (s1, s1)])
        r2 = runner2.run_tournament(half, parallel=True, base_seed=BASE_SEED + i * 1000 + 500, verbose=False)

        # Aggregate
        s1_wins = r1.wins.get(s1, 0) + r2.wins.get(s1, 0)
        s2_wins = r1.wins.get(s2, 0) + r2.wins.get(s2, 0)
        s1_avg = (r1.total_scores.get(s1, 0) + r2.total_scores.get(s1, 0)) / GAMES_PER_MATCHUP
        s2_avg = (r1.total_scores.get(s2, 0) + r2.total_scores.get(s2, 0)) / GAMES_PER_MATCHUP

        wins[s1] += s1_wins
        wins[s2] += s2_wins
        total_scores[s1] += r1.total_scores.get(s1, 0) + r2.total_scores.get(s1, 0)
        total_scores[s2] += r1.total_scores.get(s2, 0) + r2.total_scores.get(s2, 0)
        games_played[s1] += GAMES_PER_MATCHUP
        games_played[s2] += GAMES_PER_MATCHUP
        head2head[(s1, s2)] = s1_wins
        head2head[(s2, s1)] = s2_wins

        winner = s1 if s1_wins > s2_wins else s2
        matchup_results.append((s1, s2, s1_wins, s2_wins, s1_avg, s2_avg))

        pct1 = s1_wins / GAMES_PER_MATCHUP * 100
        pct2 = s2_wins / GAMES_PER_MATCHUP * 100
        marker = "←" if s1_wins > s2_wins else "→"
        print(f"  {s1:22s} vs {s2:22s}  {s1_wins:3d}-{s2_wins:3d}  "
              f"({pct1:5.1f}%-{pct2:5.1f}%)  avg {s1_avg:5.0f}-{s2_avg:5.0f}  {marker}")

    elapsed = time.time() - t0

    # Leaderboard
    print(f"\n{'─'*70}")
    print(f"  1v1 LEADERBOARD (by win rate, {elapsed:.1f}s total)")
    print(f"{'─'*70}")
    ranked = sorted(ALL_STRATEGIES, key=lambda s: -wins[s] / max(games_played[s], 1))
    for rank, s in enumerate(ranked, 1):
        gp = games_played[s]
        w = wins[s]
        wr = w / gp * 100 if gp else 0
        avg = total_scores[s] / gp if gp else 0
        print(f"  {rank}. {s:22s}  wins={w:4d}/{gp:4d} ({wr:5.1f}%)  avg_score={avg:6.1f}")

    # Head-to-head matrix
    print(f"\n{'─'*70}")
    print(f"  HEAD-TO-HEAD WIN RATES (row vs column)")
    print(f"{'─'*70}")
    short = {s: s[:8] for s in ALL_STRATEGIES}
    header = "          " + "".join(f"{short[s]:>9s}" for s in ALL_STRATEGIES)
    print(header)
    for s1 in ALL_STRATEGIES:
        row = f"  {short[s1]:8s}"
        for s2 in ALL_STRATEGIES:
            if s1 == s2:
                row += "      ---"
            else:
                w = head2head.get((s1, s2), 0)
                total = head2head.get((s1, s2), 0) + head2head.get((s2, s1), 0)
                pct = w / total * 100 if total else 0
                row += f"   {pct:5.1f}%"
        print(row)

    return wins, total_scores, games_played


def run_3player_tournament():
    """Run 3-player tournament with all combinations."""
    combos = list(itertools.combinations(ALL_STRATEGIES, 3))
    games_per = max(60, GAMES_PER_MATCHUP // 3)  # fewer per combo (many combos)

    print(f"\n{'='*70}")
    print(f"  3-PLAYER TOURNAMENT – {len(combos)} combos × {games_per} games")
    print(f"  ({len(combos) * games_per} total games)")
    print(f"{'='*70}\n")

    wins: Dict[str, int] = defaultdict(int)
    total_scores: Dict[str, int] = defaultdict(int)
    games_played: Dict[str, int] = defaultdict(int)
    avg_finishes: Dict[str, float] = defaultdict(float)  # sum of finish positions

    t0 = time.time()

    for i, combo in enumerate(combos):
        s1, s2, s3 = combo
        runner = GameRunner(3, [(s1, s1), (s2, s2), (s3, s3)])
        r = runner.run_tournament(games_per, parallel=True,
                                  base_seed=BASE_SEED + i * 1000, verbose=False)

        for s in combo:
            wins[s] += r.wins.get(s, 0)
            total_scores[s] += r.total_scores.get(s, 0)
            games_played[s] += games_per

        # Calculate avg finish position
        for game in r.games:
            ranked_indices = sorted(range(3), key=lambda j: -game.scores[j])
            for pos, idx in enumerate(ranked_indices):
                name = game.strategy_names[idx]
                avg_finishes[name] += (pos + 1)

        if (i + 1) % max(1, len(combos) // 5) == 0:
            print(f"  Progress: {i+1}/{len(combos)} combos...")

    elapsed = time.time() - t0

    print(f"\n{'─'*70}")
    print(f"  3-PLAYER LEADERBOARD (by win rate, {elapsed:.1f}s)")
    print(f"{'─'*70}")
    ranked = sorted(ALL_STRATEGIES, key=lambda s: -wins[s] / max(games_played[s], 1))
    for rank, s in enumerate(ranked, 1):
        gp = games_played[s]
        w = wins[s]
        wr = w / gp * 100 if gp else 0
        avg = total_scores[s] / gp if gp else 0
        avg_pos = avg_finishes[s] / gp if gp else 0
        print(f"  {rank}. {s:22s}  wins={w:4d}/{gp:4d} ({wr:5.1f}%)  "
              f"avg_score={avg:6.1f}  avg_pos={avg_pos:.2f}")

    return wins, total_scores, games_played


def run_4player_tournament():
    """Run 4-player tournament with all combinations."""
    combos = list(itertools.combinations(ALL_STRATEGIES, 4))
    games_per = max(40, GAMES_PER_MATCHUP // 4)

    print(f"\n{'='*70}")
    print(f"  4-PLAYER TOURNAMENT – {len(combos)} combos × {games_per} games")
    print(f"  ({len(combos) * games_per} total games)")
    print(f"{'='*70}\n")

    wins: Dict[str, int] = defaultdict(int)
    total_scores: Dict[str, int] = defaultdict(int)
    games_played: Dict[str, int] = defaultdict(int)
    avg_finishes: Dict[str, float] = defaultdict(float)

    t0 = time.time()

    for i, combo in enumerate(combos):
        s1, s2, s3, s4 = combo
        runner = GameRunner(4, [(s1, s1), (s2, s2), (s3, s3), (s4, s4)])
        r = runner.run_tournament(games_per, parallel=True,
                                  base_seed=BASE_SEED + i * 1000, verbose=False)

        for s in combo:
            wins[s] += r.wins.get(s, 0)
            total_scores[s] += r.total_scores.get(s, 0)
            games_played[s] += games_per

        for game in r.games:
            ranked_indices = sorted(range(4), key=lambda j: -game.scores[j])
            for pos, idx in enumerate(ranked_indices):
                name = game.strategy_names[idx]
                avg_finishes[name] += (pos + 1)

        if (i + 1) % max(1, len(combos) // 5) == 0:
            print(f"  Progress: {i+1}/{len(combos)} combos...")

    elapsed = time.time() - t0

    print(f"\n{'─'*70}")
    print(f"  4-PLAYER LEADERBOARD (by win rate, {elapsed:.1f}s)")
    print(f"{'─'*70}")
    ranked = sorted(ALL_STRATEGIES, key=lambda s: -wins[s] / max(games_played[s], 1))
    for rank, s in enumerate(ranked, 1):
        gp = games_played[s]
        w = wins[s]
        wr = w / gp * 100 if gp else 0
        avg = total_scores[s] / gp if gp else 0
        avg_pos = avg_finishes[s] / gp if gp else 0
        print(f"  {rank}. {s:22s}  wins={w:4d}/{gp:4d} ({wr:5.1f}%)  "
              f"avg_score={avg:6.1f}  avg_pos={avg_pos:.2f}")

    return wins, total_scores, games_played


def overall_ranking(results_1v1, results_3p, results_4p):
    """Compute overall ranking across all formats."""
    print(f"\n{'='*70}")
    print(f"  OVERALL RANKING (combined 1v1 + 3P + 4P)")
    print(f"{'='*70}")

    # Combine by normalized win rate per format
    wr = {}
    for s in ALL_STRATEGIES:
        wr1 = results_1v1[0][s] / max(results_1v1[2][s], 1)
        wr3 = results_3p[0][s] / max(results_3p[2][s], 1)
        wr4 = results_4p[0][s] / max(results_4p[2][s], 1)
        avg1 = results_1v1[1][s] / max(results_1v1[2][s], 1)
        avg3 = results_3p[1][s] / max(results_3p[2][s], 1)
        avg4 = results_4p[1][s] / max(results_4p[2][s], 1)
        combined_wr = (wr1 + wr3 + wr4) / 3
        combined_avg = (avg1 + avg3 + avg4) / 3
        wr[s] = (combined_wr, wr1, wr3, wr4, combined_avg)

    ranked = sorted(ALL_STRATEGIES, key=lambda s: -wr[s][0])
    for rank, s in enumerate(ranked, 1):
        cwr, w1, w3, w4, cavg = wr[s]
        print(f"  {rank}. {s:22s}  combined={cwr*100:5.1f}%  "
              f"1v1={w1*100:5.1f}%  3P={w3*100:5.1f}%  4P={w4*100:5.1f}%  "
              f"avg_VP={cavg:6.1f}")
    print(f"{'='*70}")


def main():
    t_total = time.time()

    r1 = run_1v1_round_robin()
    r3 = run_3player_tournament()
    r4 = run_4player_tournament()
    overall_ranking(r1, r3, r4)

    print(f"\nTotal elapsed: {time.time() - t_total:.1f}s")


if __name__ == "__main__":
    main()
