#!/usr/bin/env python3
"""
Stone Age – Comprehensive Tournament with HTML report.

Runs all strategy matchups in 1v1, 1v1v1, and 4-player formats.
Generates an interactive HTML report with charts and heatmaps.
"""
import itertools
import sys
import time
from collections import defaultdict
from typing import Any, Dict, List, Tuple

from stone_age.runner import GameRunner
from stone_age.report import generate_report

# All competitive strategies + Champion
ALL_STRATEGIES = [
    "Champion",
    "GreedyStrategy",
    "CardCollector",
    "MultiplierSpecialist",
    "FoodEngine",
    "Opportunist",
    "ToolsFirst",
    # v2 complex
    "Hybrid",
    "Tempo",
    "ScoreMaximizer",
    "AdaptivePhased",
    # v3
    "WoodEngine",
]

GAMES_PER_MATCHUP = 200
BASE_SEED = 42


def run_1v1_round_robin(strategies):
    """Run all pairwise 1v1 matchups. Returns (wins, total_scores, games_played, h2h, samples)."""
    pairs = list(itertools.combinations(strategies, 2))
    half = GAMES_PER_MATCHUP // 2
    print(f"\n  1v1 ROUND ROBIN – {len(pairs)} matchups × {GAMES_PER_MATCHUP} games")

    wins = defaultdict(int)
    total_scores = defaultdict(int)
    games_played = defaultdict(int)
    h2h = defaultdict(int)
    samples = {}  # (s1, s2) → [GameResult, ...]

    t0 = time.time()
    for i, (s1, s2) in enumerate(pairs):
        r1 = GameRunner(2, [(s1, s1), (s2, s2)]).run_tournament(
            half, parallel=True, base_seed=BASE_SEED + i * 1000, verbose=False)
        r2 = GameRunner(2, [(s2, s2), (s1, s1)]).run_tournament(
            half, parallel=True, base_seed=BASE_SEED + i * 1000 + 500, verbose=False)

        s1_wins = r1.wins.get(s1, 0) + r2.wins.get(s1, 0)
        s2_wins = r1.wins.get(s2, 0) + r2.wins.get(s2, 0)

        wins[s1] += s1_wins; wins[s2] += s2_wins
        total_scores[s1] += r1.total_scores.get(s1, 0) + r2.total_scores.get(s1, 0)
        total_scores[s2] += r1.total_scores.get(s2, 0) + r2.total_scores.get(s2, 0)
        games_played[s1] += GAMES_PER_MATCHUP
        games_played[s2] += GAMES_PER_MATCHUP
        h2h[(s1, s2)] = s1_wins
        h2h[(s2, s1)] = s2_wins

        # Keep 3 sample games for chart display
        all_games = r1.games + r2.games
        key = tuple(sorted([s1, s2]))
        samples[key] = [g for g in all_games if g.round_history][:3]

        pct1 = s1_wins / GAMES_PER_MATCHUP * 100
        print(f"    {s1:22s} vs {s2:22s}  {s1_wins:3d}-{s2_wins:3d} ({pct1:.0f}%)")

    elapsed = time.time() - t0
    print(f"  Done in {elapsed:.1f}s")

    # Leaderboard
    lb = {}
    for s in strategies:
        gp = games_played[s]
        lb[s] = {
            "win_rate": wins[s] / gp if gp else 0,
            "avg_score": total_scores[s] / gp if gp else 0,
            "games": gp,
        }
    return wins, total_scores, games_played, h2h, samples, lb


def run_multiplayer_tournament(strategies, num_players, label):
    """Run 3 or 4 player tournament."""
    combos = list(itertools.combinations(strategies, num_players))
    games_per = max(40, GAMES_PER_MATCHUP // num_players)
    print(f"\n  {label} – {len(combos)} combos × {games_per} games")

    wins = defaultdict(int)
    total_scores = defaultdict(int)
    games_played = defaultdict(int)

    t0 = time.time()
    for i, combo in enumerate(combos):
        strats = [(s, s) for s in combo]
        r = GameRunner(num_players, strats).run_tournament(
            games_per, parallel=True, base_seed=BASE_SEED + i * 1000, verbose=False)
        for s in combo:
            wins[s] += r.wins.get(s, 0)
            total_scores[s] += r.total_scores.get(s, 0)
            games_played[s] += games_per
        if (i + 1) % max(1, len(combos) // 5) == 0:
            print(f"    Progress: {i+1}/{len(combos)}")

    elapsed = time.time() - t0
    print(f"  Done in {elapsed:.1f}s")

    lb = {}
    for s in strategies:
        gp = games_played[s]
        lb[s] = {
            "win_rate": wins[s] / gp if gp else 0,
            "avg_score": total_scores[s] / gp if gp else 0,
            "games": gp,
        }
    return wins, total_scores, games_played, lb


def compute_overall(strategies, r1v1, r3p, r4p):
    """Compute overall ranking from three formats."""
    overall = {}
    for s in strategies:
        wr1 = r1v1[0][s] / max(r1v1[2][s], 1)
        wr3 = r3p[0][s] / max(r3p[2][s], 1)
        wr4 = r4p[0][s] / max(r4p[2][s], 1)
        avg1 = r1v1[1][s] / max(r1v1[2][s], 1)
        avg3 = r3p[1][s] / max(r3p[2][s], 1)
        avg4 = r4p[1][s] / max(r4p[2][s], 1)
        overall[s] = {
            "combined": (wr1 + wr3 + wr4) / 3,
            "1v1": wr1, "3p": wr3, "4p": wr4,
            "avg_vp": (avg1 + avg3 + avg4) / 3,
        }
    return overall


def print_results(strategies, overall, h2h, lb_1v1, lb_3p, lb_4p):
    """Print text results to terminal."""
    ranked = sorted(strategies, key=lambda s: -overall[s]["combined"])

    print(f"\n{'='*75}")
    print(f"  OVERALL RANKING")
    print(f"{'='*75}")
    for i, s in enumerate(ranked):
        o = overall[s]
        print(f"  {i+1:2d}. {s:22s}  combined={o['combined']*100:5.1f}%  "
              f"1v1={o['1v1']*100:5.1f}%  3P={o['3p']*100:5.1f}%  4P={o['4p']*100:5.1f}%  "
              f"avg_VP={o['avg_vp']:6.1f}")

    # H2H matrix
    print(f"\n{'─'*75}")
    print(f"  HEAD-TO-HEAD (1v1)")
    print(f"{'─'*75}")
    short = {s: s.replace("Strategy","").replace("Specialist","Spec")[:10] for s in strategies}
    header = f"{'':>12s}" + "".join(f"{short[s]:>9s}" for s in ranked)
    print(header)
    for s1 in ranked:
        row = f"  {short[s1]:>10s}"
        for s2 in ranked:
            if s1 == s2:
                row += "      ---"
            else:
                w = h2h.get((s1, s2), 0)
                total = w + h2h.get((s2, s1), 0)
                pct = w / total * 100 if total else 0
                row += f"   {pct:5.1f}%"
        print(row)


def main():
    strategies = ALL_STRATEGIES
    t_total = time.time()

    print("=" * 75)
    print("  STONE AGE TOURNAMENT")
    print(f"  {len(strategies)} strategies, ~{len(list(itertools.combinations(strategies,2)))*GAMES_PER_MATCHUP} 1v1 games")
    print("=" * 75)

    # Run all formats
    w1, ts1, gp1, h2h, samples, lb_1v1 = run_1v1_round_robin(strategies)
    w3, ts3, gp3, lb_3p = run_multiplayer_tournament(strategies, 3, "3-PLAYER")
    w4, ts4, gp4, lb_4p = run_multiplayer_tournament(strategies, 4, "4-PLAYER")

    overall = compute_overall(strategies, (w1, ts1, gp1), (w3, ts3, gp3), (w4, ts4, gp4))

    # Terminal output
    print_results(strategies, overall, h2h, lb_1v1, lb_3p, lb_4p)

    # Generate HTML report
    leaderboards = {
        "1v1 (seat-swapped)": lb_1v1,
        "3-Player": lb_3p,
        "4-Player": lb_4p,
    }
    report_path = generate_report(
        strategies=strategies,
        h2h=dict(h2h),
        h2h_games=GAMES_PER_MATCHUP,
        matchup_samples=samples,
        leaderboards=leaderboards,
        overall=overall,
        output_path="report.html",
    )

    elapsed = time.time() - t_total
    print(f"\n  Total: {elapsed:.1f}s")
    print(f"  📄 HTML report: {report_path}")


if __name__ == "__main__":
    main()
