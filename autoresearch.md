# Autoresearch: Stone Age Champion Strategy

## Goal
Optimize a "Champion" strategy to maximize **combined win rate** across 2P, 3P, and 4P formats against the full field of existing heuristic strategies.

## Metric
**combined_win_pct** — average win rate across three test suites:
1. **1v1** (seat-swapped): vs GreedyStrategy, Opportunist, ScoreMaximizer, FoodEngine, CardCollector (100 games each pair = 500 games)
2. **3P**: Champion + 2 opponents from {Greedy, Opportunist, CardCollector, FoodEngine, ScoreMaximizer} — all 10 combos × 30 games = 300 games
3. **4P**: Champion + 3 opponents — 10 combos × 20 games = 200 games

Combined = (1v1_wr + 3p_wr + 4p_wr) / 3 × 100

## File to edit
`stone_age/champion.py` — contains the `Champion` strategy class.

## Rules
- The Champion strategy must follow the Strategy ABC interface
- No access to hidden info (deck order, face-down building tiles)
- No game engine modifications — only strategy logic
- Do not hard-code seed-specific behavior or opponent-specific counters
- The strategy must be general-purpose (work against any opponent mix)
- Keep code readable and the approach explainable

## Benchmark command
```bash
python benchmark.py
```
Outputs `METRIC combined_win_pct=XX.X`

## Baseline
GreedyStrategy achieves ~78% combined (was champion before).
