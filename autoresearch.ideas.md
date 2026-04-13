# Autoresearch Ideas

## Tried & worked
- Green card delta scoring (×2.0) → +8.3%
- Sand multiplier future growth valuation → included above
- Resource routing: cheap→cards, expensive→buildings → +0.8%
- Building VP weight 0.4 + builder synergy → +1.1%
- Multiplier-infrastructure synergy → +0.8%

## Tried & failed
- Player-count card multiplier (catastrophic 4P regression)
- Adaptive worker count per resource type (regressed)
- Adaptive infrastructure thresholds based on food_deficit (regressed)
- Building flex proximity check (no effect)

## Tried more & failed
- Card immediate effect valuation (no clear gain)
- Late-game building boost (+5) (noise)
- Earlier late_game at round>=10 (too early)
- Higher green delta (2.5) (helps 4P, kills 1v1)
- Proportional can't-afford penalty (helps 1v1, kills 4P)
- Resource base 10.0 (helps 1v1, kills 4P)
- Resource contest penalty (hurts 3P)
- Tool combination pass (wastes tools)
- Sand stacking ×1.2 (catastrophic)
- Field boost in 2P (no effect)
- Tighter building proximity (no effect)
- Per-player infra ceilings (regressed)

## Key findings
- Original infrastructure thresholds are near-optimal across all formats
- res_base=9.0-np*0.3 is the sweet spot for card/resource balance
- Green delta×2.0 is sweet spot (2.5 helps 4P but kills 1v1)
- Sand card valuation is very sensitive: ×1.0 + stacking+2.0 is near-optimal
- 1v1 and 4P have opposite preferences (1v1→resources, 4P→cards)

## Tried round 3
- Threshold card denial >=10 (neutral — not enough high-denial situations)
- Threshold card denial >=8 (same as >=10)
- 4P blocking (marginal +0.5% multi-seed)
- Infra denial: deny Field/Tools to Farmer/ToolMaker stackers (marginal +0.1% multi-seed but logical)
- Raw card denial ×0.4 (catastrophic — distorts all priorities)

## What worked in round 3
- Opponent profiling: _profile_opponent detects green_count, missing_symbols, dom_mult, dom_count
- Smart denial: _smart_denial uses profiles for targeted card denial
- BLOCKING: pure denial placement (can't afford but blocks opponent) when denial>=10 VP

## What worked massively
- VALUE FUNCTION TIEBREAKER: projected final VP (green+sand+res+future) for close heuristic decisions
  80% → 95% (the single biggest breakthrough)
- VF weight 0.4, window 12pt, top 8 candidates is the sweet spot
- VF must be SIMPLE: score+green_vp+sand_vp+total_res+future(linear)
- VF for card payment (cheapest vs expensive based on VF)
- 2P denial in VF: add opponent resource loss to delta_v

## VF lessons (DON'T repeat these failures)
- Complex VF always hurts (nonlinear green growth, building affordability check, resource efficiency)
- Building VP in VF delta = double counting (already in heuristic)
- VF for resource choice hurts (VF favors gold but Champion needs wood for cards)
- Adaptive VF weight hurts (VF valuable ALL game, not just early)
- MC simulation too noisy with <100 samples

## Remaining opportunity
- True performance is 92.7% (double benchmark), not 95% (standard)
- Weakest matchup: 4P vs ScoreMax+FoodEngine+CardCollector (83%)
- vs Greedy H2H: 86% (up from 62%). Main remaining bottleneck
- Champion loses when Greedy out-builds (C=2.4 vs G=4.7 buildings = -35 VP)
- But universal building boost HURTS card collection
- Need situational building boost that doesn't steal from cards

## Untried ideas
- Self-play RL training (use ML infrastructure: features.py, actions.py, env.py)
- Full game simulation with engine cloning (clone StoneAgeEngine, simulate forward)
- Opponent move prediction (instantiate opponent strategy, call their choose_placement)
- Contest-aware placement: predict what opponent wants, take it first
- Worker dump optimization: where to place remaining workers when no good options left
- VF for tool allocation: optimal cross-gathering tool planning
