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

## Untried ideas
- Score-aware play: when behind, take riskier cards; when ahead, consolidate with buildings
- In 2P: block opponent's key resource area (exclusive in 2P!)
- Building denial: block high-VP buildings from opponents (like card blocking)
- Shaman denial: deny Hut when opponent stacks Shaman cards
- Adaptive late_game threshold based on opponent score gap
- Card count awareness: first few cards worth more (0 cards → take anything)
- Worker dump optimization: where to place remaining workers when no good options left
