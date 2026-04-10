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

## Untried ideas
- Opponent score awareness: when behind, take riskier cards; when ahead, consolidate
- In 2P: block opponent's key resource gathering area
- Civ card VP/cost efficiency: prefer high-value cheap cards over low-value expensive ones
- Resource gathering: choose resource that completes a building NEXT turn
- Dynamic worker count: send 4 workers when tools are high enough
- Adaptive civ card valuation based on current card count (first few cards worth more)
