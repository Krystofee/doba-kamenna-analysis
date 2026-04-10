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

## Untried ideas
- End-game awareness: last 3 rounds should maximize spending (empty resources into buildings/cards)
- Opponent score awareness: when behind, take riskier civ cards; when ahead, consolidate
- Resource gathering: prefer resources that complete a building on the NEXT turn
- In 2P: exploit exclusive resource areas (block opponent's key resource)
- Civ card slot preference: sometimes slot 2-3 has a better card but costs more — compare VP/cost ratio
- Tool usage optimization: currently optimal for single gathering but could save tools for later gathering in same round
- Hunting grounds strategy: when food_track is high, never hunt (use hunting as dump only)
- Late game: stop investing in infrastructure, purely score
- Card immediate effects: factor in the card's TOP effect (food, resources, VP, tools) in evaluation
