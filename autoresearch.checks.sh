#!/bin/bash
# Verify Champion strategy is valid
cd "$(dirname "$0")"
source .venv/bin/activate

# 1. Import check
python -c "from stone_age.champion import Champion; print('Import OK')" || exit 1

# 2. Quick smoke test: runs a game without crashing
python -c "
from stone_age.engine import StoneAgeEngine
from stone_age.champion import Champion
from stone_age.strategy import GreedyStrategy
engine = StoneAgeEngine(2, [Champion('C', seed=1), GreedyStrategy('G', seed=2)], seed=42, verbose=False)
r = engine.run()
assert r.num_rounds > 0 and r.num_rounds < 50, f'Bad round count: {r.num_rounds}'
assert all(-200 < s < 1000 for s in r.scores), f'Suspicious scores: {r.scores}'
print(f'Smoke test OK: {r.num_rounds} rounds, scores={r.scores}')
" || exit 1

# 3. 4-player smoke test
python -c "
from stone_age.engine import StoneAgeEngine
from stone_age.champion import Champion
from stone_age.strategy import GreedyStrategy, RandomStrategy
engine = StoneAgeEngine(4, [Champion('C',seed=1), GreedyStrategy('G',seed=2), GreedyStrategy('G2',seed=3), RandomStrategy('R',seed=4)], seed=42, verbose=False)
r = engine.run()
assert r.num_rounds > 0
print(f'4P smoke test OK: {r.num_rounds} rounds, scores={r.scores}')
" || exit 1

echo "All checks passed"
