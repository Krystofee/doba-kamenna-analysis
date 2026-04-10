"""
Stone Age ML – Action space definition.

Fixed action space with masking for variable available placements.
36 discrete actions covering all placement options.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

from stone_age.game_data import Location

# ── Action definitions: (location, num_workers) ──────────────────────────────
# Index → (Location, num_workers)

ACTION_DEFS: List[Tuple[Location, int]] = []

# Hunting: 1-5 workers (indices 0-4)
for n in range(1, 6):
    ACTION_DEFS.append((Location.HUNTING, n))

# Forest: 1-5 workers (indices 5-9)
for n in range(1, 6):
    ACTION_DEFS.append((Location.FOREST, n))

# Clay pit: 1-5 (indices 10-14)
for n in range(1, 6):
    ACTION_DEFS.append((Location.CLAY_PIT, n))

# Quarry: 1-5 (indices 15-19)
for n in range(1, 6):
    ACTION_DEFS.append((Location.QUARRY, n))

# River: 1-5 (indices 20-24)
for n in range(1, 6):
    ACTION_DEFS.append((Location.RIVER, n))

# Tool maker: 1 worker (index 25)
ACTION_DEFS.append((Location.TOOL_MAKER, 1))

# Field: 1 worker (index 26)
ACTION_DEFS.append((Location.FIELD, 1))

# Hut: 2 workers (index 27)
ACTION_DEFS.append((Location.HUT, 2))

# Civ cards: 1 worker each (indices 28-31)
ACTION_DEFS.append((Location.CIV_CARD_1, 1))
ACTION_DEFS.append((Location.CIV_CARD_2, 1))
ACTION_DEFS.append((Location.CIV_CARD_3, 1))
ACTION_DEFS.append((Location.CIV_CARD_4, 1))

# Buildings: 1 worker each (indices 32-35)
ACTION_DEFS.append((Location.BUILDING_1, 1))
ACTION_DEFS.append((Location.BUILDING_2, 1))
ACTION_DEFS.append((Location.BUILDING_3, 1))
ACTION_DEFS.append((Location.BUILDING_4, 1))

NUM_ACTIONS = len(ACTION_DEFS)  # 36

# Reverse lookup: (location, num_workers) → index
ACTION_INDEX: Dict[Tuple[Location, int], int] = {
    action: idx for idx, action in enumerate(ACTION_DEFS)
}


def get_action_mask(
    available: List[Tuple[Location, int, int]],
) -> List[bool]:
    """
    Convert available placements to a boolean mask over the fixed action space.

    available: [(Location, min_workers, max_workers), ...]
    Returns: list of bool, length NUM_ACTIONS
    """
    mask = [False] * NUM_ACTIONS

    for loc, mn, mx in available:
        for action_idx, (action_loc, action_num) in enumerate(ACTION_DEFS):
            if action_loc == loc and mn <= action_num <= mx:
                mask[action_idx] = True

    return mask


def action_to_placement(action_idx: int) -> Tuple[Location, int]:
    """Convert action index to (Location, num_workers)."""
    return ACTION_DEFS[action_idx]
