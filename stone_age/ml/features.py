"""
Stone Age ML – Feature extraction.

Converts game state dict → fixed-size numpy vector for ML models.
"""
from __future__ import annotations

import numpy as np

from stone_age.game_data import (
    GATHERING_RESOURCES,
    CivSymbol,
    MultiplierType,
    Resource,
)

# 8 green symbols in canonical order
ALL_SYMBOLS = list(CivSymbol)
# 4 multiplier types
ALL_MULTIPLIERS = list(MultiplierType)

# Feature dimensions
# Per player: 4 res + food + food_track + 3 tools + people + score + buildings + civ_cards
#             + 8 green symbols + 4 sand multipliers = 27
# Self: 27, Opponents: 27 × 3 (padded for max 4 players) = 81 (opponents)
# But we'll compress opponents to aggregates
# Global: round, num_players, start_player = 3
# Available buildings (4 stacks × 3 features) = 12
# Available civ cards (4 slots × 2 features) = 8

SELF_FEATURES = 27
OPP_FEATURES = 10   # compressed per-opponent
MAX_OPPONENTS = 3
GLOBAL_FEATURES = 3
BUILDING_FEATURES = 12   # 4 stacks × 3
CARD_FEATURES = 8         # 4 slots × 2
FEATURE_DIM = SELF_FEATURES + OPP_FEATURES * MAX_OPPONENTS + GLOBAL_FEATURES + BUILDING_FEATURES + CARD_FEATURES
# = 27 + 30 + 3 + 12 + 8 = 80


def extract_features(state: dict, player_idx: int) -> np.ndarray:
    """Extract a fixed-size feature vector from game state."""
    features = np.zeros(FEATURE_DIM, dtype=np.float32)
    offset = 0

    me = state["players"][player_idx]

    # ── Self features (27) ───────────────────────────────────────────
    res = me["resources"]
    features[offset + 0] = _res_val(res, Resource.WOOD) / 10.0
    features[offset + 1] = _res_val(res, Resource.BRICK) / 10.0
    features[offset + 2] = _res_val(res, Resource.STONE) / 10.0
    features[offset + 3] = _res_val(res, Resource.GOLD) / 10.0
    features[offset + 4] = me["food"] / 20.0
    features[offset + 5] = me["food_track"] / 10.0
    for i in range(3):
        features[offset + 6 + i] = me["tools"][i] / 4.0
    features[offset + 9] = me["people"] / 10.0
    features[offset + 10] = me["score"] / 200.0
    features[offset + 11] = me["buildings_built"] / 10.0
    features[offset + 12] = me.get("civ_cards", len(me.get("civ_card_details", []))) / 20.0

    # Green symbol counts (8)
    sym_counts = _count_symbols(me)
    for i, sym in enumerate(ALL_SYMBOLS):
        features[offset + 13 + i] = sym_counts.get(sym, 0) / 2.0
    # Unique symbols count
    # features[offset + 21] = len([v for v in sym_counts.values() if v > 0]) / 8.0

    # Sand multiplier counts (4)
    mult_counts = _count_multipliers(me)
    for i, mt in enumerate(ALL_MULTIPLIERS):
        features[offset + 21 + i] = mult_counts.get(mt, 0) / 5.0

    # Food security ratio
    food_need = me["people"] - me["food_track"]
    features[offset + 25] = max(0, me["food"] - food_need) / 10.0
    # Total resource value
    total_res = sum(me["resources"].values()) if isinstance(list(me["resources"].values())[0], int) else 0
    features[offset + 26] = total_res / 20.0
    offset += SELF_FEATURES

    # ── Opponent features (10 × 3) ───────────────────────────────────
    opponents = [p for p in state["players"] if p["idx"] != player_idx]
    for oi in range(MAX_OPPONENTS):
        if oi < len(opponents):
            opp = opponents[oi]
            opp_res = opp["resources"]
            features[offset + 0] = sum(opp_res.values()) / 20.0  # total resources
            features[offset + 1] = opp["food_track"] / 10.0
            features[offset + 2] = sum(opp["tools"]) / 12.0
            features[offset + 3] = opp["people"] / 10.0
            features[offset + 4] = opp["score"] / 200.0
            features[offset + 5] = opp["buildings_built"] / 10.0
            features[offset + 6] = len(opp.get("civ_card_details", [])) / 20.0
            features[offset + 7] = opp["food"] / 20.0
            # Score difference
            features[offset + 8] = (me["score"] - opp["score"]) / 100.0
            # Resource difference
            features[offset + 9] = (total_res - sum(opp_res.values())) / 20.0
        offset += OPP_FEATURES

    # ── Global features (3) ──────────────────────────────────────────
    features[offset + 0] = state["round"] / 20.0
    features[offset + 1] = state["num_players"] / 4.0
    features[offset + 2] = 1.0 if state.get("start_player") == player_idx else 0.0
    offset += GLOBAL_FEATURES

    # ── Building stack features (4 × 3) ──────────────────────────────
    for si, stack_info in enumerate(state.get("building_stacks", [])[:4]):
        base = offset + si * 3
        features[base + 0] = stack_info.get("size", 0) / 7.0
        tile = stack_info.get("top")
        if tile:
            features[base + 1] = 1.0  # has tile
            if hasattr(tile, 'fixed_vp') and tile.fixed_vp:
                features[base + 2] = tile.fixed_vp / 20.0
            elif hasattr(tile, 'count'):
                features[base + 2] = tile.count / 7.0
    offset += BUILDING_FEATURES

    # ── Civ card display features (4 × 2) ────────────────────────────
    civ_cards = state.get("civ_display_cards", [])
    for ci in range(min(4, len(civ_cards))):
        base = offset + ci * 2
        card = civ_cards[ci]
        if card is not None:
            features[base + 0] = 1.0  # has card
            if hasattr(card, 'symbol') and card.symbol:
                if card.symbol not in sym_counts:
                    features[base + 1] = 1.0  # new symbol = valuable
                else:
                    features[base + 1] = 0.3
            elif hasattr(card, 'multiplier') and card.multiplier:
                features[base + 1] = 0.7
    offset += CARD_FEATURES

    return features


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _res_val(resources: dict, resource: Resource) -> int:
    """Get resource count, handling both enum and string keys."""
    v = resources.get(resource, None)
    if v is not None:
        return v
    return resources.get(resource.value, 0)


def _count_symbols(player: dict) -> dict:
    counts = {}
    for cd in player.get("civ_card_details", []):
        s = cd.get("symbol")
        if s is not None:
            counts[s] = counts.get(s, 0) + 1
    return counts


def _count_multipliers(player: dict) -> dict:
    counts = {}
    for cd in player.get("civ_card_details", []):
        m = cd.get("multiplier")
        if m is not None:
            counts[m] = counts.get(m, 0) + 1
    return counts
