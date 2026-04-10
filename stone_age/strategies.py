"""
Stone Age (Doba Kamenná) – 9 advanced strategies.

1. CardCollector   – Aggressive civilization card collection (green set focus)
2. BuilderRush     – Maximize VP from buildings during the game
3. EngineBuilder   – Heavy early infrastructure investment, late-game payoff
4. MultiplierSpec  – Dynamically specialize in one sand card multiplier
5. FoodEngine      – Rush food track to max, never waste workers on hunting
6. Opportunist     – Contest-aware adaptive play, takes uncontested value
7. PeopleFirst     – Rush hut to 9-10 people ASAP, then exploit numbers
8. ToolsFirst      – Rush all tools to max (12), then exploit efficiency
9. BalancedEarly   – Evenly invest field+tools+hut, then exploit
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from stone_age.game_data import (
    BUILDING_LOCATIONS,
    CIV_CARD_LOCATIONS,
    GATHERING_RESOURCES,
    LOCATION_RESOURCE,
    MAX_FOOD_TRACK,
    RESOURCE_LOCATIONS,
    RESOURCE_PIPS,
    RESOURCE_VALUES,
    TRADEABLE_RESOURCES,
    BuildingTile,
    BuildingType,
    Location,
    MultiplierType,
    Resource,
)
from stone_age.strategy import (
    Strategy,
    _can_pay_flex,
    _make_flex_payment,
    _pay_cheapest,
    _pay_most_expensive,
    _player_resources,
)


# ─── Shared Helpers ───────────────────────────────────────────────────────────


def _me(state: dict, pi: int) -> dict:
    return state["players"][pi]


def _my_res(state: dict, pi: int) -> Dict[Resource, int]:
    return _player_resources(state, pi)


def _my_total_res(state: dict, pi: int) -> int:
    return sum(_me(state, pi)["resources"].values())


def _my_symbols(state: dict, pi: int) -> set:
    """Get set of green civ symbols this player has."""
    symbols = set()
    for cd in _me(state, pi).get("civ_card_details", []):
        s = cd.get("symbol")
        if s is not None:
            symbols.add(s)
    return symbols


def _my_multiplier_counts(state: dict, pi: int) -> Dict[MultiplierType, int]:
    """Count sand card multipliers this player has."""
    counts: Dict[MultiplierType, int] = {}
    for cd in _me(state, pi).get("civ_card_details", []):
        m = cd.get("multiplier")
        if m is not None:
            counts[m] = counts.get(m, 0) + 1
    return counts


def _card_at_slot(state: dict, slot_idx: int):
    """Get the civilization card at a display slot."""
    cards = state.get("civ_display_cards", [])
    if slot_idx < len(cards):
        return cards[slot_idx]
    return None


def _location_contested(state: dict, loc: Location, my_idx: int) -> bool:
    """Check if any other player already placed workers at this location."""
    for pi, placements in state.get("placements", {}).items():
        if pi != my_idx:
            loc_val = loc.value if isinstance(loc, Location) else loc
            if loc_val in placements:
                return True
    return False


def _optimal_tools(dice_total: int, resource: Resource,
                   available_tools: List[Tuple[int, int]]) -> List[int]:
    """Use tools only when they gain at least 1 extra resource."""
    divisor = RESOURCE_VALUES[resource]
    sorted_tools = sorted(available_tools, key=lambda t: t[1])
    used: List[int] = []
    running = dice_total
    for idx, value in sorted_tools:
        new_total = running + value
        if new_total // divisor > running // divisor:
            used.append(idx)
            running = new_total
    return used


# ═══════════════════════════════════════════════════════════════════════════════
#  1. CardCollector
# ═══════════════════════════════════════════════════════════════════════════════


class CardCollector(Strategy):
    """
    Aggressively collects civilization cards.
    Prioritizes cheap card slots, targets all 8 green symbols for max set scoring.
    Gathers just enough resources to afford cards.
    """

    def choose_placement(self, state, pi, available):
        me = _me(state, pi)
        res = _my_res(state, pi)
        total_res = sum(res.values())
        food_track = me["food_track"]
        my_syms = _my_symbols(state, pi)

        best = (-999.0, available[0][0], available[0][1])

        for loc, mn, mx in available:
            score, num = 0.0, mn

            # ── Civilization cards: TOP PRIORITY ──
            if loc in CIV_CARD_LOCATIONS:
                slot_idx = CIV_CARD_LOCATIONS.index(loc)
                cost = slot_idx + 1
                card = _card_at_slot(state, slot_idx)

                if total_res >= cost:
                    score = 30.0 - cost * 2  # slot1=28, slot2=26, slot3=24, slot4=22
                    if card:
                        # Huge bonus for new green symbol
                        if hasattr(card, 'symbol') and card.symbol and card.symbol not in my_syms:
                            score += 10.0
                        elif hasattr(card, 'symbol') and card.symbol:
                            score += 3.0  # duplicate still okay
                        if hasattr(card, 'multiplier') and card.multiplier:
                            score += 4.0
                else:
                    score = 8.0 - cost  # might afford after gathering

            # ── Field: moderate priority for food security ──
            elif loc == Location.FIELD:
                score = 15.0 - food_track * 2 if food_track < 5 else 3.0

            # ── Tool maker: low-moderate ──
            elif loc == Location.TOOL_MAKER:
                tools_total = sum(me["tools"])
                score = 10.0 - tools_total if tools_total < 4 else 2.0

            # ── Hut: low priority ──
            elif loc == Location.HUT:
                score = 8.0 if me["people"] < 7 else 1.0
                num = 2

            # ── Resource gathering: just enough for cards ──
            elif loc in RESOURCE_LOCATIONS:
                resource = LOCATION_RESOURCE[loc]
                if resource == Resource.FOOD:
                    food_need = me["people"] - food_track
                    score = 4.0 + (3.0 if me["food"] < food_need else 0)
                    num = max(mn, min(mx, food_need))
                else:
                    # Prefer cheap resources (wood/brick) since cards cost any type
                    value = RESOURCE_VALUES[resource]
                    num = max(mn, min(mx, 2))  # small teams
                    score = 8.0 + (7 - value) * 0.5  # cheaper = better for card payments
                    # But also gather some expensive ones for buildings
                    if total_res < 4:
                        score += 3.0

            # ── Buildings: low priority ──
            elif loc in BUILDING_LOCATIONS:
                idx = BUILDING_LOCATIONS.index(loc)
                tile = state["building_stacks"][idx].get("top") if idx < len(state["building_stacks"]) else None
                if tile and self._can_afford_tile(tile, res):
                    score = 10.0
                else:
                    score = 2.0

            if score > best[0]:
                best = (score, loc, num)

        self.think(f"card_collector: {best[1].value}×{best[2]} (score={best[0]:.1f})")
        return best[1], best[2]

    def _can_afford_tile(self, tile, res):
        if tile.building_type == BuildingType.FIXED:
            return all(res.get(r, 0) >= n for r, n in tile.cost.items())
        elif tile.building_type == BuildingType.FLEXIBLE:
            return _can_pay_flex(res, tile.count, tile.min_types)
        elif tile.building_type == BuildingType.ANY:
            return sum(res.values()) > 0
        return False

    def choose_tools(self, state, pi, dice_total, resource, available_tools):
        return _optimal_tools(dice_total, resource, available_tools)

    def choose_building_payment(self, state, pi, tile):
        res = _my_res(state, pi)
        if tile.building_type == BuildingType.FIXED:
            return tile.cost if all(res.get(r, 0) >= n for r, n in tile.cost.items()) else None
        elif tile.building_type == BuildingType.FLEXIBLE:
            return _make_flex_payment(res, tile.count, tile.min_types, maximize_vp=True)
        elif tile.building_type == BuildingType.ANY:
            total = sum(res.values())
            return _pay_most_expensive(res, min(7, total)) if total > 0 else None
        return None

    def choose_card_payment(self, state, pi, cost):
        return _pay_cheapest(_my_res(state, pi), cost)

    def choose_resources(self, state, pi, count):
        # Take cheapest resources (for card payments)
        return {Resource.WOOD: count}

    def choose_feed_resources(self, state, pi, food_needed):
        return _pay_cheapest(_my_res(state, pi), food_needed) or {}


# ═══════════════════════════════════════════════════════════════════════════════
#  2. BuilderRush
# ═══════════════════════════════════════════════════════════════════════════════


class BuilderRush(Strategy):
    """
    Maximizes VP from buildings. Gathers diverse resources, builds every round.
    Buildings are scored immediately → high 'during game' VP.
    """

    def choose_placement(self, state, pi, available):
        me = _me(state, pi)
        res = _my_res(state, pi)
        total_res = sum(res.values())
        food_track = me["food_track"]

        best = (-999.0, available[0][0], available[0][1])

        for loc, mn, mx in available:
            score, num = 0.0, mn

            # ── Buildings: TOP PRIORITY when affordable ──
            if loc in BUILDING_LOCATIONS:
                idx = BUILDING_LOCATIONS.index(loc)
                si = state["building_stacks"][idx] if idx < len(state["building_stacks"]) else {}
                tile = si.get("top")
                if tile:
                    if tile.building_type == BuildingType.FIXED:
                        if all(res.get(r, 0) >= n for r, n in tile.cost.items()):
                            score = 25.0 + (tile.fixed_vp or 0) * 0.3
                        else:
                            missing = sum(max(0, n - res.get(r, 0)) for r, n in tile.cost.items())
                            score = 8.0 - missing * 2 if missing <= 3 else 1.0
                    elif tile.building_type == BuildingType.FLEXIBLE:
                        if _can_pay_flex(res, tile.count, tile.min_types):
                            payment = _make_flex_payment(res, tile.count, tile.min_types, True)
                            vp = sum(RESOURCE_PIPS[r] * n for r, n in payment.items()) if payment else 0
                            score = 24.0 + vp * 0.2
                        else:
                            score = 5.0
                    elif tile.building_type == BuildingType.ANY:
                        if total_res >= 3:
                            score = 22.0 + min(7, total_res) * 0.8
                        else:
                            score = 4.0

            # ── Resource gathering: diverse for buildings ──
            elif loc in RESOURCE_LOCATIONS:
                resource = LOCATION_RESOURCE[loc]
                if resource == Resource.FOOD:
                    food_need = me["people"] - food_track
                    score = 5.0 + (3.0 if me["food"] < food_need * 2 else 0)
                    num = max(mn, min(mx, max(2, food_need)))
                else:
                    # Prioritize what buildings need
                    need = self._building_need(resource, state)
                    diversity = max(0, 4 - res.get(resource, 0)) * 0.8
                    value = RESOURCE_VALUES[resource]
                    num = max(mn, min(mx, 3))
                    score = 12.0 + need * 2 + diversity + (value - 3) * 0.3

            # ── Field: moderate ──
            elif loc == Location.FIELD:
                score = 16.0 - food_track * 2 if food_track < 5 else 4.0

            # ── Tool maker: helps gathering ──
            elif loc == Location.TOOL_MAKER:
                tools = sum(me["tools"])
                score = 14.0 - tools * 1.5 if tools < 6 else 3.0

            # ── Hut ──
            elif loc == Location.HUT:
                score = 10.0 if me["people"] < 7 else 2.0
                num = 2

            # ── Civ cards: low-moderate (take builder cards!) ──
            elif loc in CIV_CARD_LOCATIONS:
                slot_idx = CIV_CARD_LOCATIONS.index(loc)
                cost = slot_idx + 1
                card = _card_at_slot(state, slot_idx)
                if total_res >= cost:
                    score = 9.0 - cost
                    if card and hasattr(card, 'multiplier') and card.multiplier == MultiplierType.BUILDER:
                        score += 8.0  # builder cards are gold for us
                    elif card and hasattr(card, 'symbol') and card.symbol:
                        score += 2.0
                else:
                    score = 0.0

            if score > best[0]:
                best = (score, loc, num)

        self.think(f"builder_rush: {best[1].value}×{best[2]} (score={best[0]:.1f})")
        return best[1], best[2]

    def _building_need(self, resource, state):
        """How much do visible buildings need this resource?"""
        need = 0.0
        for si in state.get("building_stacks", []):
            tile = si.get("top")
            if tile and tile.building_type == BuildingType.FIXED and tile.cost:
                need += tile.cost.get(resource, 0) * 1.5
        return min(need, 5.0)

    def choose_tools(self, state, pi, dice_total, resource, available_tools):
        return _optimal_tools(dice_total, resource, available_tools)

    def choose_building_payment(self, state, pi, tile):
        res = _my_res(state, pi)
        if tile.building_type == BuildingType.FIXED:
            return tile.cost if all(res.get(r, 0) >= n for r, n in tile.cost.items()) else None
        elif tile.building_type == BuildingType.FLEXIBLE:
            return _make_flex_payment(res, tile.count, tile.min_types, maximize_vp=True)
        elif tile.building_type == BuildingType.ANY:
            total = sum(res.values())
            return _pay_most_expensive(res, min(7, total)) if total > 0 else None
        return None

    def choose_card_payment(self, state, pi, cost):
        return _pay_cheapest(_my_res(state, pi), cost)

    def choose_resources(self, state, pi, count):
        # Diversify resources for buildings
        res = _my_res(state, pi)
        result: Dict[Resource, int] = {}
        for _ in range(count):
            best_r = min(GATHERING_RESOURCES, key=lambda r: res.get(r, 0) + result.get(r, 0))
            result[best_r] = result.get(best_r, 0) + 1
        return result

    def choose_feed_resources(self, state, pi, food_needed):
        return _pay_cheapest(_my_res(state, pi), food_needed) or {}


# ═══════════════════════════════════════════════════════════════════════════════
#  3. EngineBuilder
# ═══════════════════════════════════════════════════════════════════════════════


class EngineBuilder(Strategy):
    """
    Phase 1 (rounds 1-5): invest in field, tools, hut → build economic engine.
    Phase 2 (rounds 6+): exploit engine for expensive resources, buildings, cards.
    """

    def choose_placement(self, state, pi, available):
        me = _me(state, pi)
        res = _my_res(state, pi)
        total_res = sum(res.values())
        round_num = state["round"]
        food_track = me["food_track"]
        tools = me["tools"]
        tools_total = sum(tools)
        people = me["people"]

        early = round_num <= 5
        best = (-999.0, available[0][0], available[0][1])

        for loc, mn, mx in available:
            score, num = 0.0, mn

            if loc == Location.FIELD:
                if early:
                    score = 30.0 - food_track * 3 if food_track < 5 else 8.0
                else:
                    score = 12.0 - food_track if food_track < 8 else 2.0

            elif loc == Location.TOOL_MAKER:
                if early:
                    score = 28.0 - tools_total * 2 if tools_total < 6 else 5.0
                else:
                    score = 10.0 - tools_total if tools_total < 9 else 2.0

            elif loc == Location.HUT:
                num = 2
                if early:
                    score = 25.0 - people * 2 if people < 8 else 3.0
                else:
                    score = 8.0 if people < 9 else 1.0

            elif loc in RESOURCE_LOCATIONS:
                resource = LOCATION_RESOURCE[loc]
                if resource == Resource.FOOD:
                    food_need = people - food_track
                    score = 4.0 + (4.0 if me["food"] < food_need * 2 else 0)
                    num = max(mn, min(mx, max(2, food_need)))
                else:
                    value = RESOURCE_VALUES[resource]
                    num = max(mn, min(mx, 3))
                    if early:
                        # Phase 1: minimal gathering, just enough
                        score = 6.0 + (3 - value) * 0.5
                    else:
                        # Phase 2: go for expensive resources!
                        avg = (3.5 * num + tools_total * 0.4) / value
                        score = 14.0 + avg * 1.5 + (value - 3) * 1.5
                        # Diversity bonus
                        score += max(0, 3 - res.get(resource, 0)) * 0.5

            elif loc in BUILDING_LOCATIONS:
                if early:
                    score = 2.0  # skip buildings early
                else:
                    idx = BUILDING_LOCATIONS.index(loc)
                    si = state["building_stacks"][idx] if idx < len(state["building_stacks"]) else {}
                    tile = si.get("top")
                    if tile:
                        score = self._score_building(tile, res, total_res)
                    else:
                        score = 0.0

            elif loc in CIV_CARD_LOCATIONS:
                slot_idx = CIV_CARD_LOCATIONS.index(loc)
                cost = slot_idx + 1
                card = _card_at_slot(state, slot_idx)
                if early:
                    # Only take slot 1 if cheap and good card
                    if cost <= 1 and total_res >= 1:
                        score = 12.0
                    else:
                        score = 2.0
                else:
                    if total_res >= cost:
                        score = 16.0 - cost * 1.5
                        if card and hasattr(card, 'multiplier') and card.multiplier:
                            score += 3.0
                        if card and hasattr(card, 'symbol') and card.symbol:
                            if card.symbol not in _my_symbols(state, pi):
                                score += 4.0
                    else:
                        score = 2.0

            if score > best[0]:
                best = (score, loc, num)

        phase = "invest" if early else "exploit"
        self.think(f"engine[{phase}]: {best[1].value}×{best[2]} (score={best[0]:.1f})")
        return best[1], best[2]

    def _score_building(self, tile, res, total_res):
        if tile.building_type == BuildingType.FIXED:
            if all(res.get(r, 0) >= n for r, n in tile.cost.items()):
                return 18.0 + (tile.fixed_vp or 0) * 0.3
            return 4.0
        elif tile.building_type == BuildingType.FLEXIBLE:
            if _can_pay_flex(res, tile.count, tile.min_types):
                return 17.0
            return 3.0
        elif tile.building_type == BuildingType.ANY:
            if total_res >= 3:
                return 16.0 + min(7, total_res) * 0.5
            return 3.0
        return 5.0

    def choose_tools(self, state, pi, dice_total, resource, available_tools):
        return _optimal_tools(dice_total, resource, available_tools)

    def choose_building_payment(self, state, pi, tile):
        res = _my_res(state, pi)
        if tile.building_type == BuildingType.FIXED:
            return tile.cost if all(res.get(r, 0) >= n for r, n in tile.cost.items()) else None
        elif tile.building_type == BuildingType.FLEXIBLE:
            return _make_flex_payment(res, tile.count, tile.min_types, maximize_vp=True)
        elif tile.building_type == BuildingType.ANY:
            total = sum(res.values())
            return _pay_most_expensive(res, min(7, total)) if total > 0 else None
        return None

    def choose_card_payment(self, state, pi, cost):
        return _pay_cheapest(_my_res(state, pi), cost)

    def choose_resources(self, state, pi, count):
        res = _my_res(state, pi)
        result: Dict[Resource, int] = {}
        for _ in range(count):
            best_r = min(GATHERING_RESOURCES, key=lambda r: res.get(r, 0) + result.get(r, 0))
            result[best_r] = result.get(best_r, 0) + 1
        return result

    def choose_feed_resources(self, state, pi, food_needed):
        return _pay_cheapest(_my_res(state, pi), food_needed) or {}


# ═══════════════════════════════════════════════════════════════════════════════
#  4. MultiplierSpecialist
# ═══════════════════════════════════════════════════════════════════════════════


class MultiplierSpecialist(Strategy):
    """
    Dynamically picks one multiplier type and maximizes both:
      - Number of matching sand cards
      - The value being multiplied (food_track / tools / buildings / people)
    Falls back to balanced play when no clear specialization.
    """

    def __init__(self, name: str, seed=None):
        super().__init__(name, seed)
        self._target: Optional[MultiplierType] = None

    def _pick_target(self, state: dict, pi: int) -> MultiplierType:
        """Pick specialization based on what we have + what's available."""
        if self._target:
            return self._target

        counts = _my_multiplier_counts(state, pi)
        if counts:
            # Specialize in what we have most of
            self._target = max(counts, key=counts.get)
            return self._target

        # Check display for available multiplier cards
        for i in range(4):
            card = _card_at_slot(state, i)
            if card and hasattr(card, 'multiplier') and card.multiplier:
                self._target = card.multiplier
                return self._target

        # Default: farmer (food track is easy to build)
        self._target = MultiplierType.FARMER
        return self._target

    def choose_placement(self, state, pi, available):
        target = self._pick_target(state, pi)
        me = _me(state, pi)
        res = _my_res(state, pi)
        total_res = sum(res.values())
        food_track = me["food_track"]
        tools_total = sum(me["tools"])
        people = me["people"]

        best = (-999.0, available[0][0], available[0][1])

        for loc, mn, mx in available:
            score, num = 0.0, mn

            # ── Civ cards: HIGH priority for matching multiplier ──
            if loc in CIV_CARD_LOCATIONS:
                slot_idx = CIV_CARD_LOCATIONS.index(loc)
                cost = slot_idx + 1
                card = _card_at_slot(state, slot_idx)
                if total_res >= cost:
                    score = 12.0 - cost * 1.5
                    if card and hasattr(card, 'multiplier') and card.multiplier == target:
                        score += 15.0  # HUGE bonus for matching card
                    elif card and hasattr(card, 'multiplier') and card.multiplier:
                        score += 3.0
                    elif card and hasattr(card, 'symbol') and card.symbol:
                        if card.symbol not in _my_symbols(state, pi):
                            score += 4.0
                        else:
                            score += 1.0
                else:
                    score = 1.0

            # ── Multiplier value boosters ──
            elif loc == Location.FIELD:
                if target == MultiplierType.FARMER:
                    score = 28.0 - food_track * 2  # always valuable for farmer
                else:
                    score = 15.0 - food_track * 2 if food_track < 5 else 3.0

            elif loc == Location.TOOL_MAKER:
                if target == MultiplierType.TOOL_MAKER:
                    score = 28.0 - tools_total * 1.5
                else:
                    score = 14.0 - tools_total * 1.5 if tools_total < 6 else 3.0

            elif loc == Location.HUT:
                num = 2
                if target == MultiplierType.SHAMAN:
                    score = 25.0 - people * 1.5  # always grow for shaman
                else:
                    score = 10.0 if people < 7 else 2.0

            # ── Buildings ──
            elif loc in BUILDING_LOCATIONS:
                idx = BUILDING_LOCATIONS.index(loc)
                si = state["building_stacks"][idx] if idx < len(state["building_stacks"]) else {}
                tile = si.get("top")
                if target == MultiplierType.BUILDER:
                    # Builders want to build as much as possible
                    if tile and self._can_afford(tile, res):
                        score = 25.0
                    elif tile:
                        score = 8.0
                    else:
                        score = 0.0
                else:
                    if tile and self._can_afford(tile, res):
                        score = 13.0
                    else:
                        score = 3.0

            # ── Resource gathering ──
            elif loc in RESOURCE_LOCATIONS:
                resource = LOCATION_RESOURCE[loc]
                if resource == Resource.FOOD:
                    if target == MultiplierType.FARMER and food_track >= 6:
                        score = 1.0  # farmer doesn't need to hunt
                    else:
                        food_need = people - food_track
                        score = 5.0 + (3.0 if me["food"] < food_need * 2 else 0)
                    num = max(mn, min(mx, max(2, people - food_track)))
                else:
                    value = RESOURCE_VALUES[resource]
                    num = max(mn, min(mx, 3))
                    score = 10.0 + (value - 3) * 0.5
                    score += max(0, 3 - res.get(resource, 0)) * 0.5

            if score > best[0]:
                best = (score, loc, num)

        self.think(f"specialist[{target.value}]: {best[1].value}×{best[2]} (score={best[0]:.1f})")
        return best[1], best[2]

    def _can_afford(self, tile, res):
        if tile.building_type == BuildingType.FIXED:
            return all(res.get(r, 0) >= n for r, n in tile.cost.items())
        elif tile.building_type == BuildingType.FLEXIBLE:
            return _can_pay_flex(res, tile.count, tile.min_types)
        elif tile.building_type == BuildingType.ANY:
            return sum(res.values()) > 0
        return False

    def choose_tools(self, state, pi, dice_total, resource, available_tools):
        return _optimal_tools(dice_total, resource, available_tools)

    def choose_building_payment(self, state, pi, tile):
        res = _my_res(state, pi)
        if tile.building_type == BuildingType.FIXED:
            return tile.cost if all(res.get(r, 0) >= n for r, n in tile.cost.items()) else None
        elif tile.building_type == BuildingType.FLEXIBLE:
            return _make_flex_payment(res, tile.count, tile.min_types, maximize_vp=True)
        elif tile.building_type == BuildingType.ANY:
            total = sum(res.values())
            return _pay_most_expensive(res, min(7, total)) if total > 0 else None
        return None

    def choose_card_payment(self, state, pi, cost):
        return _pay_cheapest(_my_res(state, pi), cost)

    def choose_resources(self, state, pi, count):
        res = _my_res(state, pi)
        result: Dict[Resource, int] = {}
        for _ in range(count):
            best_r = min(GATHERING_RESOURCES, key=lambda r: res.get(r, 0) + result.get(r, 0))
            result[best_r] = result.get(best_r, 0) + 1
        return result

    def choose_feed_resources(self, state, pi, food_needed):
        return _pay_cheapest(_my_res(state, pi), food_needed) or {}


# ═══════════════════════════════════════════════════════════════════════════════
#  5. FoodEngine
# ═══════════════════════════════════════════════════════════════════════════════


class FoodEngine(Strategy):
    """
    Rushes food track to max (10).
    Never wastes workers on hunting → all workers productive.
    Pairs well with Farmer multiplier cards.
    """

    def choose_placement(self, state, pi, available):
        me = _me(state, pi)
        res = _my_res(state, pi)
        total_res = sum(res.values())
        food_track = me["food_track"]
        people = me["people"]

        best = (-999.0, available[0][0], available[0][1])

        for loc, mn, mx in available:
            score, num = 0.0, mn

            # ── Field: SUPREME PRIORITY until maxed ──
            if loc == Location.FIELD:
                if food_track < MAX_FOOD_TRACK:
                    score = 35.0 - food_track * 2
                else:
                    score = 1.0

            # ── Tool maker: good investment ──
            elif loc == Location.TOOL_MAKER:
                tools_total = sum(me["tools"])
                score = 18.0 - tools_total * 1.5 if tools_total < 6 else 3.0

            # ── Hut: more people = more actions ──
            elif loc == Location.HUT:
                num = 2
                # More people is great when food track covers feeding
                if food_track >= people - 1:
                    score = 16.0 if people < 8 else 5.0
                else:
                    score = 8.0 if people < 7 else 2.0

            # ── Civ cards ──
            elif loc in CIV_CARD_LOCATIONS:
                slot_idx = CIV_CARD_LOCATIONS.index(loc)
                cost = slot_idx + 1
                card = _card_at_slot(state, slot_idx)
                if total_res >= cost:
                    score = 14.0 - cost * 1.5
                    if card and hasattr(card, 'multiplier') and card.multiplier == MultiplierType.FARMER:
                        score += 10.0  # farmer cards are perfect for us
                    elif card and hasattr(card, 'multiplier') and card.multiplier:
                        score += 3.0
                    elif card and hasattr(card, 'symbol') and card.symbol:
                        if card.symbol not in _my_symbols(state, pi):
                            score += 4.0
                else:
                    score = 1.0

            # ── Resource gathering: NEVER HUNT ──
            elif loc in RESOURCE_LOCATIONS:
                resource = LOCATION_RESOURCE[loc]
                if resource == Resource.FOOD:
                    # Only hunt if absolutely desperate
                    if me["food"] == 0 and food_track < people:
                        score = 5.0
                        num = max(mn, min(mx, people - food_track))
                    else:
                        score = -5.0  # avoid hunting
                        num = mn
                else:
                    value = RESOURCE_VALUES[resource]
                    num = max(mn, min(mx, 3))
                    score = 12.0 + (value - 3) * 0.8
                    score += max(0, 3 - res.get(resource, 0)) * 0.5

            # ── Buildings ──
            elif loc in BUILDING_LOCATIONS:
                idx = BUILDING_LOCATIONS.index(loc)
                si = state["building_stacks"][idx] if idx < len(state["building_stacks"]) else {}
                tile = si.get("top")
                if tile:
                    if tile.building_type == BuildingType.FIXED and all(
                        res.get(r, 0) >= n for r, n in tile.cost.items()
                    ):
                        score = 14.0 + (tile.fixed_vp or 0) * 0.2
                    elif tile.building_type == BuildingType.FLEXIBLE and _can_pay_flex(
                        res, tile.count, tile.min_types
                    ):
                        score = 13.0
                    elif tile.building_type == BuildingType.ANY and total_res >= 3:
                        score = 12.0 + min(7, total_res) * 0.4
                    else:
                        score = 3.0
                else:
                    score = 0.0

            if score > best[0]:
                best = (score, loc, num)

        self.think(f"food_engine: {best[1].value}×{best[2]} (ft={food_track}, score={best[0]:.1f})")
        return best[1], best[2]

    def choose_tools(self, state, pi, dice_total, resource, available_tools):
        return _optimal_tools(dice_total, resource, available_tools)

    def choose_building_payment(self, state, pi, tile):
        res = _my_res(state, pi)
        if tile.building_type == BuildingType.FIXED:
            return tile.cost if all(res.get(r, 0) >= n for r, n in tile.cost.items()) else None
        elif tile.building_type == BuildingType.FLEXIBLE:
            return _make_flex_payment(res, tile.count, tile.min_types, maximize_vp=True)
        elif tile.building_type == BuildingType.ANY:
            total = sum(res.values())
            return _pay_most_expensive(res, min(7, total)) if total > 0 else None
        return None

    def choose_card_payment(self, state, pi, cost):
        return _pay_cheapest(_my_res(state, pi), cost)

    def choose_resources(self, state, pi, count):
        # Diversify
        res = _my_res(state, pi)
        result: Dict[Resource, int] = {}
        for _ in range(count):
            best_r = min(GATHERING_RESOURCES, key=lambda r: res.get(r, 0) + result.get(r, 0))
            result[best_r] = result.get(best_r, 0) + 1
        return result

    def choose_feed_resources(self, state, pi, food_needed):
        return _pay_cheapest(_my_res(state, pi), food_needed) or {}


# ═══════════════════════════════════════════════════════════════════════════════
#  6. Opportunist
# ═══════════════════════════════════════════════════════════════════════════════


class Opportunist(Strategy):
    """
    Contest-aware adaptive play.
    Takes the highest-value UNCONTESTED location.
    Adapts between cards, buildings, and resources based on what's available.
    """

    def choose_placement(self, state, pi, available):
        me = _me(state, pi)
        res = _my_res(state, pi)
        total_res = sum(res.values())
        food_track = me["food_track"]
        tools_total = sum(me["tools"])
        people = me["people"]

        best = (-999.0, available[0][0], available[0][1])

        for loc, mn, mx in available:
            score, num = 0.0, mn

            # Base scoring (similar to greedy but with contest adjustment)
            if loc == Location.FIELD:
                score = 18.0 - food_track * 2 if food_track < 6 else 3.0

            elif loc == Location.TOOL_MAKER:
                score = 16.0 - tools_total * 1.5 if tools_total < 6 else 3.0

            elif loc == Location.HUT:
                num = 2
                score = 14.0 if people < 7 else 3.0

            elif loc in CIV_CARD_LOCATIONS:
                slot_idx = CIV_CARD_LOCATIONS.index(loc)
                cost = slot_idx + 1
                card = _card_at_slot(state, slot_idx)
                if total_res >= cost:
                    score = 15.0 - cost * 1.5
                    if card and hasattr(card, 'symbol') and card.symbol:
                        if card.symbol not in _my_symbols(state, pi):
                            score += 5.0
                    if card and hasattr(card, 'multiplier') and card.multiplier:
                        score += 3.0
                else:
                    score = 1.0

            elif loc in RESOURCE_LOCATIONS:
                resource = LOCATION_RESOURCE[loc]
                if resource == Resource.FOOD:
                    food_need = people - food_track
                    score = 5.0 + (3.0 if me["food"] < food_need * 2 else 0)
                    num = max(mn, min(mx, max(2, food_need)))
                else:
                    value = RESOURCE_VALUES[resource]
                    num = max(mn, min(mx, 3))
                    score = 10.0 + (value - 3) * 0.5
                    # Diversity bonus
                    score += max(0, 4 - res.get(resource, 0)) * 0.8
                    # Resource area contest: check remaining capacity
                    # More capacity available = less contested
                    total_there = 0
                    for other_pi, other_places in state.get("placements", {}).items():
                        if other_pi != pi:
                            loc_val = loc.value
                            total_there += other_places.get(loc_val, 0)
                    if total_there > 0:
                        score -= total_there * 1.0  # penalty for crowded areas

            elif loc in BUILDING_LOCATIONS:
                idx = BUILDING_LOCATIONS.index(loc)
                si = state["building_stacks"][idx] if idx < len(state["building_stacks"]) else {}
                tile = si.get("top")
                if tile:
                    if self._can_afford(tile, res):
                        score = 14.0
                        if tile.building_type == BuildingType.FIXED:
                            score += (tile.fixed_vp or 0) * 0.2
                    else:
                        score = 3.0
                else:
                    score = 0.0

            # ── Contest adjustment: BONUS for uncontested exclusive locations ──
            if loc in (Location.FIELD, Location.TOOL_MAKER, Location.HUT):
                # These are exclusive → being first here is valuable
                score += 3.0  # bonus for grabbing exclusive spots

            if score > best[0]:
                best = (score, loc, num)

        self.think(f"opportunist: {best[1].value}×{best[2]} (score={best[0]:.1f})")
        return best[1], best[2]

    def _can_afford(self, tile, res):
        if tile.building_type == BuildingType.FIXED:
            return all(res.get(r, 0) >= n for r, n in tile.cost.items())
        elif tile.building_type == BuildingType.FLEXIBLE:
            return _can_pay_flex(res, tile.count, tile.min_types)
        elif tile.building_type == BuildingType.ANY:
            return sum(res.values()) > 0
        return False

    def choose_tools(self, state, pi, dice_total, resource, available_tools):
        return _optimal_tools(dice_total, resource, available_tools)

    def choose_building_payment(self, state, pi, tile):
        res = _my_res(state, pi)
        if tile.building_type == BuildingType.FIXED:
            return tile.cost if all(res.get(r, 0) >= n for r, n in tile.cost.items()) else None
        elif tile.building_type == BuildingType.FLEXIBLE:
            return _make_flex_payment(res, tile.count, tile.min_types, maximize_vp=True)
        elif tile.building_type == BuildingType.ANY:
            total = sum(res.values())
            return _pay_most_expensive(res, min(7, total)) if total > 0 else None
        return None

    def choose_card_payment(self, state, pi, cost):
        return _pay_cheapest(_my_res(state, pi), cost)

    def choose_resources(self, state, pi, count):
        res = _my_res(state, pi)
        result: Dict[Resource, int] = {}
        for _ in range(count):
            best_r = min(GATHERING_RESOURCES, key=lambda r: res.get(r, 0) + result.get(r, 0))
            result[best_r] = result.get(best_r, 0) + 1
        return result

    def choose_feed_resources(self, state, pi, food_needed):
        return _pay_cheapest(_my_res(state, pi), food_needed) or {}


# ═══════════════════════════════════════════════════════════════════════════════
#  7. PeopleFirst
# ═══════════════════════════════════════════════════════════════════════════════


class PeopleFirst(Strategy):
    """
    Rush hut to 9-10 people ASAP. More people = more actions per round.
    Accepts higher food cost in exchange for action economy.
    After reaching target population, shifts to resource gathering + buildings + cards.
    """

    def choose_placement(self, state, pi, available):
        me = _me(state, pi)
        res = _my_res(state, pi)
        total_res = sum(res.values())
        food_track = me["food_track"]
        tools_total = sum(me["tools"])
        people = me["people"]
        growing = people < 9  # growth phase

        best = (-999.0, available[0][0], available[0][1])

        for loc, mn, mx in available:
            score, num = 0.0, mn

            # ── Hut: SUPREME during growth ──
            if loc == Location.HUT:
                num = 2
                if growing:
                    score = 35.0 - people * 2  # people 5→25, 6→23, 7→21, 8→19
                else:
                    score = 5.0 if people < 10 else 1.0

            # ── Field: needed to feed growing tribe ──
            elif loc == Location.FIELD:
                if growing:
                    # Field is critical: more people = more food needed
                    score = 22.0 - food_track * 2 if food_track < 6 else 5.0
                else:
                    score = 12.0 - food_track * 1.5 if food_track < 8 else 3.0

            # ── Tool maker: secondary during growth ──
            elif loc == Location.TOOL_MAKER:
                if growing:
                    score = 12.0 - tools_total if tools_total < 4 else 3.0
                else:
                    score = 16.0 - tools_total * 1.5 if tools_total < 8 else 3.0

            # ── Resource gathering ──
            elif loc in RESOURCE_LOCATIONS:
                resource = LOCATION_RESOURCE[loc]
                if resource == Resource.FOOD:
                    food_need = people - food_track
                    if growing and me["food"] < food_need * 3:
                        score = 10.0  # need food to sustain growth
                        num = max(mn, min(mx, max(3, food_need)))
                    else:
                        score = 4.0
                        num = max(mn, min(mx, 2))
                else:
                    value = RESOURCE_VALUES[resource]
                    # After growth phase: full exploitation with many workers
                    if not growing:
                        num = max(mn, min(mx, 4))  # send lots of workers
                        score = 14.0 + (value - 3) * 0.8
                    else:
                        num = max(mn, min(mx, 2))
                        score = 8.0 + (value - 3) * 0.5
                    score += max(0, 3 - res.get(resource, 0)) * 0.5

            # ── Buildings ──
            elif loc in BUILDING_LOCATIONS:
                idx = BUILDING_LOCATIONS.index(loc)
                si = state["building_stacks"][idx] if idx < len(state["building_stacks"]) else {}
                tile = si.get("top")
                if tile and self._can_afford(tile, res):
                    if not growing:
                        score = 16.0
                    else:
                        score = 10.0
                else:
                    score = 2.0

            # ── Civ cards ──
            elif loc in CIV_CARD_LOCATIONS:
                slot_idx = CIV_CARD_LOCATIONS.index(loc)
                cost = slot_idx + 1
                card = _card_at_slot(state, slot_idx)
                if total_res >= cost:
                    score = 13.0 - cost * 1.5
                    if card and hasattr(card, 'multiplier') and card.multiplier == MultiplierType.SHAMAN:
                        score += 8.0  # shaman cards multiply our many people!
                    elif card and hasattr(card, 'symbol') and card.symbol:
                        if card.symbol not in _my_symbols(state, pi):
                            score += 4.0
                    elif card and hasattr(card, 'multiplier') and card.multiplier:
                        score += 2.0
                else:
                    score = 1.0

            if score > best[0]:
                best = (score, loc, num)

        phase = "grow" if growing else "exploit"
        self.think(f"people_first[{phase},ppl={people}]: {best[1].value}×{best[2]} ({best[0]:.1f})")
        return best[1], best[2]

    def _can_afford(self, tile, res):
        if tile.building_type == BuildingType.FIXED:
            return all(res.get(r, 0) >= n for r, n in tile.cost.items())
        elif tile.building_type == BuildingType.FLEXIBLE:
            return _can_pay_flex(res, tile.count, tile.min_types)
        elif tile.building_type == BuildingType.ANY:
            return sum(res.values()) > 0
        return False

    def choose_tools(self, state, pi, dice_total, resource, available_tools):
        return _optimal_tools(dice_total, resource, available_tools)

    def choose_building_payment(self, state, pi, tile):
        res = _my_res(state, pi)
        if tile.building_type == BuildingType.FIXED:
            return tile.cost if all(res.get(r, 0) >= n for r, n in tile.cost.items()) else None
        elif tile.building_type == BuildingType.FLEXIBLE:
            return _make_flex_payment(res, tile.count, tile.min_types, maximize_vp=True)
        elif tile.building_type == BuildingType.ANY:
            total = sum(res.values())
            return _pay_most_expensive(res, min(7, total)) if total > 0 else None
        return None

    def choose_card_payment(self, state, pi, cost):
        return _pay_cheapest(_my_res(state, pi), cost)

    def choose_resources(self, state, pi, count):
        res = _my_res(state, pi)
        result: Dict[Resource, int] = {}
        for _ in range(count):
            best_r = min(GATHERING_RESOURCES, key=lambda r: res.get(r, 0) + result.get(r, 0))
            result[best_r] = result.get(best_r, 0) + 1
        return result

    def choose_feed_resources(self, state, pi, food_needed):
        return _pay_cheapest(_my_res(state, pi), food_needed) or {}


# ═══════════════════════════════════════════════════════════════════════════════
#  8. ToolsFirst
# ═══════════════════════════════════════════════════════════════════════════════


class ToolsFirst(Strategy):
    """
    Rush tool maker every round until all 3 tools are at max (total=12).
    Fewer workers but each gathering action is far more efficient.
    Then exploit with precise high-value gathering.
    """

    def choose_placement(self, state, pi, available):
        me = _me(state, pi)
        res = _my_res(state, pi)
        total_res = sum(res.values())
        food_track = me["food_track"]
        tools = me["tools"]
        tools_total = sum(tools)
        people = me["people"]
        investing = tools_total < 10  # tool investment phase

        best = (-999.0, available[0][0], available[0][1])

        for loc, mn, mx in available:
            score, num = 0.0, mn

            # ── Tool maker: SUPREME during investment ──
            if loc == Location.TOOL_MAKER:
                if investing:
                    score = 35.0 - tools_total * 2  # tt=0→35, 3→29, 6→23, 9→17
                else:
                    score = 8.0 if tools_total < 12 else 1.0

            # ── Field: needed for food stability ──
            elif loc == Location.FIELD:
                if investing:
                    score = 20.0 - food_track * 2.5 if food_track < 5 else 4.0
                else:
                    score = 10.0 - food_track if food_track < 8 else 3.0

            # ── Hut: low during investment, moderate after ──
            elif loc == Location.HUT:
                num = 2
                if investing:
                    score = 8.0 if people < 6 else 2.0  # maybe 1 extra person
                else:
                    score = 12.0 if people < 8 else 3.0

            # ── Resources: efficiency scales with tools ──
            elif loc in RESOURCE_LOCATIONS:
                resource = LOCATION_RESOURCE[loc]
                if resource == Resource.FOOD:
                    food_need = people - food_track
                    score = 5.0 + (3.0 if me["food"] < food_need * 2 else 0)
                    num = max(mn, min(mx, max(2, food_need)))
                else:
                    value = RESOURCE_VALUES[resource]
                    num = max(mn, min(mx, 3))
                    # Tools make each worker much more efficient
                    avg_dice = 3.5 * num
                    # We can add ~tools_total/3 per gathering (rough estimate)
                    effective = (avg_dice + tools_total * 0.5) / value
                    if not investing:
                        # Exploitation phase: go for expensive resources
                        score = 14.0 + effective * 1.5 + (value - 3) * 1.5
                    else:
                        score = 8.0 + effective * 0.8
                    score += max(0, 3 - res.get(resource, 0)) * 0.5

            # ── Buildings ──
            elif loc in BUILDING_LOCATIONS:
                idx = BUILDING_LOCATIONS.index(loc)
                si = state["building_stacks"][idx] if idx < len(state["building_stacks"]) else {}
                tile = si.get("top")
                if tile and self._can_afford(tile, res):
                    score = 15.0 if not investing else 10.0
                else:
                    score = 2.0

            # ── Civ cards ──
            elif loc in CIV_CARD_LOCATIONS:
                slot_idx = CIV_CARD_LOCATIONS.index(loc)
                cost = slot_idx + 1
                card = _card_at_slot(state, slot_idx)
                if total_res >= cost:
                    score = 12.0 - cost * 1.5
                    if card and hasattr(card, 'multiplier') and card.multiplier == MultiplierType.TOOL_MAKER:
                        score += 10.0  # tool maker cards multiply our huge tool value!
                    elif card and hasattr(card, 'symbol') and card.symbol:
                        if card.symbol not in _my_symbols(state, pi):
                            score += 4.0
                    elif card and hasattr(card, 'multiplier') and card.multiplier:
                        score += 2.0
                else:
                    score = 1.0

            if score > best[0]:
                best = (score, loc, num)

        phase = "invest" if investing else "exploit"
        self.think(f"tools_first[{phase},t={tools_total}]: {best[1].value}×{best[2]} ({best[0]:.1f})")
        return best[1], best[2]

    def _can_afford(self, tile, res):
        if tile.building_type == BuildingType.FIXED:
            return all(res.get(r, 0) >= n for r, n in tile.cost.items())
        elif tile.building_type == BuildingType.FLEXIBLE:
            return _can_pay_flex(res, tile.count, tile.min_types)
        elif tile.building_type == BuildingType.ANY:
            return sum(res.values()) > 0
        return False

    def choose_tools(self, state, pi, dice_total, resource, available_tools):
        # Use ALL tools always – we have lots and they're our strength
        return [idx for idx, _ in available_tools]

    def choose_building_payment(self, state, pi, tile):
        res = _my_res(state, pi)
        if tile.building_type == BuildingType.FIXED:
            return tile.cost if all(res.get(r, 0) >= n for r, n in tile.cost.items()) else None
        elif tile.building_type == BuildingType.FLEXIBLE:
            return _make_flex_payment(res, tile.count, tile.min_types, maximize_vp=True)
        elif tile.building_type == BuildingType.ANY:
            total = sum(res.values())
            return _pay_most_expensive(res, min(7, total)) if total > 0 else None
        return None

    def choose_card_payment(self, state, pi, cost):
        return _pay_cheapest(_my_res(state, pi), cost)

    def choose_resources(self, state, pi, count):
        # Take expensive resources – our tools make them easy to gather anyway
        return {Resource.GOLD: count}

    def choose_feed_resources(self, state, pi, food_needed):
        return _pay_cheapest(_my_res(state, pi), food_needed) or {}


# ═══════════════════════════════════════════════════════════════════════════════
#  9. BalancedEarly
# ═══════════════════════════════════════════════════════════════════════════════


class BalancedEarly(Strategy):
    """
    Evenly invests in field, tools, AND hut during early game (rounds 1-5).
    Rotates between the three infrastructure locations.
    After investment phase, plays a balanced exploitation game.
    """

    def choose_placement(self, state, pi, available):
        me = _me(state, pi)
        res = _my_res(state, pi)
        total_res = sum(res.values())
        food_track = me["food_track"]
        tools_total = sum(me["tools"])
        people = me["people"]
        round_num = state["round"]
        early = round_num <= 5

        best = (-999.0, available[0][0], available[0][1])

        for loc, mn, mx in available:
            score, num = 0.0, mn

            if loc == Location.FIELD:
                if early:
                    # Balance: score based on how far behind other infra
                    target = round_num  # roughly want food_track ≈ round_num
                    gap = max(0, target - food_track)
                    score = 20.0 + gap * 3
                else:
                    score = 10.0 - food_track if food_track < 8 else 2.0

            elif loc == Location.TOOL_MAKER:
                if early:
                    target = round_num
                    gap = max(0, target - tools_total)
                    score = 20.0 + gap * 2
                else:
                    score = 10.0 - tools_total * 0.8 if tools_total < 9 else 2.0

            elif loc == Location.HUT:
                num = 2
                if early:
                    target = 5 + round_num  # want people ≈ 5 + round
                    gap = max(0, target - people)
                    score = 20.0 + gap * 3
                else:
                    score = 8.0 if people < 8 else 2.0

            elif loc in RESOURCE_LOCATIONS:
                resource = LOCATION_RESOURCE[loc]
                if resource == Resource.FOOD:
                    food_need = people - food_track
                    if me["food"] < food_need * 2:
                        score = 8.0
                        num = max(mn, min(mx, max(2, food_need)))
                    else:
                        score = 3.0
                        num = mn
                else:
                    value = RESOURCE_VALUES[resource]
                    num = max(mn, min(mx, 3))
                    if early:
                        score = 7.0 + (value - 3) * 0.3
                    else:
                        score = 13.0 + (value - 3) * 1.0
                    score += max(0, 3 - res.get(resource, 0)) * 0.5

            elif loc in BUILDING_LOCATIONS:
                idx = BUILDING_LOCATIONS.index(loc)
                si = state["building_stacks"][idx] if idx < len(state["building_stacks"]) else {}
                tile = si.get("top")
                if tile and self._can_afford(tile, res):
                    score = 15.0 if not early else 8.0
                else:
                    score = 2.0

            elif loc in CIV_CARD_LOCATIONS:
                slot_idx = CIV_CARD_LOCATIONS.index(loc)
                cost = slot_idx + 1
                card = _card_at_slot(state, slot_idx)
                if total_res >= cost:
                    score = 14.0 - cost * 1.5
                    if card and hasattr(card, 'symbol') and card.symbol:
                        if card.symbol not in _my_symbols(state, pi):
                            score += 5.0
                    if card and hasattr(card, 'multiplier') and card.multiplier:
                        score += 3.0
                else:
                    score = 1.0

            if score > best[0]:
                best = (score, loc, num)

        phase = "balance" if early else "exploit"
        self.think(f"balanced[{phase}]: {best[1].value}×{best[2]} "
                   f"(ft={food_track},t={tools_total},ppl={people}, score={best[0]:.1f})")
        return best[1], best[2]

    def _can_afford(self, tile, res):
        if tile.building_type == BuildingType.FIXED:
            return all(res.get(r, 0) >= n for r, n in tile.cost.items())
        elif tile.building_type == BuildingType.FLEXIBLE:
            return _can_pay_flex(res, tile.count, tile.min_types)
        elif tile.building_type == BuildingType.ANY:
            return sum(res.values()) > 0
        return False

    def choose_tools(self, state, pi, dice_total, resource, available_tools):
        return _optimal_tools(dice_total, resource, available_tools)

    def choose_building_payment(self, state, pi, tile):
        res = _my_res(state, pi)
        if tile.building_type == BuildingType.FIXED:
            return tile.cost if all(res.get(r, 0) >= n for r, n in tile.cost.items()) else None
        elif tile.building_type == BuildingType.FLEXIBLE:
            return _make_flex_payment(res, tile.count, tile.min_types, maximize_vp=True)
        elif tile.building_type == BuildingType.ANY:
            total = sum(res.values())
            return _pay_most_expensive(res, min(7, total)) if total > 0 else None
        return None

    def choose_card_payment(self, state, pi, cost):
        return _pay_cheapest(_my_res(state, pi), cost)

    def choose_resources(self, state, pi, count):
        res = _my_res(state, pi)
        result: Dict[Resource, int] = {}
        for _ in range(count):
            best_r = min(GATHERING_RESOURCES, key=lambda r: res.get(r, 0) + result.get(r, 0))
            result[best_r] = result.get(best_r, 0) + 1
        return result

    def choose_feed_resources(self, state, pi, food_needed):
        return _pay_cheapest(_my_res(state, pi), food_needed) or {}


# ─── Registry ─────────────────────────────────────────────────────────────────

ALL_STRATEGIES = {
    "CardCollector": CardCollector,
    "BuilderRush": BuilderRush,
    "EngineBuilder": EngineBuilder,
    "MultiplierSpecialist": MultiplierSpecialist,
    "FoodEngine": FoodEngine,
    "Opportunist": Opportunist,
    "PeopleFirst": PeopleFirst,
    "ToolsFirst": ToolsFirst,
    "BalancedEarly": BalancedEarly,
}
