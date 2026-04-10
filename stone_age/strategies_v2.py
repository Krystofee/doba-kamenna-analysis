"""
Stone Age (Doba Kamenná) – 5 complex strategies (v2).

These combine insights from the v1 tournament:
  - Greedy wins because it balances infrastructure, cards, and buildings
  - FoodEngine has highest avg VP but drops in 4P due to card competition
  - CardCollector scales best with more players
  - PeopleFirst / BuilderRush fail: pure one-dimensional strategies lose
  - Contest-awareness (Opportunist) is the #2 trait

10. Hybrid          – Combines best elements of top-3 strategies
11. Tempo           – End the game fast while ahead; build-focused game clock control
12. ScoreMaximizer  – Estimates projected final score for each placement decision
13. AdaptivePhased  – Smooth 3-phase transitions based on actual game state
14. GoldRush        – Tools + expensive resources → massive building VP
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

from stone_age.game_data import (
    BUILDING_LOCATIONS,
    CIV_CARD_LOCATIONS,
    CivSymbol,
    GATHERING_RESOURCES,
    LOCATION_RESOURCE,
    MAX_FOOD_TRACK,
    MAX_TOOL_VALUE,
    MAX_TOOLS,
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
from stone_age.strategies import (
    _me, _my_res, _my_total_res, _my_symbols, _my_multiplier_counts,
    _card_at_slot, _optimal_tools,
)


# ─── Additional helpers ──────────────────────────────────────────────────────


def _green_score_if_add(state: dict, pi: int, symbol) -> int:
    """Calculate green card score improvement if we add this symbol."""
    symbols = []
    for cd in _me(state, pi).get("civ_card_details", []):
        s = cd.get("symbol")
        if s is not None:
            symbols.append(s)

    def _calc_green(syms):
        counts = {}
        for s in syms:
            counts[s] = counts.get(s, 0) + 1
        if not counts:
            return 0
        max_c = max(counts.values())
        total = 0
        for set_num in range(1, max_c + 1):
            sz = sum(1 for c in counts.values() if c >= set_num)
            total += sz * sz
        return total

    current = _calc_green(symbols)
    after = _calc_green(symbols + [symbol])
    return after - current


def _sand_score_if_add(state: dict, pi: int, mult_type: MultiplierType) -> int:
    """Estimate sand card score improvement if we add this multiplier card."""
    me = _me(state, pi)
    counts = _my_multiplier_counts(state, pi)
    current_count = counts.get(mult_type, 0)

    if mult_type == MultiplierType.FARMER:
        value = me["food_track"]
    elif mult_type == MultiplierType.TOOL_MAKER:
        value = sum(me["tools"])
    elif mult_type == MultiplierType.BUILDER:
        value = me["buildings_built"]
    elif mult_type == MultiplierType.SHAMAN:
        value = me["people"]
    else:
        value = 0

    # Score improvement: (count+1)*value - count*value = value
    return value


def _estimate_my_score(state: dict, pi: int) -> float:
    """Estimate projected final score for a player."""
    me = _me(state, pi)
    score = me["score"]  # during-game VP so far

    # Green card projection
    symbols = []
    for cd in me.get("civ_card_details", []):
        s = cd.get("symbol")
        if s is not None:
            symbols.append(s)
    counts = {}
    for s in symbols:
        counts[s] = counts.get(s, 0) + 1
    if counts:
        max_c = max(counts.values())
        for set_num in range(1, max_c + 1):
            sz = sum(1 for c in counts.values() if c >= set_num)
            score += sz * sz

    # Sand card projection
    mult_counts = _my_multiplier_counts(state, pi)
    for mt, cnt in mult_counts.items():
        if mt == MultiplierType.FARMER:
            score += cnt * me["food_track"]
        elif mt == MultiplierType.TOOL_MAKER:
            score += cnt * sum(me["tools"])
        elif mt == MultiplierType.BUILDER:
            score += cnt * me["buildings_built"]
        elif mt == MultiplierType.SHAMAN:
            score += cnt * me["people"]

    # Leftover resources
    score += sum(me["resources"].values())

    return score


def _building_vp(tile: BuildingTile, res: Dict[Resource, int]) -> Optional[int]:
    """Calculate VP we'd get from this building with current resources."""
    if tile.building_type == BuildingType.FIXED:
        if all(res.get(r, 0) >= n for r, n in tile.cost.items()):
            return tile.fixed_vp
        return None
    elif tile.building_type == BuildingType.FLEXIBLE:
        payment = _make_flex_payment(res, tile.count, tile.min_types, maximize_vp=True)
        if payment:
            return sum(RESOURCE_PIPS[r] * n for r, n in payment.items())
        return None
    elif tile.building_type == BuildingType.ANY:
        total = sum(res.values())
        if total > 0:
            payment = _pay_most_expensive(res, min(7, total))
            if payment:
                return sum(RESOURCE_PIPS[r] * n for r, n in payment.items())
        return None
    return None


def _can_afford_tile(tile: BuildingTile, res: Dict[Resource, int]) -> bool:
    if tile.building_type == BuildingType.FIXED:
        return all(res.get(r, 0) >= n for r, n in tile.cost.items())
    elif tile.building_type == BuildingType.FLEXIBLE:
        return _can_pay_flex(res, tile.count, tile.min_types)
    elif tile.building_type == BuildingType.ANY:
        return sum(res.values()) > 0
    return False


def _std_building_payment(tile, res):
    """Standard building payment logic shared across strategies."""
    if tile.building_type == BuildingType.FIXED:
        return tile.cost if all(res.get(r, 0) >= n for r, n in tile.cost.items()) else None
    elif tile.building_type == BuildingType.FLEXIBLE:
        return _make_flex_payment(res, tile.count, tile.min_types, maximize_vp=True)
    elif tile.building_type == BuildingType.ANY:
        total = sum(res.values())
        return _pay_most_expensive(res, min(7, total)) if total > 0 else None
    return None


def _std_diversify_resources(res, count):
    """Standard resource choice: diversify by picking what we have least of."""
    result: Dict[Resource, int] = {}
    for _ in range(count):
        best_r = min(GATHERING_RESOURCES, key=lambda r: res.get(r, 0) + result.get(r, 0))
        result[best_r] = result.get(best_r, 0) + 1
    return result


# ═══════════════════════════════════════════════════════════════════════════════
#  10. Hybrid
# ═══════════════════════════════════════════════════════════════════════════════


class Hybrid(Strategy):
    """
    Combines best traits of the top-3 tournament strategies:
      - FoodEngine's food track investment (moderate: target 5-6)
      - CardCollector's aggressive card pursuit (especially new green symbols)
      - Greedy's balanced resource gathering & building
      - Opportunist's contest-awareness for exclusive locations

    Key insight: moderate infrastructure + aggressive card collection beats
    pure specialization every time.
    """

    def choose_placement(self, state, pi, available):
        me = _me(state, pi)
        res = _my_res(state, pi)
        total_res = sum(res.values())
        food_track = me["food_track"]
        tools_total = sum(me["tools"])
        people = me["people"]
        round_num = state["round"]
        my_syms = _my_symbols(state, pi)
        num_syms = len(my_syms)

        best = (-999.0, available[0][0], available[0][1])

        for loc, mn, mx in available:
            score, num = self._eval(
                loc, mn, mx, me, res, total_res, food_track, tools_total,
                people, round_num, my_syms, num_syms, state, pi,
            )
            if score > best[0]:
                best = (score, loc, num)

        self.think(f"hybrid: {best[1].value}×{best[2]} ({best[0]:.1f})")
        return best[1], best[2]

    def _eval(self, loc, mn, mx, me, res, total_res, food_track, tools_total,
              people, round_num, my_syms, num_syms, state, pi):

        # ── Field: target 5-6, high priority early ──
        if loc == Location.FIELD:
            if food_track < 3:
                return 26.0 - food_track * 3, 1
            elif food_track < 6:
                return 16.0 - food_track * 1.5, 1
            else:
                return 3.0, 1

        # ── Tools: target 4-6, then stop ──
        if loc == Location.TOOL_MAKER:
            if tools_total < 3:
                return 22.0 - tools_total * 2, 1
            elif tools_total < 6:
                return 14.0 - tools_total, 1
            else:
                return 3.0, 1

        # ── Hut: 1-2 extra people, cautious ──
        if loc == Location.HUT:
            if people < 7 and food_track >= people - 2:
                return 16.0 - people, 2
            elif people < 8 and food_track >= people - 1:
                return 10.0, 2
            else:
                return 2.0, 2

        # ── Civ cards: VERY high priority, especially for new symbols ──
        if loc in CIV_CARD_LOCATIONS:
            slot_idx = CIV_CARD_LOCATIONS.index(loc)
            cost = slot_idx + 1
            card = _card_at_slot(state, slot_idx)

            if total_res < cost:
                # Can we likely afford after gathering?
                if total_res + 2 >= cost:
                    return 5.0, 1
                return -5.0, 1

            base = 20.0 - cost * 2  # slot1=18, slot2=16, slot3=14, slot4=12

            if card:
                if hasattr(card, 'symbol') and card.symbol:
                    delta = _green_score_if_add(state, pi, card.symbol)
                    base += delta * 1.5  # a new 5th symbol adds 11 pts (5²-4²)
                if hasattr(card, 'multiplier') and card.multiplier:
                    delta = _sand_score_if_add(state, pi, card.multiplier)
                    base += delta * 0.8

            return base, 1

        # ── Resource gathering: diverse, food-aware ──
        if loc in RESOURCE_LOCATIONS:
            resource = LOCATION_RESOURCE[loc]
            if resource == Resource.FOOD:
                food_need = people - food_track
                if me["food"] < food_need * 2:
                    return 7.0, max(mn, min(mx, max(2, food_need)))
                return 2.0, mn
            else:
                value = RESOURCE_VALUES[resource]
                num = max(mn, min(mx, 3))
                score = 10.0 + (value - 3) * 0.8
                score += max(0, 4 - res.get(resource, 0)) * 0.7  # diversity
                return score, num

        # ── Buildings ──
        if loc in BUILDING_LOCATIONS:
            idx = BUILDING_LOCATIONS.index(loc)
            si = state["building_stacks"][idx] if idx < len(state["building_stacks"]) else {}
            tile = si.get("top")
            if tile:
                vp = _building_vp(tile, res)
                if vp is not None:
                    return 13.0 + vp * 0.3, 1
                return 3.0, 1
            return 0.0, 1

        return 0.0, mn

    def choose_tools(self, state, pi, dice_total, resource, available_tools):
        return _optimal_tools(dice_total, resource, available_tools)

    def choose_building_payment(self, state, pi, tile):
        return _std_building_payment(tile, _my_res(state, pi))

    def choose_card_payment(self, state, pi, cost):
        return _pay_cheapest(_my_res(state, pi), cost)

    def choose_resources(self, state, pi, count):
        return _std_diversify_resources(_my_res(state, pi), count)

    def choose_feed_resources(self, state, pi, food_needed):
        return _pay_cheapest(_my_res(state, pi), food_needed) or {}


# ═══════════════════════════════════════════════════════════════════════════════
#  11. Tempo
# ═══════════════════════════════════════════════════════════════════════════════


class Tempo(Strategy):
    """
    Controls game pace through building acquisition.

    When ahead: aggressively builds to deplete stacks and end the game fast,
    locking in an advantage before slow-starters catch up.
    When behind: pivots to cards for end-game scoring.

    Core loop: field(3-4) → tools(3-4) → build+cards every round.
    Aims to build 1 building per round from round 3 onward.
    """

    def choose_placement(self, state, pi, available):
        me = _me(state, pi)
        res = _my_res(state, pi)
        total_res = sum(res.values())
        food_track = me["food_track"]
        tools_total = sum(me["tools"])
        people = me["people"]
        round_num = state["round"]

        # Am I ahead?
        my_score = _estimate_my_score(state, pi)
        max_opp = max(
            (_estimate_my_score(state, j) for j in range(state["num_players"]) if j != pi),
            default=0,
        )
        ahead = my_score > max_opp

        best = (-999.0, available[0][0], available[0][1])

        for loc, mn, mx in available:
            score, num = 0.0, mn

            # ── Field: quick to 3-4 ──
            if loc == Location.FIELD:
                if food_track < 3:
                    score = 24.0 - food_track * 4
                elif food_track < 5:
                    score = 10.0 - food_track
                else:
                    score = 2.0

            # ── Tools: quick to 3-4 ──
            elif loc == Location.TOOL_MAKER:
                if tools_total < 3:
                    score = 22.0 - tools_total * 3
                elif tools_total < 5:
                    score = 10.0 - tools_total
                else:
                    score = 2.0

            # ── Hut: 1 extra person max ──
            elif loc == Location.HUT:
                num = 2
                score = 12.0 if people < 6 and food_track >= 3 else 2.0

            # ── Buildings: HIGH PRIORITY (game clock!) ──
            elif loc in BUILDING_LOCATIONS:
                idx = BUILDING_LOCATIONS.index(loc)
                si = state["building_stacks"][idx] if idx < len(state["building_stacks"]) else {}
                tile = si.get("top")
                if tile:
                    vp = _building_vp(tile, res)
                    if vp is not None:
                        # When ahead, buildings are supreme (end game fast)
                        bonus = 8.0 if ahead else 3.0
                        score = 20.0 + vp * 0.3 + bonus
                        # Extra bonus for nearly empty stacks (accelerate end)
                        stack_size = si.get("size", 7)
                        if stack_size <= 3:
                            score += (4 - stack_size) * 3.0
                    else:
                        score = 5.0
                else:
                    score = 0.0

            # ── Civ cards: when behind, pivot to cards ──
            elif loc in CIV_CARD_LOCATIONS:
                slot_idx = CIV_CARD_LOCATIONS.index(loc)
                cost = slot_idx + 1
                card = _card_at_slot(state, slot_idx)
                if total_res >= cost:
                    base = 14.0 - cost * 1.5
                    if not ahead:
                        base += 6.0  # cards help catch up
                    if card:
                        if hasattr(card, 'symbol') and card.symbol:
                            delta = _green_score_if_add(state, pi, card.symbol)
                            base += delta * 1.2
                        if hasattr(card, 'multiplier') and card.multiplier:
                            if card.multiplier == MultiplierType.BUILDER:
                                base += 6.0  # builder cards are perfect for us
                            else:
                                base += _sand_score_if_add(state, pi, card.multiplier) * 0.5
                    score = base
                else:
                    score = 0.0

            # ── Resources: diverse, enough for buildings ──
            elif loc in RESOURCE_LOCATIONS:
                resource = LOCATION_RESOURCE[loc]
                if resource == Resource.FOOD:
                    food_need = people - food_track
                    score = 5.0 + (3.0 if me["food"] < food_need * 2 else 0)
                    num = max(mn, min(mx, max(2, food_need)))
                else:
                    value = RESOURCE_VALUES[resource]
                    num = max(mn, min(mx, 3))
                    # Prioritize what buildings need
                    need = 0.0
                    for si in state.get("building_stacks", []):
                        t = si.get("top")
                        if t and t.building_type == BuildingType.FIXED and t.cost:
                            need += t.cost.get(resource, 0) * 1.5
                    score = 10.0 + (value - 3) * 0.5 + min(need, 4)
                    score += max(0, 3 - res.get(resource, 0)) * 0.6

            if score > best[0]:
                best = (score, loc, num)

        marker = "→fast" if ahead else "→catch"
        self.think(f"tempo[{marker}]: {best[1].value}×{best[2]} ({best[0]:.1f})")
        return best[1], best[2]

    def choose_tools(self, state, pi, dice_total, resource, available_tools):
        return _optimal_tools(dice_total, resource, available_tools)

    def choose_building_payment(self, state, pi, tile):
        return _std_building_payment(tile, _my_res(state, pi))

    def choose_card_payment(self, state, pi, cost):
        return _pay_cheapest(_my_res(state, pi), cost)

    def choose_resources(self, state, pi, count):
        return _std_diversify_resources(_my_res(state, pi), count)

    def choose_feed_resources(self, state, pi, food_needed):
        return _pay_cheapest(_my_res(state, pi), food_needed) or {}


# ═══════════════════════════════════════════════════════════════════════════════
#  12. ScoreMaximizer
# ═══════════════════════════════════════════════════════════════════════════════


class ScoreMaximizer(Strategy):
    """
    For each placement option, estimates the projected final score impact.

    Considers:
      - Immediate VP from buildings
      - Green card set-collection scoring delta
      - Sand card multiplier scoring delta
      - Resource value as leftover VP
      - Infrastructure ROI (food_track saves future hunting, tools boost gathering)

    Most analytically rigorous strategy — calculates rather than using fixed weights.
    """

    def choose_placement(self, state, pi, available):
        me = _me(state, pi)
        res = _my_res(state, pi)
        total_res = sum(res.values())
        food_track = me["food_track"]
        tools_total = sum(me["tools"])
        people = me["people"]
        round_num = state["round"]
        my_syms = _my_symbols(state, pi)

        # Estimate rounds remaining (rough: game ends ~round 15)
        rounds_left = max(1, 16 - round_num)

        best = (-999.0, available[0][0], available[0][1])

        for loc, mn, mx in available:
            score, num = self._score_impact(
                loc, mn, mx, me, res, total_res, food_track, tools_total,
                people, rounds_left, my_syms, state, pi,
            )
            if score > best[0]:
                best = (score, loc, num)

        self.think(f"scorer: {best[1].value}×{best[2]} ({best[0]:.1f}, ~{max(1,16-state['round'])}r left)")
        return best[1], best[2]

    def _score_impact(self, loc, mn, mx, me, res, total_res, food_track,
                      tools_total, people, rounds_left, my_syms, state, pi):
        """Estimate VP impact of this placement over the rest of the game."""

        # ── Field: saves hunting workers for remaining rounds ──
        if loc == Location.FIELD:
            if food_track >= MAX_FOOD_TRACK:
                return 1.0, 1
            # +1 food_track saves ~0.5 workers per round from hunting
            # Each worker produces ~3.5/3 ≈ 1.2 wood per round, worth ~3.6 pips
            worker_value = 3.5 * 0.8  # expected resource value per worker-round
            saved_value = worker_value * rounds_left * 0.3  # conservative
            # Also affects farmer multiplier cards
            farmer_count = sum(1 for cd in me.get("civ_card_details", [])
                             if cd.get("multiplier") == MultiplierType.FARMER)
            farmer_bonus = farmer_count * 1  # +1 food_track × farmer cards
            return saved_value + farmer_bonus + 2.0, 1

        # ── Tools: boost all future gathering ──
        if loc == Location.TOOL_MAKER:
            if tools_total >= MAX_TOOLS * MAX_TOOL_VALUE:
                return 1.0, 1
            # Each tool level adds ~0.3 extra resources per gathering action
            # Estimate ~2 gathering actions per round
            gathering_bonus = 0.3 * 2 * rounds_left
            # Tool maker multiplier cards
            tm_count = sum(1 for cd in me.get("civ_card_details", [])
                         if cd.get("multiplier") == MultiplierType.TOOL_MAKER)
            tm_bonus = tm_count * 1
            return gathering_bonus + tm_bonus + 1.5, 1

        # ── Hut: more workers = more actions ──
        if loc == Location.HUT:
            if people >= 10:
                return 1.0, 2
            # Extra person produces ~1 resource per round (net of food cost)
            net_worker_value = 3.5 * 0.6  # conservative after food cost
            if food_track >= people:
                net_worker_value = 3.5 * 0.9  # food track covers
            person_value = net_worker_value * rounds_left
            # Shaman multiplier
            shaman_count = sum(1 for cd in me.get("civ_card_details", [])
                             if cd.get("multiplier") == MultiplierType.SHAMAN)
            shaman_bonus = shaman_count * 1
            # But costs 2 workers this round
            opportunity_cost = 3.5 * 0.6 * 2
            return person_value + shaman_bonus - opportunity_cost, 2

        # ── Civ cards: calculate exact scoring delta ──
        if loc in CIV_CARD_LOCATIONS:
            slot_idx = CIV_CARD_LOCATIONS.index(loc)
            cost = slot_idx + 1
            card = _card_at_slot(state, slot_idx)

            if total_res < cost:
                return -5.0, 1

            score = 0.0
            # Cost: lose resources (each worth 1 VP as leftover)
            score -= cost * 1.0

            if card:
                # Green card scoring delta
                if hasattr(card, 'symbol') and card.symbol:
                    score += _green_score_if_add(state, pi, card.symbol)

                # Sand card scoring delta
                if hasattr(card, 'multiplier') and card.multiplier:
                    score += _sand_score_if_add(state, pi, card.multiplier)
                    # Future growth of the multiplied value
                    score += rounds_left * 0.3

                # Immediate effect value (rough estimate: ~3 VP on average)
                score += 3.0

            return score + 5.0, 1  # baseline bonus for getting any card

        # ── Buildings: immediate VP ──
        if loc in BUILDING_LOCATIONS:
            idx = BUILDING_LOCATIONS.index(loc)
            si = state["building_stacks"][idx] if idx < len(state["building_stacks"]) else {}
            tile = si.get("top")
            if tile:
                vp = _building_vp(tile, res)
                if vp is not None:
                    # VP gained minus resource cost (each resource = 1 VP leftover)
                    resource_cost = self._tile_resource_count(tile, res)
                    net = vp - resource_cost
                    # Builder multiplier bonus
                    builder_count = sum(1 for cd in me.get("civ_card_details", [])
                                       if cd.get("multiplier") == MultiplierType.BUILDER)
                    builder_bonus = builder_count * 1
                    return net + builder_bonus + 5.0, 1
                return 2.0, 1
            return 0.0, 1

        # ── Resources: expected gathering value ──
        if loc in RESOURCE_LOCATIONS:
            resource = LOCATION_RESOURCE[loc]
            if resource == Resource.FOOD:
                food_need = people - food_track
                if me["food"] < food_need:
                    return 6.0, max(mn, min(mx, max(2, food_need)))
                return 2.0, mn
            else:
                value = RESOURCE_VALUES[resource]
                num = max(mn, min(mx, 3))
                avg_dice = 3.5 * num
                tool_bonus = min(tools_total, 6) * 0.4
                expected = (avg_dice + tool_bonus) / value
                # Each resource worth pip_value for buildings or 1 VP as leftover
                # Average pip: ~4.5, but actual depends on what we gather
                pip_value = RESOURCE_PIPS.get(resource, 3)
                vp_per_resource = max(1, pip_value * 0.5)  # half-credit (might not use in building)
                score = expected * vp_per_resource
                # Diversity bonus
                score += max(0, 3 - res.get(resource, 0)) * 0.5
                return score, num

        return 0.0, mn

    def _tile_resource_count(self, tile, res):
        """Count resources spent on a tile."""
        if tile.building_type == BuildingType.FIXED and tile.cost:
            return sum(tile.cost.values())
        elif tile.building_type == BuildingType.FLEXIBLE:
            return tile.count
        elif tile.building_type == BuildingType.ANY:
            return min(7, sum(res.values()))
        return 0

    def choose_tools(self, state, pi, dice_total, resource, available_tools):
        return _optimal_tools(dice_total, resource, available_tools)

    def choose_building_payment(self, state, pi, tile):
        return _std_building_payment(tile, _my_res(state, pi))

    def choose_card_payment(self, state, pi, cost):
        return _pay_cheapest(_my_res(state, pi), cost)

    def choose_resources(self, state, pi, count):
        return _std_diversify_resources(_my_res(state, pi), count)

    def choose_feed_resources(self, state, pi, food_needed):
        return _pay_cheapest(_my_res(state, pi), food_needed) or {}


# ═══════════════════════════════════════════════════════════════════════════════
#  13. AdaptivePhased
# ═══════════════════════════════════════════════════════════════════════════════


class AdaptivePhased(Strategy):
    """
    3-phase strategy with smooth, state-based transitions.

    Phase detection based on actual infrastructure levels, not round number:
      INVEST:  food_track < 4 OR tools < 3 → infrastructure priority
      DEVELOP: resources + cards focus → accumulate scoring potential
      SCORE:   rounds_left < 5 OR infrastructure complete → maximize VP

    Each phase has different priority weights. Transitions are gradual:
    a location's score = weighted blend of its score in each active phase.
    """

    def choose_placement(self, state, pi, available):
        me = _me(state, pi)
        res = _my_res(state, pi)
        total_res = sum(res.values())
        food_track = me["food_track"]
        tools_total = sum(me["tools"])
        people = me["people"]
        round_num = state["round"]
        my_syms = _my_symbols(state, pi)

        # Phase weights (sum to 1.0)
        w_invest = max(0, min(1.0,
            0.3 * max(0, 4 - food_track) / 4 +
            0.3 * max(0, 3 - tools_total) / 3 +
            0.4 * max(0, 6 - people) / 6
        ))
        rounds_left = max(1, 16 - round_num)
        w_score = max(0, min(1.0, (1 - rounds_left / 10)))
        w_develop = max(0, 1.0 - w_invest - w_score)

        best = (-999.0, available[0][0], available[0][1])

        for loc, mn, mx in available:
            s_inv, n_inv = self._invest_score(loc, mn, mx, food_track, tools_total, people, me)
            s_dev, n_dev = self._develop_score(loc, mn, mx, res, total_res, my_syms, state, pi, me, tools_total)
            s_scr, n_scr = self._score_score(loc, mn, mx, res, total_res, state, pi, me)

            score = w_invest * s_inv + w_develop * s_dev + w_score * s_scr
            # Use the num_workers from the dominant phase
            dominant = max((w_invest, n_inv), (w_develop, n_dev), (w_score, n_scr))
            num = dominant[1]

            if score > best[0]:
                best = (score, loc, num)

        phase_str = f"I{w_invest:.1f}/D{w_develop:.1f}/S{w_score:.1f}"
        self.think(f"adaptive[{phase_str}]: {best[1].value}×{best[2]} ({best[0]:.1f})")
        return best[1], best[2]

    def _invest_score(self, loc, mn, mx, ft, tt, people, me):
        """Investment phase: infrastructure."""
        if loc == Location.FIELD:
            return (25.0 - ft * 3 if ft < 5 else 3.0), 1
        if loc == Location.TOOL_MAKER:
            return (23.0 - tt * 2 if tt < 6 else 3.0), 1
        if loc == Location.HUT:
            return (18.0 - people if people < 8 else 2.0), 2
        if loc in RESOURCE_LOCATIONS:
            resource = LOCATION_RESOURCE[loc]
            if resource == Resource.FOOD:
                return 8.0, max(mn, min(mx, max(2, people - ft)))
            return 5.0, max(mn, min(mx, 2))
        return 2.0, mn

    def _develop_score(self, loc, mn, mx, res, total_res, my_syms, state, pi, me, tt):
        """Development phase: accumulate resources + cards."""
        if loc in CIV_CARD_LOCATIONS:
            slot_idx = CIV_CARD_LOCATIONS.index(loc)
            cost = slot_idx + 1
            card = _card_at_slot(state, slot_idx)
            if total_res >= cost:
                base = 22.0 - cost * 2
                if card:
                    if hasattr(card, 'symbol') and card.symbol:
                        base += _green_score_if_add(state, pi, card.symbol) * 1.5
                    if hasattr(card, 'multiplier') and card.multiplier:
                        base += _sand_score_if_add(state, pi, card.multiplier) * 0.8
                return base, 1
            return 2.0, 1

        if loc in RESOURCE_LOCATIONS:
            resource = LOCATION_RESOURCE[loc]
            if resource == Resource.FOOD:
                food_need = me["people"] - me["food_track"]
                return (7.0 if me["food"] < food_need * 2 else 3.0), max(mn, min(mx, max(2, food_need)))
            value = RESOURCE_VALUES[resource]
            num = max(mn, min(mx, 3))
            score = 12.0 + (value - 3) * 0.8 + max(0, 4 - res.get(resource, 0)) * 0.6
            return score, num

        if loc in BUILDING_LOCATIONS:
            idx = BUILDING_LOCATIONS.index(loc)
            si = state["building_stacks"][idx] if idx < len(state["building_stacks"]) else {}
            tile = si.get("top")
            if tile and _can_afford_tile(tile, res):
                return 14.0, 1
            return 3.0, 1

        if loc == Location.FIELD:
            return (10.0 if me["food_track"] < 6 else 3.0), 1
        if loc == Location.TOOL_MAKER:
            return (10.0 if tt < 6 else 3.0), 1
        if loc == Location.HUT:
            return (8.0 if me["people"] < 8 else 2.0), 2

        return 3.0, mn

    def _score_score(self, loc, mn, mx, res, total_res, state, pi, me):
        """Scoring phase: maximize VP."""
        if loc in BUILDING_LOCATIONS:
            idx = BUILDING_LOCATIONS.index(loc)
            si = state["building_stacks"][idx] if idx < len(state["building_stacks"]) else {}
            tile = si.get("top")
            if tile:
                vp = _building_vp(tile, res)
                if vp is not None:
                    return 20.0 + vp * 0.4, 1
                return 3.0, 1
            return 0.0, 1

        if loc in CIV_CARD_LOCATIONS:
            slot_idx = CIV_CARD_LOCATIONS.index(loc)
            cost = slot_idx + 1
            card = _card_at_slot(state, slot_idx)
            if total_res >= cost:
                base = 18.0 - cost * 1.5
                if card:
                    if hasattr(card, 'symbol') and card.symbol:
                        base += _green_score_if_add(state, pi, card.symbol) * 2.0
                    if hasattr(card, 'multiplier') and card.multiplier:
                        base += _sand_score_if_add(state, pi, card.multiplier) * 1.0
                return base, 1
            return 1.0, 1

        if loc in RESOURCE_LOCATIONS:
            resource = LOCATION_RESOURCE[loc]
            if resource == Resource.FOOD:
                return 3.0, mn
            value = RESOURCE_VALUES[resource]
            return 10.0 + (value - 3) * 1.5, max(mn, min(mx, 3))

        if loc == Location.FIELD:
            return 3.0, 1
        if loc == Location.TOOL_MAKER:
            return 2.0, 1
        if loc == Location.HUT:
            return 2.0, 2

        return 2.0, mn

    def choose_tools(self, state, pi, dice_total, resource, available_tools):
        return _optimal_tools(dice_total, resource, available_tools)

    def choose_building_payment(self, state, pi, tile):
        return _std_building_payment(tile, _my_res(state, pi))

    def choose_card_payment(self, state, pi, cost):
        return _pay_cheapest(_my_res(state, pi), cost)

    def choose_resources(self, state, pi, count):
        return _std_diversify_resources(_my_res(state, pi), count)

    def choose_feed_resources(self, state, pi, food_needed):
        return _pay_cheapest(_my_res(state, pi), food_needed) or {}


# ═══════════════════════════════════════════════════════════════════════════════
#  14. GoldRush
# ═══════════════════════════════════════════════════════════════════════════════


class GoldRush(Strategy):
    """
    Focuses on tools + expensive resources (gold, stone).

    Tools make gold/stone viable even with few workers (6+tools can get gold).
    High-pip resources maximize VP from 'ANY' and 'FLEXIBLE' buildings.
    Also collects ToolMaker multiplier cards for synergy.

    Strategy: tools(6+) → gold/stone gathering → expensive buildings → cards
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

            # ── Tools: SUPREME until 6+, then continue to 9 ──
            if loc == Location.TOOL_MAKER:
                if tools_total < 4:
                    score = 30.0 - tools_total * 3
                elif tools_total < 7:
                    score = 20.0 - tools_total * 1.5
                elif tools_total < 10:
                    score = 10.0 - tools_total * 0.5
                else:
                    score = 2.0

            # ── Field: target 4-5 ──
            elif loc == Location.FIELD:
                if food_track < 3:
                    score = 22.0 - food_track * 3
                elif food_track < 5:
                    score = 12.0 - food_track
                else:
                    score = 2.0

            # ── Hut: 1 extra person ──
            elif loc == Location.HUT:
                num = 2
                score = 12.0 if people < 6 and food_track >= 3 else 2.0

            # ── Resources: GOLD > STONE > rest ──
            elif loc in RESOURCE_LOCATIONS:
                resource = LOCATION_RESOURCE[loc]
                if resource == Resource.FOOD:
                    food_need = people - food_track
                    score = 5.0 + (3.0 if me["food"] < food_need * 2 else 0)
                    num = max(mn, min(mx, max(2, food_need)))
                elif resource == Resource.GOLD:
                    num = max(mn, min(mx, 3))
                    # With tools, gold is efficient
                    expected = (3.5 * num + tools_total * 0.5) / 6
                    score = 18.0 + expected * 2
                elif resource == Resource.STONE:
                    num = max(mn, min(mx, 3))
                    expected = (3.5 * num + tools_total * 0.4) / 5
                    score = 15.0 + expected * 1.5
                elif resource == Resource.BRICK:
                    num = max(mn, min(mx, 2))
                    score = 10.0 + max(0, 3 - res.get(resource, 0)) * 0.5
                else:  # wood
                    num = max(mn, min(mx, 2))
                    score = 8.0 + max(0, 2 - res.get(resource, 0)) * 0.5

            # ── Buildings: prefer ANY/FLEX (our expensive resources shine) ──
            elif loc in BUILDING_LOCATIONS:
                idx = BUILDING_LOCATIONS.index(loc)
                si = state["building_stacks"][idx] if idx < len(state["building_stacks"]) else {}
                tile = si.get("top")
                if tile:
                    vp = _building_vp(tile, res)
                    if vp is not None:
                        score = 14.0 + vp * 0.3
                        # Extra bonus for ANY buildings (our gold goes far)
                        if tile.building_type == BuildingType.ANY:
                            score += 5.0
                    else:
                        score = 3.0
                else:
                    score = 0.0

            # ── Civ cards ──
            elif loc in CIV_CARD_LOCATIONS:
                slot_idx = CIV_CARD_LOCATIONS.index(loc)
                cost = slot_idx + 1
                card = _card_at_slot(state, slot_idx)
                if total_res >= cost:
                    score = 13.0 - cost * 1.5
                    if card:
                        if hasattr(card, 'multiplier') and card.multiplier == MultiplierType.TOOL_MAKER:
                            score += 10.0  # tool maker cards are our bread and butter
                        elif hasattr(card, 'symbol') and card.symbol:
                            if card.symbol not in _my_symbols(state, pi):
                                score += 4.0
                        elif hasattr(card, 'multiplier') and card.multiplier:
                            score += _sand_score_if_add(state, pi, card.multiplier) * 0.5
                else:
                    score = 1.0

            if score > best[0]:
                best = (score, loc, num)

        self.think(f"gold_rush[t={tools_total}]: {best[1].value}×{best[2]} ({best[0]:.1f})")
        return best[1], best[2]

    def choose_tools(self, state, pi, dice_total, resource, available_tools):
        # ALWAYS use all tools — our strength is tool-augmented gathering
        return [idx for idx, _ in available_tools]

    def choose_building_payment(self, state, pi, tile):
        return _std_building_payment(tile, _my_res(state, pi))

    def choose_card_payment(self, state, pi, cost):
        # Pay with CHEAPEST (preserve gold/stone for buildings)
        return _pay_cheapest(_my_res(state, pi), cost)

    def choose_resources(self, state, pi, count):
        # Always pick gold when possible
        return {Resource.GOLD: count}

    def choose_feed_resources(self, state, pi, food_needed):
        return _pay_cheapest(_my_res(state, pi), food_needed) or {}


# ─── Registry ─────────────────────────────────────────────────────────────────

V2_STRATEGIES = {
    "Hybrid": Hybrid,
    "Tempo": Tempo,
    "ScoreMaximizer": ScoreMaximizer,
    "AdaptivePhased": AdaptivePhased,
    "GoldRush": GoldRush,
}
