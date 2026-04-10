"""
Stone Age – WoodEngine strategy.

Core insight: Wood is easiest to mass-produce (divisor 3).
  → Gather wood in bulk every round
  → Pay for civ cards with WOOD ONLY (cheap sacrifice, 3 pips)
  → Preserve expensive resources (stone, gold) for buildings (5-6 pips each)
  → Smart resource routing: wood→cards, gold/stone→buildings
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from stone_age.game_data import (
    BUILDING_LOCATIONS,
    CIV_CARD_LOCATIONS,
    GATHERING_RESOURCES,
    LOCATION_RESOURCE,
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
    _me, _my_res, _my_symbols, _my_multiplier_counts,
    _card_at_slot, _optimal_tools,
)
from stone_age.strategies_v2 import (
    _green_score_if_add, _sand_score_if_add, _building_vp,
    _can_afford_tile, _std_building_payment, _std_diversify_resources,
)


class WoodEngine(Strategy):
    """
    Mass-produce wood → pay cards with wood → save expensive resources for buildings.

    Resource routing:
      WOOD  → civ card payments (cheap: 3 pips lost vs 5-6 for stone/gold)
      GOLD/STONE/BRICK → building payments (maximize VP per building)

    Economy: field 4-5, tools 4-6 (boost wood yield), hut to 7
    Production: 3-4 workers on forest every round = 4-6 wood
    Spending: buy 1-2 civ cards/round (pay wood), build when gold/stone available
    """

    def choose_placement(self, state, pi, available):
        me = _me(state, pi)
        res = _my_res(state, pi)
        total_res = sum(res.values())
        wood = res.get(Resource.WOOD, 0)
        expensive_res = res.get(Resource.STONE, 0) + res.get(Resource.GOLD, 0)
        food_track = me["food_track"]
        tools_total = sum(me["tools"])
        people = me["people"]
        round_num = state["round"]
        my_syms = _my_symbols(state, pi)

        best = (-999.0, available[0][0], available[0][1])

        for loc, mn, mx in available:
            score, num = self._eval(
                loc, mn, mx, me, res, wood, expensive_res, total_res,
                food_track, tools_total, people, round_num, my_syms, state, pi,
            )
            if score > best[0]:
                best = (score, loc, num)

        self.think(f"wood_engine[w={wood},exp={expensive_res}]: {best[1].value}×{best[2]} ({best[0]:.1f})")
        return best[1], best[2]

    def _eval(self, loc, mn, mx, me, res, wood, expensive_res, total_res,
              food_track, tools_total, people, round_num, my_syms, state, pi):

        # ── Field: target 4-5 (feed people, free up workers) ──
        if loc == Location.FIELD:
            if food_track < 3:
                return 26.0 - food_track * 3, 1
            elif food_track < 5:
                return 14.0 - food_track, 1
            else:
                return 3.0, 1

        # ── Tools: target 4-6 (boost wood gathering) ──
        if loc == Location.TOOL_MAKER:
            if tools_total < 3:
                return 23.0 - tools_total * 2, 1
            elif tools_total < 6:
                return 14.0 - tools_total, 1
            else:
                return 3.0, 1

        # ── Hut: grow to 7 (more workers for forest) ──
        if loc == Location.HUT:
            if people < 7 and food_track >= people - 2:
                return 16.0 - people, 2
            elif people < 8 and food_track >= people - 1:
                return 9.0, 2
            else:
                return 2.0, 2

        # ── FOREST: TOP production priority ──
        if loc == Location.FOREST:
            num = max(mn, min(mx, 4))  # send many workers
            avg_dice = 3.5 * num
            expected_wood = (avg_dice + tools_total * 0.4) / 3
            # Wood is our economic engine — always valuable
            score = 18.0 + expected_wood * 1.5
            # Extra push if low on wood (can't buy cards)
            if wood < 3:
                score += 4.0
            return score, num

        # ── Other resources: only for building diversity ──
        if loc in RESOURCE_LOCATIONS:
            resource = LOCATION_RESOURCE[loc]
            if resource == Resource.FOOD:
                food_need = people - food_track
                if me["food"] < food_need * 2:
                    return 7.0, max(mn, min(mx, max(2, food_need)))
                return 2.0, mn
            else:
                # Stone/Gold: valuable for buildings but send fewer workers
                value = RESOURCE_VALUES[resource]
                current = res.get(resource, 0)
                num = max(mn, min(mx, 2))
                # Higher value resources for buildings → moderate priority
                score = 10.0 + (value - 3) * 1.0
                # Diversity: don't hoard one type, but gold/stone > brick
                score += max(0, 3 - current) * 0.8
                return score, num

        # ── Civ cards: HIGH priority — we have wood to pay! ──
        if loc in CIV_CARD_LOCATIONS:
            slot_idx = CIV_CARD_LOCATIONS.index(loc)
            cost = slot_idx + 1
            card = _card_at_slot(state, slot_idx)

            # Can we pay with wood? That's the key!
            can_pay_wood = wood >= cost
            can_pay_any = total_res >= cost

            if can_pay_wood:
                # Excellent: pay with wood, costs only 3 pips per resource
                base = 22.0 - cost * 1.5  # slot1=20.5, slot2=19, slot3=17.5, slot4=16
            elif can_pay_any:
                # OK but suboptimal — we'd need to spend expensive resources
                base = 14.0 - cost * 2
            else:
                return 1.0, 1

            if card:
                if hasattr(card, 'symbol') and card.symbol:
                    delta = _green_score_if_add(state, pi, card.symbol)
                    base += delta * 1.5
                if hasattr(card, 'multiplier') and card.multiplier:
                    delta = _sand_score_if_add(state, pi, card.multiplier)
                    base += delta * 0.8

            return base, 1

        # ── Buildings: use expensive resources ──
        if loc in BUILDING_LOCATIONS:
            idx = BUILDING_LOCATIONS.index(loc)
            si = state["building_stacks"][idx] if idx < len(state["building_stacks"]) else {}
            tile = si.get("top")
            if tile:
                vp = _building_vp(tile, res)
                if vp is not None:
                    # Prefer buildings that use our expensive resources
                    score = 13.0 + vp * 0.3
                    if tile.building_type == BuildingType.ANY:
                        # ANY buildings: pay with gold/stone for max VP
                        if expensive_res >= 3:
                            score += 4.0
                    return score, 1
                return 3.0, 1
            return 0.0, 1

        return 0.0, mn

    def choose_tools(self, state, pi, dice_total, resource, available_tools):
        return _optimal_tools(dice_total, resource, available_tools)

    def choose_building_payment(self, state, pi, tile):
        """Pay for buildings with EXPENSIVE resources (maximize VP)."""
        res = _my_res(state, pi)
        if tile.building_type == BuildingType.FIXED:
            return tile.cost if all(res.get(r, 0) >= n for r, n in tile.cost.items()) else None
        elif tile.building_type == BuildingType.FLEXIBLE:
            return _make_flex_payment(res, tile.count, tile.min_types, maximize_vp=True)
        elif tile.building_type == BuildingType.ANY:
            # Pay with most expensive resources, EXCLUDE wood if possible
            total = sum(res.values())
            if total <= 0:
                return None
            count = min(7, total)
            # Try expensive-first payment excluding wood
            expensive_only = {r: v for r, v in res.items() if r != Resource.WOOD}
            exp_total = sum(expensive_only.values())
            if exp_total >= count:
                return _pay_most_expensive(expensive_only, count)
            # Mix: all expensive + fill with wood
            payment: Dict[Resource, int] = {}
            remaining = count
            for r in [Resource.GOLD, Resource.STONE, Resource.BRICK]:
                take = min(res.get(r, 0), remaining)
                if take > 0:
                    payment[r] = take
                    remaining -= take
            if remaining > 0 and res.get(Resource.WOOD, 0) >= remaining:
                payment[Resource.WOOD] = remaining
                remaining = 0
            return payment if remaining == 0 else _pay_most_expensive(res, count)
        return None

    def choose_card_payment(self, state, pi, cost):
        """Pay for civ cards with WOOD first (cheapest pip sacrifice)."""
        res = _my_res(state, pi)
        wood = res.get(Resource.WOOD, 0)

        if wood >= cost:
            # Pay entirely with wood — ideal!
            return {Resource.WOOD: cost}

        # Wood first, then cheapest other resources
        payment: Dict[Resource, int] = {}
        remaining = cost
        # Wood first
        wood_pay = min(wood, remaining)
        if wood_pay > 0:
            payment[Resource.WOOD] = wood_pay
            remaining -= wood_pay
        # Then brick, stone, gold (cheapest remaining)
        for r in [Resource.BRICK, Resource.STONE, Resource.GOLD]:
            if remaining <= 0:
                break
            avail = res.get(r, 0)
            take = min(avail, remaining)
            if take > 0:
                payment[r] = take
                remaining -= take

        return payment if remaining == 0 else _pay_cheapest(res, cost)

    def choose_resources(self, state, pi, count):
        """When choosing free resources, take what we need most for buildings."""
        res = _my_res(state, pi)
        # We have wood covered — take expensive resources
        result: Dict[Resource, int] = {}
        order = [Resource.GOLD, Resource.STONE, Resource.BRICK, Resource.WOOD]
        for _ in range(count):
            best_r = min(order, key=lambda r: res.get(r, 0) + result.get(r, 0))
            result[best_r] = result.get(best_r, 0) + 1
        return result

    def choose_feed_resources(self, state, pi, food_needed):
        """Sacrifice wood first for food (preserve expensive resources)."""
        res = _my_res(state, pi)
        # Wood first
        payment: Dict[Resource, int] = {}
        remaining = food_needed
        wood = res.get(Resource.WOOD, 0)
        wood_pay = min(wood, remaining)
        if wood_pay > 0:
            payment[Resource.WOOD] = wood_pay
            remaining -= wood_pay
        if remaining > 0:
            rest = _pay_cheapest(
                {r: v for r, v in res.items() if r != Resource.WOOD}, remaining
            )
            if rest:
                payment.update(rest)
        return payment


V3_STRATEGIES = {
    "WoodEngine": WoodEngine,
}
