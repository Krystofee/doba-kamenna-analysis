"""
Stone Age (Doba Kamenná) – Strategies.

Base ABC + two simple implementations:
  - RandomStrategy: uniformly random valid decisions
  - GreedyStrategy: maximize immediate value (resources, buildings, VP)
"""
from __future__ import annotations

import random
from abc import ABC, abstractmethod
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
    Resource,
)


class Strategy(ABC):
    """Base strategy class for Stone Age."""

    def __init__(self, name: str, seed: Optional[int] = None):
        self.name = name
        self.rng = random.Random(seed)
        self._thoughts: str = ""

    def think(self, msg: str) -> None:
        """Record strategy reasoning for logging."""
        self._thoughts = msg

    def get_thoughts(self) -> str:
        t = self._thoughts
        self._thoughts = ""
        return t

    @abstractmethod
    def choose_placement(
        self, state: dict, player_idx: int,
        available: List[Tuple[Location, int, int]],
    ) -> Tuple[Location, int]:
        """Choose (location, num_workers) from available placements."""

    @abstractmethod
    def choose_tools(
        self, state: dict, player_idx: int,
        dice_total: int, resource: Resource,
        available_tools: List[Tuple[int, int]],
    ) -> List[int]:
        """Choose tool indices to use for gathering."""

    @abstractmethod
    def choose_building_payment(
        self, state: dict, player_idx: int,
        tile: BuildingTile,
    ) -> Optional[Dict[Resource, int]]:
        """Choose resources to pay for a building. None = skip."""

    @abstractmethod
    def choose_card_payment(
        self, state: dict, player_idx: int,
        cost: int,
    ) -> Optional[Dict[Resource, int]]:
        """Choose resources to pay for a civ card. cost = num resources needed."""

    @abstractmethod
    def choose_resources(
        self, state: dict, player_idx: int,
        count: int,
    ) -> Dict[Resource, int]:
        """Choose N resources (for resource_choice card effects)."""

    @abstractmethod
    def choose_feed_resources(
        self, state: dict, player_idx: int,
        food_needed: int,
    ) -> Dict[Resource, int]:
        """Choose resources to sacrifice for feeding. Each resource = 1 food."""


# ─── Helpers ──────────────────────────────────────────────────────────────────


def _player_resources(state: dict, pi: int) -> Dict[Resource, int]:
    """Extract player resources from state view."""
    raw = state["players"][pi]["resources"]
    # Keys might be Resource enums or strings
    result: Dict[Resource, int] = {}
    for k, v in raw.items():
        if isinstance(k, Resource):
            result[k] = v
        else:
            result[Resource(k)] = v
    return result


def _total_resources(state: dict, pi: int) -> int:
    return sum(state["players"][pi]["resources"].values())


def _pay_cheapest(resources: Dict[Resource, int], count: int) -> Optional[Dict[Resource, int]]:
    """Pay `count` resources using cheapest first (wood < brick < stone < gold)."""
    order = [Resource.WOOD, Resource.BRICK, Resource.STONE, Resource.GOLD]
    payment: Dict[Resource, int] = {}
    remaining = count
    for r in order:
        avail = resources.get(r, 0)
        take = min(avail, remaining)
        if take > 0:
            payment[r] = take
            remaining -= take
        if remaining == 0:
            break
    return payment if remaining == 0 else None


def _pay_most_expensive(resources: Dict[Resource, int], count: int) -> Optional[Dict[Resource, int]]:
    """Pay `count` resources using most expensive first (gold > stone > brick > wood)."""
    order = [Resource.GOLD, Resource.STONE, Resource.BRICK, Resource.WOOD]
    payment: Dict[Resource, int] = {}
    remaining = count
    for r in order:
        avail = resources.get(r, 0)
        take = min(avail, remaining)
        if take > 0:
            payment[r] = take
            remaining -= take
        if remaining == 0:
            break
    return payment if remaining == 0 else None


def _can_pay_flex(resources: Dict[Resource, int], count: int, min_types: int) -> bool:
    """Check if we can pay count resources with at least min_types different types."""
    avail_types = [r for r in TRADEABLE_RESOURCES if resources.get(r, 0) > 0]
    if len(avail_types) < min_types:
        return False
    return sum(resources.get(r, 0) for r in avail_types) >= count


def _make_flex_payment(
    resources: Dict[Resource, int], count: int, min_types: int, maximize_vp: bool = True,
) -> Optional[Dict[Resource, int]]:
    """
    Create a valid payment for a flexible building.
    If maximize_vp: use most expensive resources.
    """
    if not _can_pay_flex(resources, count, min_types):
        return None

    if maximize_vp:
        order = [Resource.GOLD, Resource.STONE, Resource.BRICK, Resource.WOOD]
    else:
        order = [Resource.WOOD, Resource.BRICK, Resource.STONE, Resource.GOLD]

    avail_types = [r for r in order if resources.get(r, 0) > 0]

    payment: Dict[Resource, int] = {}
    remaining = count

    # First pass: ensure min_types by taking 1 from each available type
    types_placed = 0
    for r in order:
        if types_placed >= min_types:
            break
        if resources.get(r, 0) > 0:
            payment[r] = 1
            remaining -= 1
            types_placed += 1

    # Second pass: fill remaining with preferred order
    for r in order:
        if remaining <= 0:
            break
        avail = resources.get(r, 0) - payment.get(r, 0)
        take = min(avail, remaining)
        if take > 0:
            payment[r] = payment.get(r, 0) + take
            remaining -= take

    if remaining > 0:
        return None

    # Verify
    total = sum(payment.values())
    types_used = sum(1 for v in payment.values() if v > 0)
    if total != count or types_used < min_types:
        return None

    return payment


# ─── RandomStrategy ──────────────────────────────────────────────────────────


class RandomStrategy(Strategy):
    """
    Uniformly random valid decisions.
    Good baseline for comparison.
    """

    def choose_placement(
        self, state: dict, player_idx: int,
        available: List[Tuple[Location, int, int]],
    ) -> Tuple[Location, int]:
        loc, mn, mx = self.rng.choice(available)
        num = self.rng.randint(mn, mx)
        self.think(f"random: {loc.value} × {num}")
        return loc, num

    def choose_tools(
        self, state: dict, player_idx: int,
        dice_total: int, resource: Resource,
        available_tools: List[Tuple[int, int]],
    ) -> List[int]:
        # Use all tools (simple)
        return [idx for idx, _ in available_tools]

    def choose_building_payment(
        self, state: dict, player_idx: int,
        tile: BuildingTile,
    ) -> Optional[Dict[Resource, int]]:
        res = _player_resources(state, player_idx)

        if tile.building_type == BuildingType.FIXED:
            return tile.cost if all(res.get(r, 0) >= n for r, n in tile.cost.items()) else None

        elif tile.building_type == BuildingType.FLEXIBLE:
            return _make_flex_payment(res, tile.count, tile.min_types, maximize_vp=False)

        elif tile.building_type == BuildingType.ANY:
            total_avail = sum(res.values())
            if total_avail == 0:
                return None
            count = self.rng.randint(1, min(7, total_avail))
            return _pay_cheapest(res, count)

        return None

    def choose_card_payment(
        self, state: dict, player_idx: int, cost: int,
    ) -> Optional[Dict[Resource, int]]:
        res = _player_resources(state, player_idx)
        return _pay_cheapest(res, cost)

    def choose_resources(
        self, state: dict, player_idx: int, count: int,
    ) -> Dict[Resource, int]:
        # Random mix
        result: Dict[Resource, int] = {}
        for _ in range(count):
            r = self.rng.choice(GATHERING_RESOURCES)
            result[r] = result.get(r, 0) + 1
        return result

    def choose_feed_resources(
        self, state: dict, player_idx: int, food_needed: int,
    ) -> Dict[Resource, int]:
        res = _player_resources(state, player_idx)
        return _pay_cheapest(res, food_needed) or {}


# ─── GreedyStrategy ──────────────────────────────────────────────────────────


class GreedyStrategy(Strategy):
    """
    Greedy strategy that:
      - Early game: builds agriculture & tools foundation
      - Mid game: gathers diverse resources, buys civ cards & buildings
      - Throughout: balances resource diversity, card collection, building

    Uses heuristic placement priority scoring.
    """

    def choose_placement(
        self, state: dict, player_idx: int,
        available: List[Tuple[Location, int, int]],
    ) -> Tuple[Location, int]:
        me = state["players"][player_idx]
        round_num = state["round"]
        people = me["people"]
        food_track = me["food_track"]
        tools = me["tools"]
        res = {Resource(k) if isinstance(k, str) else k: v for k, v in me["resources"].items()}
        total_res = sum(res.values())

        best_score = -999.0
        best_loc = available[0][0]
        best_num = available[0][1]
        reasons = []

        for loc, mn, mx in available:
            score, num = self._score_placement(
                loc, mn, mx, round_num, people, food_track, tools, res,
                total_res, state, player_idx,
            )
            reasons.append(f"{loc.value}={score:.1f}")
            if score > best_score:
                best_score = score
                best_loc = loc
                best_num = num

        # Show top 3 options considered
        top_reasons = sorted(reasons, key=lambda x: -float(x.split("=")[1]))[:3]
        self.think(
            f"greedy: {best_loc.value}×{best_num} "
            f"(top: {', '.join(top_reasons)})"
        )
        return best_loc, best_num

    def _score_placement(
        self, loc: Location, mn: int, mx: int,
        round_num: int, people: int, food_track: int,
        tools: List[int], res: Dict[Resource, int],
        total_res: int, state: dict, player_idx: int,
    ) -> Tuple[float, int]:
        """Score a potential placement. Returns (score, num_workers)."""
        total_tools = sum(tools)

        # ── Infrastructure ─────────────────────────────────────────────
        if loc == Location.FIELD:
            if food_track < 3:
                return 25.0 - food_track * 3, 1
            elif food_track < 6:
                return 12.0 - food_track, 1
            else:
                return 3.0, 1

        if loc == Location.TOOL_MAKER:
            if total_tools < 4:
                return 22.0 - total_tools * 2, 1
            elif total_tools < 8:
                return 12.0 - total_tools, 1
            else:
                return 3.0, 1

        if loc == Location.HUT:
            if round_num <= 3 and people < 7:
                return 20.0 - people, 2
            elif people < 8:
                return 12.0 - people, 2
            else:
                return 3.0, 2

        # ── Civilization cards (HIGH PRIORITY) ─────────────────────────
        if loc in CIV_CARD_LOCATIONS:
            slot_idx = CIV_CARD_LOCATIONS.index(loc)
            cost = slot_idx + 1

            # Can we afford it after gathering this round?
            can_afford_now = total_res >= cost
            can_likely_afford = total_res + people * 1.5 >= cost  # rough estimate

            if not can_likely_afford:
                return -10.0, 1

            # Base value: civ cards are very important!
            base = 18.0 - cost * 2  # slot 1=16, slot 2=14, slot 3=12, slot 4=10

            # Bonus for specific card types
            card = state.get("civ_display_cards", [None] * 4)[slot_idx] if slot_idx < 4 else None
            if card:
                if hasattr(card, 'multiplier') and card.multiplier:
                    base += 3.0  # multiplier cards stack well
                if hasattr(card, 'symbol') and card.symbol:
                    # Check if we already have this symbol
                    my_symbols = set()
                    for cd in me.get("civ_card_details", []) if (me := state["players"][player_idx]) else []:
                        if cd.get("symbol"):
                            my_symbols.add(cd["symbol"])
                    if card.symbol not in my_symbols:
                        base += 4.0  # new symbol = very valuable for set scoring

            if not can_afford_now:
                base -= 5.0  # discount if we can't afford yet

            return base, 1

        # ── Resource gathering ─────────────────────────────────────────
        if loc in RESOURCE_LOCATIONS:
            resource = LOCATION_RESOURCE[loc]

            if resource == Resource.FOOD:
                # Hunting: only when really needed
                food_needed = people - food_track
                food = state["players"][player_idx]["food"]
                if food < food_needed * 2:
                    num = max(mn, min(mx, food_needed))
                    return 6.0 + (2.0 if food < food_needed else 0), max(mn, num)
                else:
                    return 1.0, mn  # low priority, just dump leftovers

            # Non-food resources: consider diversity!
            value = RESOURCE_VALUES[resource]
            current_amount = res.get(resource, 0)

            # Base: expected resource gain
            num = max(mn, min(mx, 3))
            avg_per_worker = 3.5 + total_tools * 0.15  # rough tool bonus
            expected_gain = (avg_per_worker * num) / value

            # Diversity bonus: prefer resources we have less of
            diversity_bonus = max(0, 5 - current_amount) * 0.5

            # Value bonus: higher value resources score more VP in buildings
            value_bonus = (value - 3) * 0.8  # wood=0, brick=0.8, stone=1.6, gold=2.4

            # Need assessment: check what top buildings need
            building_need = self._resource_need_for_buildings(resource, state)

            score = 8.0 + expected_gain * 1.2 + diversity_bonus + value_bonus + building_need
            return score, num

        # ── Buildings ──────────────────────────────────────────────────
        if loc in BUILDING_LOCATIONS:
            idx = BUILDING_LOCATIONS.index(loc)
            if idx < len(state["building_stacks"]):
                stack_info = state["building_stacks"][idx]
                tile = stack_info.get("top")
                if tile:
                    score = self._score_building_placement(tile, res, total_res)
                    return score, 1
            return 0.0, 1

        return 0.0, mn

    def _resource_need_for_buildings(self, resource: Resource, state: dict) -> float:
        """Score how much we need this resource for available buildings."""
        bonus = 0.0
        for stack_info in state.get("building_stacks", []):
            tile = stack_info.get("top")
            if tile and tile.building_type == BuildingType.FIXED and tile.cost:
                needed = tile.cost.get(resource, 0)
                if needed > 0:
                    bonus += needed * 1.0
        return min(bonus, 3.0)  # cap

    def _score_building_placement(
        self, tile: BuildingTile, res: Dict[Resource, int], total_res: int,
    ) -> float:
        """Score how attractive a building placement is."""
        if tile.building_type == BuildingType.FIXED:
            if all(res.get(r, 0) >= n for r, n in tile.cost.items()):
                return 14.0 + tile.fixed_vp * 0.3
            else:
                # How close are we?
                missing = sum(max(0, n - res.get(r, 0)) for r, n in tile.cost.items())
                if missing <= 2:
                    return 6.0  # might get it after gathering
                return 1.0  # too expensive

        elif tile.building_type == BuildingType.FLEXIBLE:
            if _can_pay_flex(res, tile.count, tile.min_types):
                # Calculate expected VP
                payment = _make_flex_payment(res, tile.count, tile.min_types, maximize_vp=True)
                if payment:
                    vp = sum(RESOURCE_PIPS[r] * n for r, n in payment.items())
                    return 13.0 + vp * 0.3
            avail_types = sum(1 for r in TRADEABLE_RESOURCES if res.get(r, 0) > 0)
            if avail_types >= tile.min_types and total_res >= tile.count - 2:
                return 5.0  # might afford after gathering
            return 1.0

        elif tile.building_type == BuildingType.ANY:
            if total_res > 0:
                payable = min(7, total_res)
                max_vp = payable * 6  # assuming all gold (max)
                actual_payment = _make_flex_payment(res, payable, 1, maximize_vp=True) or _pay_most_expensive(res, payable)
                if actual_payment:
                    vp = sum(RESOURCE_PIPS[r] * n for r, n in actual_payment.items())
                    return 12.0 + vp * 0.2
                return 8.0 + payable * 0.5
            return 1.0

        return 5.0

    def choose_tools(
        self, state: dict, player_idx: int,
        dice_total: int, resource: Resource,
        available_tools: List[Tuple[int, int]],
    ) -> List[int]:
        """Use tools optimally: only use if it gains at least 1 more resource."""
        divisor = RESOURCE_VALUES[resource]
        current_amount = dice_total // divisor

        # Sort tools by value (ascending) for efficient usage
        sorted_tools = sorted(available_tools, key=lambda t: t[1])

        used: List[int] = []
        running_total = dice_total
        for idx, value in sorted_tools:
            new_total = running_total + value
            new_amount = new_total // divisor
            if new_amount > running_total // divisor:
                used.append(idx)
                running_total = new_total

        return used

    def choose_building_payment(
        self, state: dict, player_idx: int,
        tile: BuildingTile,
    ) -> Optional[Dict[Resource, int]]:
        res = _player_resources(state, player_idx)

        if tile.building_type == BuildingType.FIXED:
            return tile.cost if all(res.get(r, 0) >= n for r, n in tile.cost.items()) else None

        elif tile.building_type == BuildingType.FLEXIBLE:
            return _make_flex_payment(res, tile.count, tile.min_types, maximize_vp=True)

        elif tile.building_type == BuildingType.ANY:
            # Pay as many expensive resources as possible (up to 7)
            total_avail = sum(res.values())
            if total_avail == 0:
                return None
            count = min(7, total_avail)
            return _pay_most_expensive(res, count)

        return None

    def choose_card_payment(
        self, state: dict, player_idx: int, cost: int,
    ) -> Optional[Dict[Resource, int]]:
        """Pay for civ cards with cheapest resources."""
        res = _player_resources(state, player_idx)
        return _pay_cheapest(res, cost)

    def choose_resources(
        self, state: dict, player_idx: int, count: int,
    ) -> Dict[Resource, int]:
        """Choose resources we need most (for diversity)."""
        res = _player_resources(state, player_idx)
        # Pick resources we have least of
        result: Dict[Resource, int] = {}
        remaining = count
        for _ in range(count):
            # Find resource with lowest count
            best_r = min(GATHERING_RESOURCES, key=lambda r: res.get(r, 0) + result.get(r, 0))
            result[best_r] = result.get(best_r, 0) + 1
            remaining -= 1
        return result

    def choose_feed_resources(
        self, state: dict, player_idx: int, food_needed: int,
    ) -> Dict[Resource, int]:
        """Sacrifice cheapest resources for food."""
        res = _player_resources(state, player_idx)
        return _pay_cheapest(res, food_needed) or {}
