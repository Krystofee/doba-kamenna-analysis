"""
Stone Age (Doba Kamenná) – Game engine.

Complete game simulation with all phases:
  1. Worker placement (round-robin, one location per turn)
  2. Action resolution (infrastructure → gathering → buildings → cards)
  3. Feeding (food_track + food tokens + resources, or -10 VP penalty)
  4. Cleanup & end-game check
"""
from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple

from stone_age.game_data import (
    BUILDING_LOCATIONS,
    CIV_CARD_COSTS,
    CIV_CARD_LOCATIONS,
    FEED_PENALTY,
    GATHERING_RESOURCES,
    LOCATION_RESOURCE,
    MAX_FOOD_TRACK,
    MAX_PEOPLE,
    MAX_TOOL_VALUE,
    MAX_TOOLS,
    RESOURCE_AREA_CAPACITY,
    RESOURCE_LOCATIONS,
    RESOURCE_PIPS,
    RESOURCE_VALUES,
    STARTING_FOOD,
    STARTING_PEOPLE,
    SUPPLY_COUNTS,
    TRADEABLE_RESOURCES,
    BuildingTile,
    BuildingType,
    CardEffect,
    CardEffectType,
    CivilizationCard,
    CivSymbol,
    Location,
    MultiplierType,
    Resource,
)

if TYPE_CHECKING:
    from stone_age.strategy import Strategy


# ─── Player State ─────────────────────────────────────────────────────────────


@dataclass
class PlayerState:
    idx: int
    people: int = STARTING_PEOPLE
    food: int = STARTING_FOOD
    food_track: int = 0  # agriculture level 0..10
    resources: Dict[Resource, int] = field(default_factory=lambda: {
        Resource.WOOD: 0, Resource.BRICK: 0,
        Resource.STONE: 0, Resource.GOLD: 0,
    })
    tools: List[int] = field(default_factory=lambda: [0, 0, 0])
    tools_used: List[bool] = field(default_factory=lambda: [False, False, False])
    one_time_tools: List[int] = field(default_factory=list)
    score: int = 0
    civ_cards: List[CivilizationCard] = field(default_factory=list)
    buildings_built: int = 0

    @property
    def total_resources(self) -> int:
        return sum(self.resources.values())

    @property
    def total_tool_value(self) -> int:
        return sum(self.tools)

    @property
    def available_tools(self) -> List[Tuple[int, int]]:
        """Return (index, value) for unused permanent tools with value > 0."""
        return [(i, v) for i, v in enumerate(self.tools) if v > 0 and not self.tools_used[i]]

    def can_afford(self, cost: Dict[Resource, int]) -> bool:
        return all(self.resources.get(r, 0) >= n for r, n in cost.items())

    def pay_resources(self, cost: Dict[Resource, int]) -> None:
        for r, n in cost.items():
            self.resources[r] -= n
            assert self.resources[r] >= 0

    def add_resource(self, resource: Resource, amount: int) -> None:
        if resource == Resource.FOOD:
            self.food += amount
        else:
            self.resources[resource] = self.resources.get(resource, 0) + amount

    def improve_tool(self) -> bool:
        """Improve lowest tool by 1. Returns False if all maxed."""
        for i in range(MAX_TOOLS):
            if self.tools[i] < MAX_TOOL_VALUE:
                self.tools[i] += 1
                return True
        return False

    def reset_tools(self) -> None:
        self.tools_used = [False] * MAX_TOOLS


# ─── Game Result ──────────────────────────────────────────────────────────────


@dataclass
class RoundSnapshot:
    """Per-player state captured at end of each round."""
    round_num: int
    player_idx: int
    score: int
    food: int
    wood: int
    brick: int
    stone: int
    gold: int
    food_track: int
    tool_value: int
    people: int
    buildings_built: int
    civ_cards: int


@dataclass
class GameResult:
    num_players: int
    num_rounds: int
    scores: List[int]
    strategy_names: List[str]
    winner: int  # player index
    score_breakdown: List[Dict[str, int]]  # per-player breakdown
    log: List[str]
    # round_history[round_idx] = list of RoundSnapshot per player
    round_history: List[List[dict]] = field(default_factory=list)

    def summary(self) -> str:
        lines = [f"Game finished in {self.num_rounds} rounds."]
        for i in range(self.num_players):
            marker = " 🏆" if i == self.winner else ""
            bd = self.score_breakdown[i]
            lines.append(
                f"  P{i} ({self.strategy_names[i]}): {self.scores[i]} VP"
                f" [during={bd['during_game']}, green={bd['green_cards']}, "
                f"sand={bd['sand_cards']}, leftover={bd['leftover_resources']}]{marker}"
            )
        return "\n".join(lines)


# ─── Game Engine ──────────────────────────────────────────────────────────────


class StoneAgeEngine:
    """
    Full Stone Age game simulation.

    Usage:
        engine = StoneAgeEngine(
            num_players=2,
            strategies=[RandomStrategy("Alice"), GreedyStrategy("Bob")],
            seed=42,
        )
        result = engine.run()
    """

    def __init__(
        self,
        num_players: int,
        strategies: List[Strategy],
        seed: Optional[int] = None,
        verbose: bool = True,
    ):
        assert 2 <= num_players <= 4, "Stone Age supports 2-4 players"
        assert len(strategies) == num_players

        self.num_players = num_players
        self.strategies = strategies
        self.rng = random.Random(seed)
        self.verbose = verbose

        # State
        self.players: List[PlayerState] = []
        self.civ_deck: List[CivilizationCard] = []
        self.civ_display: List[Optional[CivilizationCard]] = []
        self.building_stacks: List[List[BuildingTile]] = []
        self.round_number: int = 0
        self.start_player: int = 0
        self.game_over: bool = False
        self.end_triggered: bool = False

        # Current round placements: player_idx → {location: num_workers}
        self.placements: Dict[int, Dict[Location, int]] = {}

        # Logging
        self.log: List[str] = []
        self.round_history: List[List[dict]] = []  # round snapshots
        self.num_civ_card_slots: int = 4  # 4 for 3-4 players, some rules say 3 for 2p

    # ── Setup ─────────────────────────────────────────────────────────────

    def _setup(self) -> None:
        # Players
        self.players = [PlayerState(idx=i) for i in range(self.num_players)]

        # Civilization deck (shuffled)
        from stone_age.game_data import create_all_civ_cards
        self.civ_deck = create_all_civ_cards()
        self.rng.shuffle(self.civ_deck)

        # Civ display: 4 slots (or 3 for 2 players in some variants)
        self.num_civ_card_slots = 4
        self.civ_display = [None] * self.num_civ_card_slots

        # Building stacks: num_players stacks of 7 tiles each
        from stone_age.game_data import create_all_building_tiles
        all_tiles = create_all_building_tiles()
        self.rng.shuffle(all_tiles)
        self.building_stacks = []
        for i in range(self.num_players):
            start = i * 7
            self.building_stacks.append(all_tiles[start:start + 7])

        self._refill_civ_display()

    def _refill_civ_display(self) -> None:
        """Fill empty civilization card display slots from deck."""
        for i in range(self.num_civ_card_slots):
            if self.civ_display[i] is None and self.civ_deck:
                self.civ_display[i] = self.civ_deck.pop()

    # ── Main loop ─────────────────────────────────────────────────────────

    def run(self) -> GameResult:
        self._setup()
        self._log(f"=== Stone Age: {self.num_players} players ===")
        for i, s in enumerate(self.strategies):
            self._log(f"  P{i}: {s.name}")

        while not self.game_over:
            self.round_number += 1
            self._play_round()

        return self._build_result()

    def _play_round(self) -> None:
        self._log(f"\n{'='*60}")
        self._log(f"ROUND {self.round_number} (start player: P{self.start_player})")
        self._log(f"{'='*60}")
        self._log_scores("Start of round")

        self._refill_civ_display()
        self._placement_phase()
        self._resolution_phase()
        self._feeding_phase()
        self._capture_round_snapshot()
        self._cleanup_phase()
        self._check_game_end()

    # ── Phase 1: Worker Placement ─────────────────────────────────────────

    def _placement_phase(self) -> None:
        self._log("\n--- Placement Phase ---")
        self.placements = {i: {} for i in range(self.num_players)}
        unplaced = {i: self.players[i].people for i in range(self.num_players)}

        current = self.start_player
        max_iterations = 200  # safety
        iteration = 0
        while any(u > 0 for u in unplaced.values()):
            iteration += 1
            if iteration > max_iterations:
                self._log("WARNING: Placement phase exceeded max iterations, forcing remaining to hunting")
                for pi in range(self.num_players):
                    if unplaced[pi] > 0 and Location.HUNTING not in self.placements[pi]:
                        self.placements[pi][Location.HUNTING] = unplaced[pi]
                        unplaced[pi] = 0
                break

            if unplaced[current] > 0:
                available = self._get_available_placements(current, unplaced[current])
                if not available:
                    # Should never happen (hunting is always available)
                    self._log(f"  P{current}: no placements available, skipping")
                else:
                    strategy = self.strategies[current]
                    state_view = self._create_state_view()
                    loc, num = strategy.choose_placement(state_view, current, available)

                    # Validate
                    valid = [(l, mn, mx) for l, mn, mx in available if l == loc]
                    if not valid:
                        # Fallback: hunting
                        loc = Location.HUNTING
                        num = unplaced[current]
                        self._log(f"  P{current}: invalid placement, falling back to hunting")
                    else:
                        _, mn, mx = valid[0]
                        num = max(mn, min(mx, num))

                    self.placements[current][loc] = num
                    unplaced[current] -= num

                    # Log strategy thinking
                    thoughts = strategy.get_thoughts()
                    if thoughts:
                        self._log(f"  P{current} ({strategy.name}) thinks: {thoughts}")
                    self._log(f"  P{current}: places {num} worker(s) at {loc.value}")

            current = (current + 1) % self.num_players

    def _get_available_placements(
        self, player_idx: int, workers_left: int,
    ) -> List[Tuple[Location, int, int]]:
        """
        Return available placements as (location, min_workers, max_workers).

        Implements player-count scaling rules:
          - 2-3 players: only 2 of {Field, Hut, Tool Maker} may be occupied per round
          - Resource areas per-player limits: 2p=1 player, 3p=2 players, 4p=no limit
        """
        already_placed = self.placements[player_idx]
        result: List[Tuple[Location, int, int]] = []

        # ── Hunting grounds: always available, 1..workers_left ──
        if Location.HUNTING not in already_placed:
            result.append((Location.HUNTING, 1, workers_left))

        # ── Resource areas (forest, clay, quarry, river) ──
        # Player-count restriction: how many DIFFERENT players may occupy each area
        #   2 players: only 1 player per area (exclusive!)
        #   3 players: max 2 players per area
        #   4 players: unlimited (up to 7 workers total)
        max_players_per_area = {2: 1, 3: 2}.get(self.num_players, self.num_players)

        for loc in [Location.FOREST, Location.CLAY_PIT, Location.QUARRY, Location.RIVER]:
            if loc in already_placed:
                continue
            # Count distinct players already at this area
            players_there = sum(
                1 for pi in range(self.num_players)
                if self.placements[pi].get(loc, 0) > 0
            )
            if players_there >= max_players_per_area:
                continue  # area blocked for this player
            # Worker capacity check (7 total across all players)
            total_workers = sum(
                self.placements[pi].get(loc, 0) for pi in range(self.num_players)
            )
            remaining_capacity = RESOURCE_AREA_CAPACITY - total_workers
            if remaining_capacity > 0:
                max_w = min(workers_left, remaining_capacity)
                result.append((loc, 1, max_w))

        # ── Infrastructure: Field, Hut, Tool Maker ──
        # 2-3 player rule: only 2 of these 3 may be occupied per round.
        # 4 players: all 3 available (each still exclusive to 1 player).
        infra_locations = [Location.TOOL_MAKER, Location.FIELD, Location.HUT]
        occupied_infra = sum(
            1 for loc in infra_locations
            if any(loc in self.placements[pi] for pi in range(self.num_players))
        )
        infra_limit = 2 if self.num_players <= 3 else 3

        for loc in infra_locations:
            if loc in already_placed:
                continue
            # Exclusive: only 1 player per location
            taken_by_other = any(
                loc in self.placements[pi]
                for pi in range(self.num_players) if pi != player_idx
            )
            if taken_by_other:
                continue
            # 2-of-3 rule: if this location is NOT yet occupied,
            # check if adding it would exceed the limit
            loc_is_occupied = any(
                loc in self.placements[pi] for pi in range(self.num_players)
            )
            if not loc_is_occupied and occupied_infra >= infra_limit:
                continue  # blocked: already 2 of 3 occupied
            # Location-specific worker requirements
            if loc == Location.HUT:
                if workers_left >= 2:
                    result.append((loc, 2, 2))
            else:
                result.append((loc, 1, 1))

        # ── Civilization cards: 1 worker each, per slot ──
        active_slots = CIV_CARD_LOCATIONS[:self.num_civ_card_slots]
        for loc in active_slots:
            if loc in already_placed:
                continue
            occupied = any(loc in self.placements[pi] for pi in range(self.num_players))
            slot_idx = active_slots.index(loc)
            has_card = slot_idx < len(self.civ_display) and self.civ_display[slot_idx] is not None
            if not occupied and has_card:
                result.append((loc, 1, 1))

        # ── Building stacks: 1 worker each, per stack ──
        for i, loc in enumerate(BUILDING_LOCATIONS[:len(self.building_stacks)]):
            if loc in already_placed:
                continue
            occupied = any(loc in self.placements[pi] for pi in range(self.num_players))
            has_tile = len(self.building_stacks[i]) > 0
            if not occupied and has_tile:
                result.append((loc, 1, 1))

        return result

    # ── Phase 2: Action Resolution ────────────────────────────────────────

    def _resolution_phase(self) -> None:
        self._log("\n--- Resolution Phase ---")
        for offset in range(self.num_players):
            pi = (self.start_player + offset) % self.num_players
            self._resolve_player(pi)

    def _resolve_player(self, pi: int) -> None:
        p = self.players[pi]
        placed = self.placements[pi]
        if not placed:
            return

        self._log(f"\n  P{pi} ({self.strategies[pi].name}) resolves:")

        # 1) Infrastructure: tool maker, field, hut
        if Location.TOOL_MAKER in placed:
            self._resolve_tool_maker(pi)
        if Location.FIELD in placed:
            self._resolve_field(pi)
        if Location.HUT in placed:
            self._resolve_hut(pi)

        # 2) Resource gathering
        for loc in RESOURCE_LOCATIONS:
            if loc in placed:
                self._resolve_gathering(pi, loc, placed[loc])

        # 3) Buildings
        for i, loc in enumerate(BUILDING_LOCATIONS[:len(self.building_stacks)]):
            if loc in placed:
                self._resolve_building(pi, i)

        # 4) Civilization cards
        active_slots = CIV_CARD_LOCATIONS[:self.num_civ_card_slots]
        for slot_idx, loc in enumerate(active_slots):
            if loc in placed:
                self._resolve_civ_card(pi, slot_idx)

    def _resolve_tool_maker(self, pi: int) -> None:
        p = self.players[pi]
        if p.improve_tool():
            self._log(f"    Tool maker: tools now {p.tools}")
        else:
            self._log(f"    Tool maker: all tools maxed!")

    def _resolve_field(self, pi: int) -> None:
        p = self.players[pi]
        if p.food_track < MAX_FOOD_TRACK:
            p.food_track += 1
            self._log(f"    Field: food track → {p.food_track}")
        else:
            self._log(f"    Field: food track already at max ({MAX_FOOD_TRACK})")

    def _resolve_hut(self, pi: int) -> None:
        p = self.players[pi]
        if p.people < MAX_PEOPLE:
            p.people += 1
            self._log(f"    Hut: new person! people → {p.people}")
        else:
            self._log(f"    Hut: already at max people ({MAX_PEOPLE})")

    def _resolve_gathering(self, pi: int, loc: Location, num_workers: int) -> None:
        p = self.players[pi]
        resource = LOCATION_RESOURCE[loc]
        divisor = RESOURCE_VALUES[resource]

        # Roll dice
        dice = [self.rng.randint(1, 6) for _ in range(num_workers)]
        dice_total = sum(dice)

        # Ask strategy about tool usage
        available_tools = p.available_tools[:]
        # Include one-time tools
        ot_tools = [(100 + i, v) for i, v in enumerate(p.one_time_tools)]
        all_tools = available_tools + ot_tools

        tool_indices: List[int] = []
        if all_tools:
            state_view = self._create_state_view()
            tool_indices = self.strategies[pi].choose_tools(
                state_view, pi, dice_total, resource, all_tools,
            )

        tool_bonus = 0
        used_ot_indices: List[int] = []  # track one-time tools to remove
        for idx in tool_indices:
            if idx >= 100:
                ot_idx = idx - 100
                if 0 <= ot_idx < len(p.one_time_tools):
                    tool_bonus += p.one_time_tools[ot_idx]
                    used_ot_indices.append(ot_idx)
            elif 0 <= idx < MAX_TOOLS and not p.tools_used[idx] and p.tools[idx] > 0:
                tool_bonus += p.tools[idx]
                p.tools_used[idx] = True

        # Remove one-time tools (in reverse order to keep indices valid)
        for ot_idx in sorted(used_ot_indices, reverse=True):
            p.one_time_tools.pop(ot_idx)

        total = dice_total + tool_bonus
        amount = total // divisor

        p.add_resource(resource, amount)

        tool_str = f" +tools({tool_bonus})" if tool_bonus else ""
        self._log(
            f"    {loc.value}: rolled {dice}={dice_total}{tool_str}, "
            f"total={total}/{divisor} → {amount} {resource.value}"
        )

    def _resolve_building(self, pi: int, stack_idx: int) -> None:
        p = self.players[pi]
        if not self.building_stacks[stack_idx]:
            self._log(f"    Building stack {stack_idx+1}: empty!")
            return

        tile = self.building_stacks[stack_idx][-1]  # top tile = last in list

        if tile.building_type == BuildingType.FIXED:
            if p.can_afford(tile.cost):
                p.pay_resources(tile.cost)
                vp = tile.fixed_vp
                p.score += vp
                p.buildings_built += 1
                self.building_stacks[stack_idx].pop()
                self._log(f"    Building: paid {_fmt_cost(tile.cost)} → {vp} VP")
            else:
                self._log(f"    Building: can't afford {_fmt_cost(tile.cost)}, skip")

        elif tile.building_type == BuildingType.FLEXIBLE:
            state_view = self._create_state_view()
            payment = self.strategies[pi].choose_building_payment(state_view, pi, tile)
            if payment and self._validate_flex_payment(p, tile, payment):
                p.pay_resources(payment)
                vp = sum(RESOURCE_PIPS[r] * n for r, n in payment.items())
                p.score += vp
                p.buildings_built += 1
                self.building_stacks[stack_idx].pop()
                self._log(f"    Building(flex): paid {_fmt_cost(payment)} → {vp} VP")
            else:
                self._log(f"    Building(flex): invalid/no payment, skip")

        elif tile.building_type == BuildingType.ANY:
            state_view = self._create_state_view()
            payment = self.strategies[pi].choose_building_payment(state_view, pi, tile)
            if payment and self._validate_any_payment(p, payment):
                p.pay_resources(payment)
                vp = sum(RESOURCE_PIPS[r] * n for r, n in payment.items())
                p.score += vp
                p.buildings_built += 1
                self.building_stacks[stack_idx].pop()
                self._log(f"    Building(any): paid {_fmt_cost(payment)} → {vp} VP")
            else:
                self._log(f"    Building(any): invalid/no payment, skip")

    def _validate_flex_payment(
        self, p: PlayerState, tile: BuildingTile, payment: Dict[Resource, int],
    ) -> bool:
        """Validate payment for a FLEXIBLE building."""
        total = sum(payment.values())
        types_used = sum(1 for v in payment.values() if v > 0)
        if total != tile.count:
            return False
        if types_used < tile.min_types:
            return False
        return p.can_afford(payment)

    def _validate_any_payment(
        self, p: PlayerState, payment: Dict[Resource, int],
    ) -> bool:
        """Validate payment for an ANY building (1-7 resources)."""
        total = sum(payment.values())
        if total < 1 or total > 7:
            return False
        return p.can_afford(payment)

    def _resolve_civ_card(self, pi: int, slot_idx: int) -> None:
        p = self.players[pi]
        if slot_idx >= len(self.civ_display) or self.civ_display[slot_idx] is None:
            self._log(f"    Civ card slot {slot_idx+1}: no card!")
            return

        card = self.civ_display[slot_idx]
        cost_count = CIV_CARD_COSTS[CIV_CARD_LOCATIONS[slot_idx]]

        # Pay resources
        if p.total_resources < cost_count:
            self._log(f"    Civ card '{card.name}': can't afford {cost_count} resources, skip")
            return

        state_view = self._create_state_view()
        payment = self.strategies[pi].choose_card_payment(state_view, pi, cost_count)
        if not payment or sum(payment.values()) != cost_count or not p.can_afford(payment):
            self._log(f"    Civ card '{card.name}': invalid payment, skip")
            return

        p.pay_resources(payment)
        self.civ_display[slot_idx] = None

        # Resolve immediate effect
        self._resolve_card_effect(pi, card)

        # Keep card for end-game scoring
        p.civ_cards.append(card)
        self._log(f"    Civ card '{card.name}': paid {_fmt_cost(payment)}, effect={card.effect}")

    def _resolve_card_effect(self, pi: int, card: CivilizationCard) -> None:
        p = self.players[pi]
        eff = card.effect

        if eff.effect_type == CardEffectType.FOOD:
            p.food += eff.value

        elif eff.effect_type == CardEffectType.VP:
            p.score += eff.value

        elif eff.effect_type == CardEffectType.TOOL_UP:
            p.improve_tool()

        elif eff.effect_type == CardEffectType.AGRI_UP:
            if p.food_track < MAX_FOOD_TRACK:
                p.food_track += 1

        elif eff.effect_type == CardEffectType.ONE_TIME_TOOL:
            p.one_time_tools.append(eff.value)

        elif eff.effect_type == CardEffectType.RESOURCE_CHOICE:
            state_view = self._create_state_view()
            chosen = self.strategies[pi].choose_resources(state_view, pi, eff.value)
            total = sum(chosen.values())
            if total != eff.value:
                # Fallback: give wood
                p.resources[Resource.WOOD] += eff.value
            else:
                for r, n in chosen.items():
                    p.add_resource(r, n)

        elif eff.effect_type == CardEffectType.SPECIFIC_RESOURCE:
            p.add_resource(eff.resource, eff.value)

        elif eff.effect_type == CardEffectType.POTPOURRI:
            self._resolve_potpourri(pi)

        elif eff.effect_type == CardEffectType.EXTRA_CARD:
            if self.civ_deck:
                extra = self.civ_deck.pop()
                self._resolve_card_effect(pi, extra)
                p.civ_cards.append(extra)
                self._log(f"    Extra card: '{extra.name}' (effect={extra.effect})")

    def _resolve_potpourri(self, pi: int) -> None:
        """Roll dice = #players; each die: 1-2=food, 3=wood, 4=brick, 5=stone, 6=gold."""
        p = self.players[pi]
        dice = [self.rng.randint(1, 6) for _ in range(self.num_players)]
        gains: Dict[str, int] = {}
        for d in dice:
            if d <= 2:
                p.food += 1
                gains["food"] = gains.get("food", 0) + 1
            elif d == 3:
                p.resources[Resource.WOOD] += 1
                gains["wood"] = gains.get("wood", 0) + 1
            elif d == 4:
                p.resources[Resource.BRICK] += 1
                gains["brick"] = gains.get("brick", 0) + 1
            elif d == 5:
                p.resources[Resource.STONE] += 1
                gains["stone"] = gains.get("stone", 0) + 1
            else:
                p.resources[Resource.GOLD] += 1
                gains["gold"] = gains.get("gold", 0) + 1
        self._log(f"    Potpourri: rolled {dice} → {gains}")

    # ── Phase 3: Feeding ──────────────────────────────────────────────────

    def _feeding_phase(self) -> None:
        self._log("\n--- Feeding Phase ---")
        for pi in range(self.num_players):
            self._feed_player(pi)

    def _feed_player(self, pi: int) -> None:
        p = self.players[pi]
        needed = p.people

        # Food from agriculture track
        auto_food = p.food_track
        p.food += auto_food

        if p.food >= needed:
            p.food -= needed
            self._log(
                f"  P{pi}: needs {needed} food, "
                f"has {auto_food} from track + {p.food + needed - auto_food} tokens → OK "
                f"(remaining: {p.food} food)"
            )
        else:
            shortfall = needed - p.food
            p.food = 0

            # Ask strategy which resources to sacrifice
            state_view = self._create_state_view()
            sacrifice = self.strategies[pi].choose_feed_resources(state_view, pi, shortfall)

            sacrificed = 0
            if sacrifice:
                for r, n in sacrifice.items():
                    actual = min(n, p.resources.get(r, 0))
                    p.resources[r] -= actual
                    sacrificed += actual

            if sacrificed >= shortfall:
                self._log(
                    f"  P{pi}: needs {needed} food, short {shortfall}, "
                    f"sacrificed {_fmt_cost(sacrifice)} → OK"
                )
            else:
                # Penalty!
                p.score += FEED_PENALTY
                self._log(
                    f"  P{pi}: needs {needed} food, short {shortfall - sacrificed} "
                    f"after sacrifice → {FEED_PENALTY} VP penalty! (score={p.score})"
                )

    # ── Phase 4: Cleanup & End Check ──────────────────────────────────────

    def _capture_round_snapshot(self) -> None:
        """Capture per-player state at end of round (after feeding)."""
        snapshots = []
        for p in self.players:
            snapshots.append({
                "round": self.round_number,
                "player": p.idx,
                "score": p.score,
                "food": p.food,
                "wood": p.resources.get(Resource.WOOD, 0),
                "brick": p.resources.get(Resource.BRICK, 0),
                "stone": p.resources.get(Resource.STONE, 0),
                "gold": p.resources.get(Resource.GOLD, 0),
                "food_track": p.food_track,
                "tool_value": p.total_tool_value,
                "people": p.people,
                "buildings": p.buildings_built,
                "civ_cards": len(p.civ_cards),
            })
        self.round_history.append(snapshots)

    def _cleanup_phase(self) -> None:
        # Reset tool usage
        for p in self.players:
            p.reset_tools()

        # Advance start player
        self.start_player = (self.start_player + 1) % self.num_players

    def _check_game_end(self) -> None:
        """Check if game should end after this round."""
        if self.end_triggered:
            self.game_over = True
            return

        # Condition 1: Any building stack is empty
        for i, stack in enumerate(self.building_stacks):
            if len(stack) == 0:
                self._log(f"\n⚡ Game end triggered: building stack {i+1} is empty!")
                self.end_triggered = True
                self.game_over = True
                return

        # Condition 2: Can't fill civ card display
        empty_slots = sum(1 for c in self.civ_display if c is None)
        if empty_slots > 0 and len(self.civ_deck) < empty_slots:
            self._log(f"\n⚡ Game end triggered: not enough civ cards to fill display!")
            self.end_triggered = True
            self.game_over = True
            return

        # Safety: max rounds
        if self.round_number >= 50:
            self._log(f"\n⚡ Game end: max rounds (50) reached!")
            self.game_over = True

    # ── Final Scoring ─────────────────────────────────────────────────────

    def _build_result(self) -> GameResult:
        self._log(f"\n{'='*60}")
        self._log("FINAL SCORING")
        self._log(f"{'='*60}")

        breakdowns: List[Dict[str, int]] = []
        for pi in range(self.num_players):
            bd = self._final_score_player(pi)
            breakdowns.append(bd)

        scores = [p.score for p in self.players]
        winner = max(range(self.num_players), key=lambda i: scores[i])

        self._log(f"\n{'='*60}")
        self._log("FINAL RESULTS")
        self._log(f"{'='*60}")
        for pi in range(self.num_players):
            marker = " 🏆 WINNER!" if pi == winner else ""
            self._log(f"  P{pi} ({self.strategies[pi].name}): {scores[pi]} VP{marker}")

        return GameResult(
            num_players=self.num_players,
            num_rounds=self.round_number,
            scores=scores,
            strategy_names=[s.name for s in self.strategies],
            winner=winner,
            score_breakdown=breakdowns,
            log=self.log,
            round_history=self.round_history,
        )

    def _final_score_player(self, pi: int) -> Dict[str, int]:
        p = self.players[pi]
        during_game = p.score

        # Green cards: set collection (different symbols squared)
        green_score = self._score_green_cards(p)
        p.score += green_score

        # Sand cards: multiplier scoring
        sand_score = self._score_sand_cards(p)
        p.score += sand_score

        # Leftover resources: 1 VP each
        leftover = p.total_resources
        p.score += leftover

        self._log(f"\n  P{pi} ({self.strategies[pi].name}):")
        self._log(f"    During game:     {during_game} VP")
        self._log(f"    Green cards:     +{green_score} VP")
        self._log(f"    Sand cards:      +{sand_score} VP")
        self._log(f"    Leftover res:    +{leftover} VP")
        self._log(f"    TOTAL:           {p.score} VP")
        self._log(f"    (people={p.people}, food_track={p.food_track}, "
                   f"tools={p.tools}, buildings={p.buildings_built})")

        return {
            "during_game": during_game,
            "green_cards": green_score,
            "sand_cards": sand_score,
            "leftover_resources": leftover,
        }

    def _score_green_cards(self, p: PlayerState) -> int:
        """
        Score green (culture) cards: count unique symbols, square it.
        Duplicates form separate sets, each squared independently.
        """
        symbols: List[CivSymbol] = [c.symbol for c in p.civ_cards if c.is_green]
        if not symbols:
            return 0

        # Count occurrences of each symbol
        counts: Dict[CivSymbol, int] = {}
        for s in symbols:
            counts[s] = counts.get(s, 0) + 1

        # Build sets: first set gets all unique symbols,
        # second set gets remaining, etc.
        max_count = max(counts.values()) if counts else 0
        total = 0
        for set_num in range(1, max_count + 1):
            set_size = sum(1 for c in counts.values() if c >= set_num)
            total += set_size * set_size

        sym_str = ", ".join(f"{s.value}:{c}" for s, c in sorted(counts.items(), key=lambda x: -x[1]))
        self._log(f"    Green symbols: [{sym_str}] → {total} pts")
        return total

    def _score_sand_cards(self, p: PlayerState) -> int:
        """Score sand (multiplier) cards."""
        # Count cards per multiplier type
        mult_counts: Dict[MultiplierType, int] = {}
        for c in p.civ_cards:
            if c.is_sand:
                mult_counts[c.multiplier] = mult_counts.get(c.multiplier, 0) + 1

        total = 0
        for mt, count in mult_counts.items():
            if mt == MultiplierType.FARMER:
                value = p.food_track
            elif mt == MultiplierType.TOOL_MAKER:
                value = p.total_tool_value
            elif mt == MultiplierType.BUILDER:
                value = p.buildings_built
            elif mt == MultiplierType.SHAMAN:
                value = p.people
            else:
                value = 0
            pts = count * value
            total += pts
            self._log(f"    Sand {mt.value}: {count} cards × {value} = {pts} pts")

        return total

    # ── Helpers ────────────────────────────────────────────────────────────

    def _create_state_view(self) -> dict:
        """
        Create a snapshot of game state for strategies.
        Returns a dict with all public information.
        """
        return {
            "round": self.round_number,
            "num_players": self.num_players,
            "start_player": self.start_player,
            "players": [
                {
                    "idx": p.idx,
                    "people": p.people,
                    "food": p.food,
                    "food_track": p.food_track,
                    "resources": dict(p.resources),
                    "tools": list(p.tools),
                    "tools_used": list(p.tools_used),
                    "one_time_tools": list(p.one_time_tools),
                    "score": p.score,
                    "buildings_built": p.buildings_built,
                    "civ_cards": len(p.civ_cards),
                    "civ_card_details": [
                        {"name": c.name, "symbol": c.symbol, "multiplier": c.multiplier}
                        for c in p.civ_cards
                    ],
                }
                for p in self.players
            ],
            "civ_display": [
                c.name if c else None for c in self.civ_display
            ],
            "civ_display_cards": [c for c in self.civ_display],
            "building_stacks": [
                {
                    "size": len(stack),
                    "top": stack[-1] if stack else None,
                }
                for stack in self.building_stacks
            ],
            "placements": {
                pi: {loc.value: n for loc, n in locs.items()}
                for pi, locs in self.placements.items()
            },
        }

    def _log(self, msg: str) -> None:
        self.log.append(msg)
        if self.verbose:
            print(msg)

    def _log_scores(self, label: str) -> None:
        parts = []
        for p in self.players:
            res_str = "/".join(str(p.resources[r]) for r in GATHERING_RESOURCES)
            parts.append(
                f"P{p.idx}:{p.score}VP f={p.food} res={res_str} "
                f"ppl={p.people} ft={p.food_track} t={p.tools}"
            )
        self._log(f"  [{label}] " + " | ".join(parts))


# ─── Utility ──────────────────────────────────────────────────────────────────


def _fmt_cost(cost: Dict[Resource, int]) -> str:
    return "+".join(f"{n}{r.value[0].upper()}" for r, n in cost.items() if n > 0)
