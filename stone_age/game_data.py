"""
Stone Age (Doba Kamenná) – Game data definitions.

All enumerations, data classes, and card/building tile definitions.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Dict, List, Optional


# ─── Enums ────────────────────────────────────────────────────────────────────


class Resource(Enum):
    FOOD = "food"
    WOOD = "wood"
    BRICK = "brick"
    STONE = "stone"
    GOLD = "gold"


class Location(Enum):
    # Resource gathering
    HUNTING = "hunting"
    FOREST = "forest"
    CLAY_PIT = "clay_pit"
    QUARRY = "quarry"
    RIVER = "river"
    # Infrastructure
    TOOL_MAKER = "tool_maker"
    HUT = "hut"
    FIELD = "field"
    # Civilization card slots (cost = slot index, 1-based)
    CIV_CARD_1 = "civ_card_1"
    CIV_CARD_2 = "civ_card_2"
    CIV_CARD_3 = "civ_card_3"
    CIV_CARD_4 = "civ_card_4"
    # Building stacks
    BUILDING_1 = "building_1"
    BUILDING_2 = "building_2"
    BUILDING_3 = "building_3"
    BUILDING_4 = "building_4"


class CivSymbol(Enum):
    ART = "art"
    HEALING = "healing"
    MUSIC = "music"
    POTTERY = "pottery"
    TIME = "time"
    TRANSPORT = "transport"
    WEAVING = "weaving"
    WRITING = "writing"


class MultiplierType(Enum):
    FARMER = "farmer"          # × food_track position
    TOOL_MAKER = "tool_maker"  # × total tool value
    BUILDER = "builder"        # × buildings_built count
    SHAMAN = "shaman"          # × people count


class BuildingType(Enum):
    FIXED = "fixed"        # Exact resources specified
    FLEXIBLE = "flexible"  # Fixed count, min different types
    ANY = "any"            # 1-7 resources, any combination


class CardEffectType(Enum):
    FOOD = "food"
    RESOURCE_CHOICE = "resource_choice"        # N resources of player's choice
    SPECIFIC_RESOURCE = "specific_resource"    # specific resource type
    VP = "vp"
    TOOL_UP = "tool_up"
    AGRI_UP = "agri_up"
    EXTRA_CARD = "extra_card"
    ONE_TIME_TOOL = "one_time_tool"
    POTPOURRI = "potpourri"                    # roll dice = #players


# ─── Constants ────────────────────────────────────────────────────────────────


# Divisor for gathering (dice_total // value = amount gathered)
RESOURCE_VALUES: Dict[Resource, int] = {
    Resource.FOOD: 2,
    Resource.WOOD: 3,
    Resource.BRICK: 4,
    Resource.STONE: 5,
    Resource.GOLD: 6,
}

# Victory point pip values for buildings
RESOURCE_PIPS: Dict[Resource, int] = {
    Resource.WOOD: 3,
    Resource.BRICK: 4,
    Resource.STONE: 5,
    Resource.GOLD: 6,
}

# Gatherable resources (non-food, ordered by value)
GATHERING_RESOURCES: List[Resource] = [
    Resource.WOOD, Resource.BRICK, Resource.STONE, Resource.GOLD,
]

# All tradeable resources (for buildings/cards payment)
TRADEABLE_RESOURCES: List[Resource] = GATHERING_RESOURCES  # same set

# Location groupings
RESOURCE_LOCATIONS: List[Location] = [
    Location.HUNTING, Location.FOREST, Location.CLAY_PIT,
    Location.QUARRY, Location.RIVER,
]

CIV_CARD_LOCATIONS: List[Location] = [
    Location.CIV_CARD_1, Location.CIV_CARD_2,
    Location.CIV_CARD_3, Location.CIV_CARD_4,
]

BUILDING_LOCATIONS: List[Location] = [
    Location.BUILDING_1, Location.BUILDING_2,
    Location.BUILDING_3, Location.BUILDING_4,
]

# Mapping: location → resource gathered there
LOCATION_RESOURCE: Dict[Location, Resource] = {
    Location.HUNTING: Resource.FOOD,
    Location.FOREST: Resource.WOOD,
    Location.CLAY_PIT: Resource.BRICK,
    Location.QUARRY: Resource.STONE,
    Location.RIVER: Resource.GOLD,
}

# Cost in resources to take a civilization card from each slot
CIV_CARD_COSTS: Dict[Location, int] = {
    Location.CIV_CARD_1: 1,
    Location.CIV_CARD_2: 2,
    Location.CIV_CARD_3: 3,
    Location.CIV_CARD_4: 4,
}

# Max workers at each resource area (except hunting = unlimited)
RESOURCE_AREA_CAPACITY = 7

# Max number of tool slots per player, max value per tool
MAX_TOOLS = 3
MAX_TOOL_VALUE = 4

# Max people per player
MAX_PEOPLE = 10

# Max food track level
MAX_FOOD_TRACK = 10

# Starting values
STARTING_PEOPLE = 5
STARTING_FOOD = 12

# Penalty for not feeding
FEED_PENALTY = -10

# Initial supply counts
SUPPLY_COUNTS: Dict[Resource, int] = {
    Resource.WOOD: 20,
    Resource.BRICK: 16,
    Resource.STONE: 12,
    Resource.GOLD: 10,
}


# ─── Data classes ─────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class CardEffect:
    effect_type: CardEffectType
    value: int = 0                          # amount (food/VP/resources/tool_value)
    resource: Optional[Resource] = None     # for SPECIFIC_RESOURCE

    def __repr__(self) -> str:
        if self.effect_type == CardEffectType.SPECIFIC_RESOURCE:
            return f"{self.value}×{self.resource.value}"
        if self.value:
            return f"{self.effect_type.value}({self.value})"
        return self.effect_type.value


@dataclass(frozen=True)
class CivilizationCard:
    name: str
    effect: CardEffect
    # Scoring – exactly one of these is set
    symbol: Optional[CivSymbol] = None          # green card
    multiplier: Optional[MultiplierType] = None  # sand card

    @property
    def is_green(self) -> bool:
        return self.symbol is not None

    @property
    def is_sand(self) -> bool:
        return self.multiplier is not None

    def __repr__(self) -> str:
        scoring = self.symbol.value if self.symbol else self.multiplier.value
        return f"CivCard({self.name}, effect={self.effect}, scoring={scoring})"


@dataclass
class BuildingTile:
    building_type: BuildingType
    # FIXED type: exact resources required
    cost: Optional[Dict[Resource, int]] = None
    # FLEXIBLE type: total count + min different types
    count: int = 0
    min_types: int = 0
    # ANY type: uses count=1..7, min_types=1

    @property
    def fixed_vp(self) -> Optional[int]:
        """Pre-calculated VP for fixed-cost buildings."""
        if self.building_type == BuildingType.FIXED and self.cost:
            return sum(RESOURCE_PIPS[r] * n for r, n in self.cost.items())
        return None

    def __repr__(self) -> str:
        if self.building_type == BuildingType.FIXED:
            cost_str = "+".join(f"{n}{r.value[0].upper()}" for r, n in self.cost.items())
            return f"Building(FIXED {cost_str}={self.fixed_vp}VP)"
        elif self.building_type == BuildingType.FLEXIBLE:
            return f"Building(FLEX {self.count}res/{self.min_types}types)"
        else:
            return f"Building(ANY 1-7)"


# ─── Card & Building Definitions ─────────────────────────────────────────────


def create_all_civ_cards() -> List[CivilizationCard]:
    """Create all 36 civilization cards."""
    cards: List[CivilizationCard] = []

    # ── 16 Green cards (8 symbols × 2 variants) ──────────────────────────
    green_defs = [
        # (name, symbol, effect)
        ("Art A",       CivSymbol.ART,       CardEffect(CardEffectType.POTPOURRI)),
        ("Art B",       CivSymbol.ART,       CardEffect(CardEffectType.VP, 3)),
        ("Healing A",   CivSymbol.HEALING,   CardEffect(CardEffectType.FOOD, 7)),
        ("Healing B",   CivSymbol.HEALING,   CardEffect(CardEffectType.POTPOURRI)),
        ("Music A",     CivSymbol.MUSIC,     CardEffect(CardEffectType.FOOD, 3)),
        ("Music B",     CivSymbol.MUSIC,     CardEffect(CardEffectType.FOOD, 1)),
        ("Pottery A",   CivSymbol.POTTERY,   CardEffect(CardEffectType.RESOURCE_CHOICE, 2)),
        ("Pottery B",   CivSymbol.POTTERY,   CardEffect(CardEffectType.POTPOURRI)),
        ("Time A",      CivSymbol.TIME,      CardEffect(CardEffectType.AGRI_UP)),
        ("Time B",      CivSymbol.TIME,      CardEffect(CardEffectType.POTPOURRI)),
        ("Transport A", CivSymbol.TRANSPORT, CardEffect(CardEffectType.SPECIFIC_RESOURCE, 2, Resource.STONE)),
        ("Transport B", CivSymbol.TRANSPORT, CardEffect(CardEffectType.POTPOURRI)),
        ("Weaving A",   CivSymbol.WEAVING,   CardEffect(CardEffectType.FOOD, 5)),
        ("Weaving B",   CivSymbol.WEAVING,   CardEffect(CardEffectType.RESOURCE_CHOICE, 2)),
        ("Writing A",   CivSymbol.WRITING,   CardEffect(CardEffectType.EXTRA_CARD)),
        ("Writing B",   CivSymbol.WRITING,   CardEffect(CardEffectType.TOOL_UP)),
    ]
    for name, symbol, effect in green_defs:
        cards.append(CivilizationCard(name=name, effect=effect, symbol=symbol))

    # ── 20 Sand cards (4 multiplier types × 5 each) ──────────────────────
    sand_defs = [
        # Farmer ×5 (scoring: count × food_track)
        ("Farmer 1", MultiplierType.FARMER, CardEffect(CardEffectType.POTPOURRI)),
        ("Farmer 2", MultiplierType.FARMER, CardEffect(CardEffectType.FOOD, 5)),
        ("Farmer 3", MultiplierType.FARMER, CardEffect(CardEffectType.FOOD, 2)),
        ("Farmer 4", MultiplierType.FARMER, CardEffect(CardEffectType.AGRI_UP)),
        ("Farmer 5", MultiplierType.FARMER, CardEffect(CardEffectType.SPECIFIC_RESOURCE, 2, Resource.WOOD)),

        # Tool Maker ×5 (scoring: count × total_tool_value)
        ("ToolMaker 1", MultiplierType.TOOL_MAKER, CardEffect(CardEffectType.POTPOURRI)),
        ("ToolMaker 2", MultiplierType.TOOL_MAKER, CardEffect(CardEffectType.ONE_TIME_TOOL, 3)),
        ("ToolMaker 3", MultiplierType.TOOL_MAKER, CardEffect(CardEffectType.ONE_TIME_TOOL, 4)),
        ("ToolMaker 4", MultiplierType.TOOL_MAKER, CardEffect(CardEffectType.RESOURCE_CHOICE, 2)),
        ("ToolMaker 5", MultiplierType.TOOL_MAKER, CardEffect(CardEffectType.VP, 3)),

        # Builder ×5 (scoring: count × buildings_built)
        ("Builder 1", MultiplierType.BUILDER, CardEffect(CardEffectType.POTPOURRI)),
        ("Builder 2", MultiplierType.BUILDER, CardEffect(CardEffectType.ONE_TIME_TOOL, 3)),
        ("Builder 3", MultiplierType.BUILDER, CardEffect(CardEffectType.RESOURCE_CHOICE, 2)),
        ("Builder 4", MultiplierType.BUILDER, CardEffect(CardEffectType.SPECIFIC_RESOURCE, 1, Resource.STONE)),
        ("Builder 5", MultiplierType.BUILDER, CardEffect(CardEffectType.FOOD, 4)),

        # Shaman ×5 (scoring: count × people_count)
        ("Shaman 1", MultiplierType.SHAMAN, CardEffect(CardEffectType.POTPOURRI)),
        ("Shaman 2", MultiplierType.SHAMAN, CardEffect(CardEffectType.VP, 2)),
        ("Shaman 3", MultiplierType.SHAMAN, CardEffect(CardEffectType.FOOD, 3)),
        ("Shaman 4", MultiplierType.SHAMAN, CardEffect(CardEffectType.RESOURCE_CHOICE, 2)),
        ("Shaman 5", MultiplierType.SHAMAN, CardEffect(CardEffectType.SPECIFIC_RESOURCE, 1, Resource.GOLD)),
    ]
    for name, mult, effect in sand_defs:
        cards.append(CivilizationCard(name=name, effect=effect, multiplier=mult))

    return cards


def create_all_building_tiles() -> List[BuildingTile]:
    """Create all 28 building tiles."""
    tiles: List[BuildingTile] = []
    R = Resource

    # ── Type 1: Fixed cost (17 tiles) ────────────────────────────────────
    fixed_costs = [
        {R.WOOD: 2, R.BRICK: 1},              # 10 VP
        {R.WOOD: 2, R.STONE: 1},              # 11 VP
        {R.WOOD: 1, R.BRICK: 2},              # 11 VP
        {R.WOOD: 2, R.GOLD: 1},               # 12 VP
        {R.WOOD: 3, R.BRICK: 1},              # 13 VP
        {R.WOOD: 1, R.BRICK: 1, R.STONE: 1}, # 12 VP
        {R.BRICK: 2, R.STONE: 1},             # 13 VP
        {R.WOOD: 1, R.STONE: 2},              # 13 VP
        {R.WOOD: 1, R.BRICK: 1, R.GOLD: 1},  # 13 VP
        {R.BRICK: 2, R.GOLD: 1},              # 14 VP
        {R.BRICK: 1, R.STONE: 2},             # 14 VP
        {R.WOOD: 1, R.STONE: 1, R.GOLD: 1},  # 14 VP
        {R.BRICK: 1, R.STONE: 1, R.GOLD: 1}, # 15 VP
        {R.STONE: 2, R.GOLD: 1},              # 16 VP
        {R.STONE: 1, R.GOLD: 2},              # 17 VP
        {R.BRICK: 2, R.STONE: 2},             # 18 VP
        {R.BRICK: 1, R.STONE: 1, R.GOLD: 2}, # 20 VP
    ]
    for cost in fixed_costs:
        tiles.append(BuildingTile(building_type=BuildingType.FIXED, cost=cost))

    # ── Type 2: Flexible (8 tiles) ───────────────────────────────────────
    flex_defs = [
        # (count, min_types)
        (3, 2), (3, 2),
        (4, 2), (4, 2),
        (4, 3),
        (5, 3), (5, 3),
        (5, 4),
    ]
    for count, min_types in flex_defs:
        tiles.append(BuildingTile(
            building_type=BuildingType.FLEXIBLE,
            count=count, min_types=min_types,
        ))

    # ── Type 3: Any (3 tiles) ────────────────────────────────────────────
    for _ in range(3):
        tiles.append(BuildingTile(building_type=BuildingType.ANY))

    assert len(tiles) == 28, f"Expected 28 tiles, got {len(tiles)}"
    return tiles
