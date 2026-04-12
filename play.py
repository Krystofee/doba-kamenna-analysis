#!/usr/bin/env python3
"""
Stone Age – Pygame Desktop UI.

Native game-like interface resembling the physical board game.
Run: python play.py [--opponent Champion] [--seed 42]
"""
import argparse
import math
import sys
from typing import Dict, List, Optional, Tuple

import pygame
import pygame.freetype

from stone_age.game_data import (
    Location, Resource, BuildingType, CivSymbol, MultiplierType,
    RESOURCE_VALUES, RESOURCE_PIPS, GATHERING_RESOURCES,
    CIV_CARD_LOCATIONS, BUILDING_LOCATIONS, LOCATION_RESOURCE,
)
from stone_age.engine import StoneAgeEngine, PlayerState
from stone_age.strategy import (
    Strategy, GreedyStrategy, RandomStrategy,
    _player_resources, _pay_cheapest, _pay_most_expensive,
    _make_flex_payment, _can_pay_flex,
)
from stone_age.strategies import (
    CardCollector, MultiplierSpecialist, FoodEngine, Opportunist,
)
from stone_age.strategies_v2 import ScoreMaximizer, Hybrid, Tempo
from stone_age.champion import Champion

# ─── Constants ────────────────────────────────────────────────────────────────

W, H = 1340, 880
FPS = 30

# Colors (earthy Stone Age palette)
C_BG        = (42, 36, 28)
C_BOARD     = (62, 55, 42)
C_PANEL     = (52, 46, 35)
C_PANEL_L   = (72, 64, 48)
C_TEXT      = (230, 220, 200)
C_TEXT2     = (170, 160, 140)
C_TEXT3     = (120, 112, 95)
C_ACCENT    = (240, 192, 64)
C_ACCENT2   = (200, 160, 40)
C_GREEN     = (80, 180, 90)
C_RED       = (200, 80, 70)
C_BLUE      = (80, 140, 210)
C_ORANGE    = (220, 140, 50)
C_PURPLE    = (150, 100, 200)
C_YELLOW    = (240, 210, 80)
C_HUMAN     = (100, 160, 220)
C_AI        = (220, 100, 80)
C_HOVER     = (255, 255, 255, 40)
C_WOOD      = (140, 100, 50)
C_BRICK     = (180, 90, 60)
C_STONE     = (140, 140, 150)
C_GOLD      = (220, 190, 60)
C_FOOD      = (100, 160, 80)

RES_COLORS = {
    Resource.WOOD: C_WOOD, Resource.BRICK: C_BRICK,
    Resource.STONE: C_STONE, Resource.GOLD: C_GOLD,
}

STRATEGIES = {
    "Champion": Champion, "Greedy": GreedyStrategy,
    "ScoreMaximizer": ScoreMaximizer, "FoodEngine": FoodEngine,
    "Opportunist": Opportunist, "CardCollector": CardCollector,
    "Hybrid": Hybrid, "Random": RandomStrategy,
}

from stone_age.game_data import CardEffectType


def _describe_card_effect(card) -> str:
    """Human-readable card immediate effect."""
    if not hasattr(card, 'effect') or not card.effect:
        return ""
    e = card.effect
    labels = {
        CardEffectType.FOOD: f"+{e.value} jídla",
        CardEffectType.VP: f"+{e.value} VP okamžitě",
        CardEffectType.RESOURCE_CHOICE: f"+{e.value} suroviny (výběr)",
        CardEffectType.SPECIFIC_RESOURCE: f"+{e.value} {e.resource.value if e.resource else '?'}",
        CardEffectType.TOOL_UP: "+1 nástroj",
        CardEffectType.AGRI_UP: "+1 food track",
        CardEffectType.EXTRA_CARD: "Extra karta zdarma!",
        CardEffectType.ONE_TIME_TOOL: f"Jednoráz. nástroj ({e.value})",
        CardEffectType.POTPOURRI: f"Potpourri ({e.value or '?'} kostek)",
    }
    return labels.get(e.effect_type, str(e.effect_type.value))


def _describe_card_scoring(card) -> str:
    """Human-readable card end-game scoring."""
    if card.symbol:
        return f"Zelený set: {card.symbol.value}"
    if card.multiplier:
        labels = {
            MultiplierType.FARMER: "počet karet × food track",
            MultiplierType.TOOL_MAKER: "počet karet × nástroje",
            MultiplierType.BUILDER: "počet karet × budovy",
            MultiplierType.SHAMAN: "počet karet × lidé",
        }
        return labels.get(card.multiplier, "?")
    return ""


def _describe_building(tile) -> List[str]:
    """Human-readable building description."""
    if tile.building_type == BuildingType.FIXED:
        parts = []
        for r, n in tile.cost.items():
            names = {Resource.WOOD: "dřevo", Resource.BRICK: "cihla",
                     Resource.STONE: "kámen", Resource.GOLD: "zlato"}
            parts.append(f"{n}×{names.get(r, r.value)}")
        return [f"Pevná: {' + '.join(parts)}", f"= {tile.fixed_vp} VP"]
    elif tile.building_type == BuildingType.FLEXIBLE:
        return [f"Flexibilní: {tile.count} sur., min {tile.min_types} typů",
                f"VP = součet pipů"]
    elif tile.building_type == BuildingType.ANY:
        return ["Libovolná: 1–7 sur. cokoliv", "VP = součet pipů (max 42)"]
    return ["?"]


# ─── Human Strategy ───────────────────────────────────────────────────────────

class HumanStrategy(Strategy):
    def choose_placement(self, state, pi, available):
        return available[0][0], available[0][1]

    def choose_tools(self, state, pi, dice_total, resource, available_tools):
        divisor = RESOURCE_VALUES[resource]
        used, running = [], dice_total
        for idx, value in sorted(available_tools, key=lambda t: t[1]):
            if (running + value) // divisor > running // divisor:
                used.append(idx); running += value
        return used

    def choose_building_payment(self, state, pi, tile):
        res = _player_resources(state, pi)
        if tile.building_type == BuildingType.FIXED:
            return tile.cost if all(res.get(r,0) >= n for r,n in tile.cost.items()) else None
        elif tile.building_type == BuildingType.FLEXIBLE:
            return _make_flex_payment(res, tile.count, tile.min_types, maximize_vp=True)
        elif tile.building_type == BuildingType.ANY:
            t = sum(res.values())
            return _pay_most_expensive(res, min(7, t)) if t > 0 else None
        return None

    def choose_card_payment(self, state, pi, cost):
        return _pay_cheapest(_player_resources(state, pi), cost)

    def choose_resources(self, state, pi, count):
        res = _player_resources(state, pi)
        result = {}
        for _ in range(count):
            best = min(GATHERING_RESOURCES, key=lambda r: res.get(r,0)+result.get(r,0))
            result[best] = result.get(best, 0) + 1
        return result

    def choose_feed_resources(self, state, pi, food_needed):
        return _pay_cheapest(_player_resources(state, pi), food_needed) or {}


# ─── Board Location Layout ───────────────────────────────────────────────────

class LocSlot:
    def __init__(self, loc: Location, x, y, w, h, label: str, color, icon: str = ""):
        self.loc = loc
        self.rect = pygame.Rect(x, y, w, h)
        self.label = label
        self.color = color
        self.icon = icon
        self.hover = False
        self.workers = {0: 0, 1: 0}  # player -> count

    def draw(self, surf, font_sm, font_xs, available_locs, selected):
        is_avail = self.loc in [a[0] for a in available_locs]
        is_sel = selected and selected[0] == self.loc
        r = self.rect

        # Background
        bg = self.color
        if is_sel:
            bg = tuple(min(255, c + 60) for c in bg)
        elif self.hover and is_avail:
            bg = tuple(min(255, c + 30) for c in bg)
        pygame.draw.rect(surf, bg, r, border_radius=6)

        # Border
        bc = C_ACCENT if is_sel else (C_TEXT2 if is_avail else C_TEXT3)
        bw = 2 if (is_avail or is_sel) else 1
        pygame.draw.rect(surf, bc, r, bw, border_radius=6)

        # Label
        font_sm.render_to(surf, (r.x + 8, r.y + 6), self.label, C_TEXT)

        # Workers placed
        wx = r.x + 8
        wy = r.bottom - 20
        for pi in range(2):
            cnt = self.workers[pi]
            for i in range(cnt):
                c = C_HUMAN if pi == 0 else C_AI
                pygame.draw.circle(surf, c, (wx + 7, wy), 7)
                pygame.draw.circle(surf, C_TEXT, (wx + 7, wy), 7, 1)
                wx += 18

        # Unavailable overlay
        if not is_avail and not any(self.workers.values()):
            overlay = pygame.Surface((r.w, r.h), pygame.SRCALPHA)
            overlay.fill((0, 0, 0, 100))
            surf.blit(overlay, r.topleft)

    def contains(self, pos):
        return self.rect.collidepoint(pos)


def build_board_layout():
    """Create all board location slots with positions."""
    slots = []
    bx, by = 340, 30  # board origin
    sw, sh = 185, 52   # slot size
    gap = 6

    # Resource areas
    res_data = [
        (Location.HUNTING,  "Lov (÷2)",     (80, 110, 60)),
        (Location.FOREST,   "Les — dřevo (÷3)", C_WOOD),
        (Location.CLAY_PIT, "Hliniště — cihla (÷4)", C_BRICK),
        (Location.QUARRY,   "Lom — kámen (÷5)", C_STONE),
        (Location.RIVER,    "Řeka — zlato (÷6)", (160, 140, 40)),
    ]
    for i, (loc, label, color) in enumerate(res_data):
        slots.append(LocSlot(loc, bx, by + i * (sh + gap), sw * 2 + gap, sh, label, color))

    # Infrastructure (right column)
    ix = bx + sw * 2 + gap + 20
    infra_data = [
        (Location.FIELD,      "🌾 Pole (+1 food track)", (90, 130, 60)),
        (Location.TOOL_MAKER, "🔨 Nástroje (+1 tool)",   (120, 110, 80)),
        (Location.HUT,        "🏠 Chýše (+1 osoba)",     (150, 110, 80)),
    ]
    for i, (loc, label, color) in enumerate(infra_data):
        slots.append(LocSlot(loc, ix, by + i * (sh + gap), sw, sh, label, color))

    # Civ cards (taller for descriptions)
    cw = 145  # card width
    ch = 110  # card height
    cy = by + 5 * (sh + gap) + 10
    for i in range(4):
        loc = CIV_CARD_LOCATIONS[i]
        slots.append(LocSlot(loc, bx + i * (cw + gap), cy, cw, ch,
                             f"Karta {i+1}  (cena {i+1} sur.)", (60, 70, 90)))

    # Buildings (taller for descriptions)
    bw2 = sw + 40
    bh2 = 85
    by2 = cy + ch + gap + 5
    for i in range(2):
        loc = BUILDING_LOCATIONS[i]
        slots.append(LocSlot(loc, bx + i * (bw2 + gap), by2, bw2, bh2,
                             f"Budova {i+1}", (100, 80, 60)))

    return slots


# ─── Main Game Class ──────────────────────────────────────────────────────────

class Game:
    def __init__(self, opponent_name: str, seed: int):
        pygame.init()
        self.screen = pygame.display.set_mode((W, H))
        pygame.display.set_caption("🪨 Doba Kamenná")
        self.clock = pygame.time.Clock()

        self.font_lg = pygame.freetype.SysFont("Helvetica", 22, bold=True)
        self.font_md = pygame.freetype.SysFont("Helvetica", 16, bold=True)
        self.font_sm = pygame.freetype.SysFont("Helvetica", 13)
        self.font_xs = pygame.freetype.SysFont("Helvetica", 11)

        self.opponent_name = opponent_name
        opp_cls = STRATEGIES[opponent_name]
        self.engine = StoneAgeEngine(
            2, [HumanStrategy("Hráč", seed=seed), opp_cls(opponent_name, seed=seed+1000)],
            seed=seed, verbose=False,
        )
        self.engine._setup()
        self.engine.round_number = 1
        self.engine._refill_civ_display()

        self.slots = build_board_layout()
        self.placements = {0: {}, 1: {}}
        self.unplaced = {0: self.engine.players[0].people, 1: self.engine.players[1].people}
        self.turn = self.engine.start_player  # whose turn to place
        self.selected: Optional[Tuple[Location, int, int]] = None
        self.worker_count = 1

        self.phase = "placement"  # placement | resolve | game_over
        self.log: List[str] = []
        self.result = None
        self.available = self._get_available()

        self.btn_resolve = pygame.Rect(W - 230, H - 55, 210, 40)
        self.btn_minus = pygame.Rect(20, H - 55, 35, 35)
        self.btn_plus = pygame.Rect(100, H - 55, 35, 35)
        self.btn_place = pygame.Rect(145, H - 55, 120, 35)
        self.log_scroll = 0  # 0 = bottom (newest)

        self._do_ai_turns()

    def _get_available(self):
        self.engine.placements = self.placements
        if self.unplaced[0] > 0:
            return self.engine._get_available_placements(0, self.unplaced[0])
        return []

    def _do_ai_turns(self):
        """Let AI place workers. Keeps going until human needs to act or all done."""
        safety = 0
        while self.unplaced[1] > 0 and safety < 50:
            safety += 1
            # If human still has workers and it's human's turn, stop
            if self.unplaced[0] > 0 and self.turn == 0:
                break

            self.engine.placements = self.placements
            avail = self.engine._get_available_placements(1, self.unplaced[1])
            if not avail:
                # AI has no valid placements — force hunting
                from stone_age.game_data import Location as Loc
                if Loc.HUNTING not in self.placements[1]:
                    self.placements[1][Loc.HUNTING] = self.unplaced[1]
                    self.unplaced[1] = 0
                break

            sv = self.engine._create_state_view()
            strat = self.engine.strategies[1]
            loc, num = strat.choose_placement(sv, 1, avail)
            valid = [(l, mn, mx) for l, mn, mx in avail if l == loc]
            if valid:
                _, mn, mx = valid[0]
                num = max(mn, min(mx, num))
            else:
                loc, num = avail[0][0], avail[0][1]
            self.placements[1][loc] = num
            self.unplaced[1] -= num
            strat.get_thoughts()
            for s in self.slots:
                if s.loc == loc:
                    s.workers[1] = num
            self.log.append(f"AI: {loc.value} ×{num}")
            self.turn = 0  # back to human

            # If human has no workers left, keep going as AI
            if self.unplaced[0] <= 0:
                self.turn = 1

        # Check if placement phase is done
        if self.unplaced[0] <= 0 and self.unplaced[1] <= 0:
            self.phase = "resolve"
        self.available = self._get_available()

    def _human_place(self, loc, num):
        self.placements[0][loc] = num
        self.unplaced[0] -= num
        for s in self.slots:
            if s.loc == loc:
                s.workers[0] = num
        self.log.append(f"Ty: {loc.value} ×{num}")
        self.selected = None
        self.worker_count = 1
        self.turn = 1  # AI's turn next

        # Let AI place (it will keep going if human has no workers left)
        self._do_ai_turns()

        # If human still has workers but no available placements, force hunting
        if self.unplaced[0] > 0 and not self.available:
            from stone_age.game_data import Location as Loc
            if Loc.HUNTING not in self.placements[0]:
                self.placements[0][Loc.HUNTING] = self.unplaced[0]
            else:
                self.placements[0][Loc.HUNTING] += self.unplaced[0]
            self.unplaced[0] = 0
            self.log.append(f"Ty: hunting ×{self.unplaced[0]} (auto)")
            self._do_ai_turns()  # let AI finish too

    def _resolve(self):
        e = self.engine
        e.placements = self.placements

        # Capture state BEFORE resolution for delta display
        pre_food = [p.food for p in e.players]
        pre_score = [p.score for p in e.players]
        pre_res = [{r: p.resources.get(r, 0) for r in GATHERING_RESOURCES} for p in e.players]

        # Clear engine log to capture only this round
        log_start = len(e.log)

        e._resolution_phase()
        e._feeding_phase()
        e._capture_round_snapshot()

        # Build detailed round log from engine output
        round_lines = e.log[log_start:]
        self.log.append(f"═══ Kolo {e.round_number} ═══")
        for line in round_lines:
            stripped = line.strip()
            if stripped and not stripped.startswith("==="):
                self.log.append(stripped)

        # Add human-readable feeding summary
        for pi in range(2):
            p = e.players[pi]
            name = "Ty" if pi == 0 else self.opponent_name
            food_gained = p.food - pre_food[pi] + p.people  # food_track was added then people subtracted
            food_from_track = p.food_track
            food_ate = p.people
            self.log.append(
                f"  {name}: krmení {food_ate} lidí "
                f"(track dává {food_from_track}, "
                f"z tokenů {max(0, food_ate - food_from_track)}). "
                f"Jídlo: {pre_food[pi]} → {p.food}"
            )

        # Resource deltas
        for pi in range(2):
            p = e.players[pi]
            name = "Ty" if pi == 0 else self.opponent_name
            deltas = []
            for r in GATHERING_RESOURCES:
                d = p.resources.get(r, 0) - pre_res[pi].get(r, 0)
                if d != 0:
                    sign = "+" if d > 0 else ""
                    rname = {Resource.WOOD:"dřevo", Resource.BRICK:"cihla",
                             Resource.STONE:"kámen", Resource.GOLD:"zlato"}[r]
                    deltas.append(f"{sign}{d} {rname}")
            vp_delta = p.score - pre_score[pi]
            if deltas or vp_delta:
                parts = ", ".join(deltas)
                vp_str = f", {'+' if vp_delta >= 0 else ''}{vp_delta} VP" if vp_delta else ""
                self.log.append(f"  {name}: {parts}{vp_str}")

        e._cleanup_phase()
        e._check_game_end()

        if e.game_over:
            self.phase = "game_over"
            bds = []
            for pi in range(2):
                bds.append(e._final_score_player(pi))
            self.result = {
                "scores": [p.score for p in e.players],
                "breakdowns": bds,
                "winner": 0 if e.players[0].score >= e.players[1].score else 1,
            }
        else:
            e.round_number += 1
            e._refill_civ_display()
            self.placements = {0: {}, 1: {}}
            self.unplaced = {0: e.players[0].people, 1: e.players[1].people}
            self.turn = e.start_player
            for s in self.slots:
                s.workers = {0: 0, 1: 0}
            self.phase = "placement"
            self.log_scroll = 0  # scroll to newest
            self.log = []
            self.available = self._get_available()
            self._do_ai_turns()

    # ─── Drawing ──────────────────────────────────────────────────────

    def draw(self):
        # Safety: if placement phase but nobody has workers, switch to resolve
        if self.phase == "placement" and self.unplaced[0] <= 0 and self.unplaced[1] <= 0:
            self.phase = "resolve"

        self.screen.fill(C_BG)
        self._draw_panels()
        self._draw_board()
        self._draw_cards_and_buildings()
        self._draw_bottom_bar()
        if self.phase == "game_over":
            self._draw_game_over()
        pygame.display.flip()

    def _draw_panels(self):
        # Left panel (human)
        self._draw_player_panel(20, 30, 300, 350, 0, "Ty", C_HUMAN)
        # Right panel (AI)
        self._draw_player_panel(W - 320, 30, 300, 350, 1, self.opponent_name, C_AI)

    def _draw_player_panel(self, x, y, w, h, pi, name, color):
        p = self.engine.players[pi]
        r = pygame.Rect(x, y, w, h)
        pygame.draw.rect(self.screen, C_PANEL, r, border_radius=10)
        pygame.draw.rect(self.screen, color, r, 2, border_radius=10)

        # Header
        self.font_md.render_to(self.screen, (x + 12, y + 10), name, color)
        self.font_lg.render_to(self.screen, (x + 12, y + 32), f"{p.score} VP", C_ACCENT)

        # Stats
        ly = y + 65
        stats = [
            (f"Lidé: {p.people}", C_TEXT),
            (f"Jídlo: {p.food}  (food track: {p.food_track})", C_FOOD),
            (f"Nástroje: [{p.tools[0]}, {p.tools[1]}, {p.tools[2]}]", C_TEXT2),
            (f"Budovy: {p.buildings_built}   Karty: {len(p.civ_cards)}", C_TEXT2),
        ]
        for text, col in stats:
            self.font_sm.render_to(self.screen, (x + 12, ly), text, col)
            ly += 22

        # Resources
        ly += 8
        self.font_sm.render_to(self.screen, (x + 12, ly), "Suroviny:", C_TEXT2)
        ly += 22
        res_data = [
            ("Dřevo", p.resources.get(Resource.WOOD, 0), C_WOOD),
            ("Cihla", p.resources.get(Resource.BRICK, 0), C_BRICK),
            ("Kámen", p.resources.get(Resource.STONE, 0), C_STONE),
            ("Zlato", p.resources.get(Resource.GOLD, 0), C_GOLD),
        ]
        for rname, cnt, col in res_data:
            pygame.draw.rect(self.screen, col, (x + 15, ly, 18, 18), border_radius=3)
            self.font_sm.render_to(self.screen, (x + 40, ly + 2), f"{rname}: {cnt}", C_TEXT)
            ly += 24

        # Civ cards summary
        ly += 8
        symbols = set()
        mults: Dict = {}
        for c in p.civ_cards:
            if c.symbol:
                symbols.add(c.symbol.value)
            if c.multiplier:
                mults[c.multiplier.value] = mults.get(c.multiplier.value, 0) + 1

        if symbols:
            sym_str = ", ".join(sorted(symbols))
            self.font_xs.render_to(self.screen, (x + 12, ly),
                                   f"Symboly ({len(symbols)}): {sym_str}", C_GREEN)
            ly += 18
        if mults:
            mult_str = ", ".join(f"{k}×{v}" for k, v in mults.items())
            self.font_xs.render_to(self.screen, (x + 12, ly),
                                   f"Multi: {mult_str}", C_ORANGE)

    def _draw_board(self):
        # Round info
        self.font_md.render_to(self.screen, (500, 8),
                               f"Kolo {self.engine.round_number}  |  "
                               f"Zbývá: {self.unplaced[0]} panáčků",
                               C_ACCENT)

        for s in self.slots:
            avail_locs = self.available
            s.draw(self.screen, self.font_sm, self.font_xs, avail_locs, self.selected)

    def _draw_cards_and_buildings(self):
        # Draw detailed card info on slots
        for i in range(min(4, len(self.engine.civ_display))):
            card = self.engine.civ_display[i]
            slot = None
            for s in self.slots:
                if s.loc == CIV_CARD_LOCATIONS[i]:
                    slot = s
                    break
            if slot and card:
                r = slot.rect
                ly = r.y + 20

                # Card name
                self.font_xs.render_to(self.screen, (r.x + 5, ly), card.name, C_TEXT)
                ly += 16

                # Immediate effect (top)
                effect_str = _describe_card_effect(card)
                if effect_str:
                    self.font_xs.render_to(self.screen, (r.x + 5, ly),
                                           f"\u25b6 {effect_str}", C_YELLOW)
                    ly += 15

                # Scoring type (bottom)
                scoring = _describe_card_scoring(card)
                if card.symbol:
                    # Green: show symbol + current set info
                    self.font_xs.render_to(self.screen, (r.x + 5, ly),
                                           f"\u2666 {card.symbol.value}", C_GREEN)
                    ly += 15
                    self.font_xs.render_to(self.screen, (r.x + 5, ly),
                                           "(set: r\u016fzn\u00e9\u00b2 = VP)", C_TEXT3)
                elif card.multiplier:
                    self.font_xs.render_to(self.screen, (r.x + 5, ly),
                                           f"\u2605 {card.multiplier.value}", C_ORANGE)
                    ly += 15
                    self.font_xs.render_to(self.screen, (r.x + 5, ly), scoring, C_TEXT3)
            elif slot:
                r = slot.rect
                self.font_xs.render_to(self.screen, (r.x + 5, r.y + 40),
                                       "\u2014 pr\u00e1zdn\u00fd \u2014", C_TEXT3)

        # Building info with full descriptions
        for i in range(min(2, len(self.engine.building_stacks))):
            stack = self.engine.building_stacks[i]
            slot = None
            for s in self.slots:
                if s.loc == BUILDING_LOCATIONS[i]:
                    slot = s
                    break
            if slot and stack:
                tile = stack[-1]
                r = slot.rect
                ly = r.y + 20

                self.font_xs.render_to(self.screen, (r.x + 5, ly),
                                       f"[{len(stack)} zbývá v zásobníku]", C_TEXT3)
                ly += 16

                lines = _describe_building(tile)
                for line in lines:
                    self.font_xs.render_to(self.screen, (r.x + 5, ly), line, C_TEXT)
                    ly += 15

                # Show if human can afford it
                res = _player_resources(self.engine._create_state_view(), 0)
                from stone_age.champion import _building_vp
                vp = _building_vp(tile, res)
                if vp is not None:
                    self.font_xs.render_to(self.screen, (r.x + 5, ly),
                                           f"\u2705 M\u016f\u017ee\u0161 koupit ({vp} VP)", C_GREEN)
                else:
                    self.font_xs.render_to(self.screen, (r.x + 5, ly),
                                           "\u274c Nem\u016f\u017ee\u0161 koupit", C_RED)
            elif slot:
                r = slot.rect
                self.font_xs.render_to(self.screen, (r.x + 5, r.y + 35),
                                       "\u2014 pr\u00e1zdn\u00fd \u2014", C_TEXT3)

    def _draw_bottom_bar(self):
        bar = pygame.Rect(0, H - 70, W, 70)
        pygame.draw.rect(self.screen, C_PANEL, bar)

        if self.phase == "placement" and self.selected:
            loc, mn, mx = self.selected
            # Worker count selector
            self.font_sm.render_to(self.screen, (20, H - 65), f"Vybráno: {loc.value}", C_ACCENT)
            self.font_sm.render_to(self.screen, (60, H - 44), f"{self.worker_count}", C_TEXT)

            # Minus button
            pygame.draw.rect(self.screen, C_PANEL_L, self.btn_minus, border_radius=5)
            self.font_md.render_to(self.screen, (self.btn_minus.x + 10, self.btn_minus.y + 8), "−", C_TEXT)

            # Plus button
            pygame.draw.rect(self.screen, C_PANEL_L, self.btn_plus, border_radius=5)
            self.font_md.render_to(self.screen, (self.btn_plus.x + 10, self.btn_plus.y + 8), "+", C_TEXT)

            # Place button
            pygame.draw.rect(self.screen, C_GREEN, self.btn_place, border_radius=5)
            self.font_sm.render_to(self.screen, (self.btn_place.x + 15, self.btn_place.y + 10),
                                   f"Umístit ×{self.worker_count}", (0, 0, 0))

        elif self.phase == "placement":
            self.font_sm.render_to(self.screen, (20, H - 48),
                                   "Klikni na lokaci pro umístění panáčků", C_TEXT2)

        if self.phase == "resolve":
            pygame.draw.rect(self.screen, C_ACCENT, self.btn_resolve, border_radius=8)
            self.font_md.render_to(self.screen, (self.btn_resolve.x + 20, self.btn_resolve.y + 10),
                                   "⚡ Vyhodnotit kolo", (0, 0, 0))

        # Log (scrollable, right side under AI panel)
        log_rect = pygame.Rect(W - 320, 395, 300, H - 395 - 75)
        pygame.draw.rect(self.screen, C_PANEL, log_rect, border_radius=6)
        pygame.draw.rect(self.screen, C_TEXT3, log_rect, 1, border_radius=6)
        self.font_xs.render_to(self.screen, (log_rect.x + 8, log_rect.y + 5),
                               "Log", C_ACCENT)

        # Clip and draw log lines with scroll support
        line_h = 15
        max_lines = (log_rect.h - 25) // line_h
        # Clamp scroll
        total = len(self.log)
        max_scroll = max(0, total - max_lines)
        self.log_scroll = min(self.log_scroll, max_scroll)
        start = max(0, total - max_lines - self.log_scroll)
        end = start + max_lines
        visible = self.log[start:end]
        ly = log_rect.y + 22
        clip = self.screen.get_clip()
        self.screen.set_clip(pygame.Rect(log_rect.x + 4, log_rect.y + 20,
                                          log_rect.w - 8, log_rect.h - 24))
        for line in visible:
            # Color by content
            col = C_TEXT3
            if line.startswith("═"):
                col = C_ACCENT
            elif "Ty:" in line:
                col = C_HUMAN
            elif "AI:" in line or self.opponent_name + ":" in line:
                col = C_AI
            elif "krmen" in line:
                col = C_FOOD
            elif "VP" in line or "rolled" in line:
                col = C_TEXT2
            self.font_xs.render_to(self.screen, (log_rect.x + 8, ly), line[:42], col)
            ly += line_h
        self.screen.set_clip(clip)

    def _draw_game_over(self):
        overlay = pygame.Surface((W, H), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 180))
        self.screen.blit(overlay, (0, 0))

        r = self.result
        won = r["winner"] == 0
        title = "🏆 VÝHRA!" if won else "💀 PROHRA"
        color = C_GREEN if won else C_RED

        self.font_lg.render_to(self.screen, (W // 2 - 80, H // 2 - 120), title, color)
        self.font_md.render_to(self.screen, (W // 2 - 120, H // 2 - 70),
                               f"Ty: {r['scores'][0]} VP    AI: {r['scores'][1]} VP", C_TEXT)

        ly = H // 2 - 30
        for pi, label in [(0, "Ty"), (1, self.opponent_name)]:
            bd = r["breakdowns"][pi]
            self.font_sm.render_to(self.screen, (W // 2 - 160, ly),
                                   f"{label}: hra={bd['during_game']}  🟢={bd['green_cards']}  "
                                   f"🟡={bd['sand_cards']}  zbylé={bd['leftover_resources']}",
                                   C_TEXT2)
            ly += 25

        self.font_sm.render_to(self.screen, (W // 2 - 80, ly + 20),
                               "Klikni pro novou hru", C_ACCENT)

    # ─── Event handling ───────────────────────────────────────────────

    def handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                self._handle_click(event.pos)
            if event.type == pygame.MOUSEWHEEL:
                # Scroll log
                self.log_scroll = max(0, self.log_scroll - event.y * 3)
            if event.type == pygame.MOUSEMOTION:
                for s in self.slots:
                    s.hover = s.contains(event.pos)
        return True

    def _handle_click(self, pos):
        if self.phase == "game_over":
            # Restart
            self.__init__(self.opponent_name, random.randint(0, 99999))
            return

        if self.phase == "resolve":
            if self.btn_resolve.collidepoint(pos):
                self._resolve()
            return

        if self.phase != "placement" or self.unplaced[0] <= 0:
            return

        # Check worker count buttons
        if self.selected:
            loc, mn, mx = self.selected
            if self.btn_minus.collidepoint(pos):
                self.worker_count = max(mn, self.worker_count - 1)
                return
            if self.btn_plus.collidepoint(pos):
                self.worker_count = min(mx, self.worker_count + 1)
                return
            if self.btn_place.collidepoint(pos):
                self._human_place(loc, self.worker_count)
                return

        # Check slot clicks
        avail_locs = {a[0]: a for a in self.available}
        for s in self.slots:
            if s.contains(pos) and s.loc in avail_locs:
                loc, mn, mx = avail_locs[s.loc]
                if mn == mx:
                    # Fixed worker count — place immediately
                    self._human_place(loc, mn)
                else:
                    # Variable — select and show counter
                    self.selected = (loc, mn, mx)
                    self.worker_count = min(3, mx)
                return

    # ─── Main loop ────────────────────────────────────────────────────

    def run(self):
        import random
        running = True
        while running:
            running = self.handle_events()
            self.draw()
            self.clock.tick(FPS)
        pygame.quit()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--opponent", default="Champion", choices=list(STRATEGIES.keys()))
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    game = Game(args.opponent, args.seed)
    game.run()


if __name__ == "__main__":
    main()
