#!/usr/bin/env python3
"""
Stone Age – Interactive Streamlit UI.

Play 1v1 against any AI strategy, watch games, explore tournament data.
Run: streamlit run app.py
"""
import streamlit as st
import random
import copy
from typing import Dict, List, Optional, Tuple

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
    CardCollector, BuilderRush, EngineBuilder, MultiplierSpecialist,
    FoodEngine, Opportunist, PeopleFirst, ToolsFirst, BalancedEarly,
)
from stone_age.strategies_v2 import (
    Hybrid, Tempo, ScoreMaximizer, AdaptivePhased, GoldRush,
)
from stone_age.champion import Champion

# ─── Strategy registry ────────────────────────────────────────────────────────

STRATEGIES = {
    "Champion (nejsilnější)": Champion,
    "Greedy": GreedyStrategy,
    "ScoreMaximizer": ScoreMaximizer,
    "FoodEngine": FoodEngine,
    "Opportunist": Opportunist,
    "CardCollector": CardCollector,
    "Hybrid": Hybrid,
    "MultiplierSpecialist": MultiplierSpecialist,
    "Tempo": Tempo,
    "Random": RandomStrategy,
}

LOC_EMOJI = {
    Location.HUNTING: "🍖", Location.FOREST: "🪵", Location.CLAY_PIT: "🧱",
    Location.QUARRY: "🪨", Location.RIVER: "🥇",
    Location.TOOL_MAKER: "🔨", Location.FIELD: "🌾", Location.HUT: "🏠",
    Location.CIV_CARD_1: "🃏₁", Location.CIV_CARD_2: "🃏₂",
    Location.CIV_CARD_3: "🃏₃", Location.CIV_CARD_4: "🃏₄",
    Location.BUILDING_1: "🏗️₁", Location.BUILDING_2: "🏗️₂",
    Location.BUILDING_3: "🏗️₃", Location.BUILDING_4: "🏗️₄",
}

RES_EMOJI = {Resource.WOOD: "🪵", Resource.BRICK: "🧱", Resource.STONE: "🪨", Resource.GOLD: "🥇"}

# ─── Human strategy (delegates to Streamlit UI) ──────────────────────────────

class HumanStrategy(Strategy):
    """Strategy that reads moves from Streamlit session state."""

    def choose_placement(self, state, player_idx, available):
        # This is called from the engine but we intercept before
        return available[0][0], available[0][1]  # fallback

    def choose_tools(self, state, pi, dice_total, resource, available_tools):
        # Use all tools optimally
        divisor = RESOURCE_VALUES[resource]
        used = []
        running = dice_total
        for idx, value in sorted(available_tools, key=lambda t: t[1]):
            if (running + value) // divisor > running // divisor:
                used.append(idx)
                running += value
        return used

    def choose_building_payment(self, state, pi, tile):
        res = _player_resources(state, pi)
        if tile.building_type == BuildingType.FIXED:
            return tile.cost if all(res.get(r, 0) >= n for r, n in tile.cost.items()) else None
        elif tile.building_type == BuildingType.FLEXIBLE:
            return _make_flex_payment(res, tile.count, tile.min_types, maximize_vp=True)
        elif tile.building_type == BuildingType.ANY:
            total = sum(res.values())
            return _pay_most_expensive(res, min(7, total)) if total > 0 else None
        return None

    def choose_card_payment(self, state, pi, cost):
        return _pay_cheapest(_player_resources(state, pi), cost)

    def choose_resources(self, state, pi, count):
        res = _player_resources(state, pi)
        result = {}
        for _ in range(count):
            best_r = min(GATHERING_RESOURCES, key=lambda r: res.get(r, 0) + result.get(r, 0))
            result[best_r] = result.get(best_r, 0) + 1
        return result

    def choose_feed_resources(self, state, pi, food_needed):
        return _pay_cheapest(_player_resources(state, pi), food_needed) or {}


# ─── Game state management ────────────────────────────────────────────────────

def init_game(opponent_name: str, seed: int):
    """Initialize a new game."""
    opp_cls = STRATEGIES[opponent_name]
    human = HumanStrategy("Ty", seed=seed)
    opp = opp_cls(opponent_name, seed=seed + 1000)

    engine = StoneAgeEngine(
        num_players=2,
        strategies=[human, opp],
        seed=seed,
        verbose=False,
    )
    engine._setup()
    engine.round_number = 1

    return {
        "engine": engine,
        "human": human,
        "opponent_name": opponent_name,
        "phase": "placement",  # placement | resolution_done | game_over
        "round_placements": {0: {}, 1: {}},
        "unplaced": {0: engine.players[0].people, 1: engine.players[1].people},
        "placement_turn": engine.start_player,
        "log": [],
        "round_log": [],
    }


def get_available_for_human(gs) -> List[Tuple[Location, int, int]]:
    """Get available placements for the human player."""
    engine = gs["engine"]
    engine.placements = gs["round_placements"]
    return engine._get_available_placements(0, gs["unplaced"][0])


def do_opponent_placement(gs):
    """Let the AI opponent make one placement."""
    engine = gs["engine"]
    engine.placements = gs["round_placements"]
    unplaced = gs["unplaced"][1]
    if unplaced <= 0:
        return

    available = engine._get_available_placements(1, unplaced)
    if not available:
        return

    state_view = engine._create_state_view()
    strategy = engine.strategies[1]
    loc, num = strategy.choose_placement(state_view, 1, available)

    # Validate
    valid = [(l, mn, mx) for l, mn, mx in available if l == loc]
    if valid:
        _, mn, mx = valid[0]
        num = max(mn, min(mx, num))
    else:
        loc, num = available[0][0], available[0][1]

    gs["round_placements"][1][loc] = num
    gs["unplaced"][1] -= num
    thoughts = strategy.get_thoughts()

    emoji = LOC_EMOJI.get(loc, "❓")
    gs["round_log"].append(f"🤖 AI → {emoji} **{loc.value}** × {num}")
    if thoughts:
        gs["round_log"].append(f"   _💭 {thoughts}_")


def do_human_placement(gs, loc: Location, num: int):
    """Apply the human player's placement."""
    gs["round_placements"][0][loc] = num
    gs["unplaced"][0] -= num
    emoji = LOC_EMOJI.get(loc, "❓")
    gs["round_log"].append(f"👤 Ty → {emoji} **{loc.value}** × {num}")


def advance_placements(gs):
    """Advance the placement phase, alternating between players."""
    while gs["unplaced"][0] > 0 or gs["unplaced"][1] > 0:
        current = gs["placement_turn"]

        if current == 1 and gs["unplaced"][1] > 0:
            do_opponent_placement(gs)
            gs["placement_turn"] = 0
        elif current == 0 and gs["unplaced"][0] > 0:
            # Human's turn — return to let UI handle it
            return "human_turn"
        else:
            gs["placement_turn"] = 1 - gs["placement_turn"]
            continue

        gs["placement_turn"] = 0 if gs["unplaced"][0] > 0 else 1

    return "placement_done"


def resolve_round(gs):
    """Run resolution + feeding + cleanup for the current round."""
    engine = gs["engine"]
    engine.placements = gs["round_placements"]
    engine._resolution_phase()
    engine._feeding_phase()
    engine._capture_round_snapshot()
    engine._cleanup_phase()
    engine._check_game_end()

    # Collect round log from engine
    return engine.game_over


def start_new_round(gs):
    """Prepare the next round."""
    engine = gs["engine"]
    if engine.game_over:
        gs["phase"] = "game_over"
        return

    engine.round_number += 1
    engine._refill_civ_display()
    gs["round_placements"] = {0: {}, 1: {}}
    gs["unplaced"] = {0: engine.players[0].people, 1: engine.players[1].people}
    gs["placement_turn"] = engine.start_player
    gs["phase"] = "placement"
    gs["round_log"] = []


def finalize_game(gs) -> dict:
    """Run final scoring and return results."""
    engine = gs["engine"]
    breakdowns = []
    for pi in range(2):
        bd = engine._final_score_player(pi)
        breakdowns.append(bd)
    scores = [p.score for p in engine.players]
    winner = 0 if scores[0] >= scores[1] else 1
    return {"scores": scores, "breakdowns": breakdowns, "winner": winner}


# ─── UI Rendering ─────────────────────────────────────────────────────────────

def render_player_state(player: PlayerState, label: str, is_human: bool):
    """Render a player's state as a card."""
    emoji = "👤" if is_human else "🤖"
    res = player.resources

    col1, col2, col3 = st.columns([2, 2, 2])
    with col1:
        st.metric(f"{emoji} {label}", f"{player.score} VP")
    with col2:
        st.caption(f"👥 {player.people} lidí | 🌾 ft={player.food_track} | 🍖 {player.food} jídla")
    with col3:
        st.caption(f"🔧 [{player.tools[0]},{player.tools[1]},{player.tools[2]}] | 🏗️ {player.buildings_built} budov | 🃏 {len(player.civ_cards)} karet")

    res_str = f"🪵 {res.get(Resource.WOOD,0)} | 🧱 {res.get(Resource.BRICK,0)} | 🪨 {res.get(Resource.STONE,0)} | 🥇 {res.get(Resource.GOLD,0)}"
    st.code(res_str, language=None)


def render_civ_display(engine):
    """Show civilization card display."""
    cards = engine.civ_display
    cols = st.columns(4)
    for i, card in enumerate(cards[:4]):
        with cols[i]:
            cost = i + 1
            if card:
                symbol = ""
                if card.symbol:
                    symbol = f"🟢 {card.symbol.value}"
                elif card.multiplier:
                    symbol = f"🟡 {card.multiplier.value}"
                st.markdown(f"**Slot {cost}** (cena {cost})")
                st.caption(f"{card.name}\n{symbol}\n{card.effect}")
            else:
                st.markdown(f"**Slot {cost}**")
                st.caption("— prázdný —")


def render_building_stacks(engine):
    """Show building stack tops."""
    cols = st.columns(len(engine.building_stacks))
    for i, stack in enumerate(engine.building_stacks):
        with cols[i]:
            if stack:
                tile = stack[-1]
                st.markdown(f"**Stack {i+1}** ({len(stack)} zbývá)")
                st.caption(str(tile))
            else:
                st.markdown(f"**Stack {i+1}**")
                st.caption("— prázdný —")


def render_placement_options(available):
    """Render placement buttons for the human player."""
    options = []
    for loc, mn, mx in available:
        emoji = LOC_EMOJI.get(loc, "")
        for num in range(mn, mx + 1):
            label = f"{emoji} {loc.value} × {num}"
            options.append((label, loc, num))
    return options


# ─── Main App ─────────────────────────────────────────────────────────────────

def main():
    st.set_page_config(page_title="🪨 Doba Kamenná", layout="wide", initial_sidebar_state="expanded")

    st.title("🪨 Doba Kamenná")
    st.caption("Interaktivní 1v1 proti AI strategiím")

    # Sidebar: game setup
    with st.sidebar:
        st.header("⚙️ Nastavení")
        opponent = st.selectbox("Soupeř:", list(STRATEGIES.keys()), index=0)
        seed = st.number_input("Seed:", value=42, min_value=0, max_value=99999)

        if st.button("🆕 Nová hra", use_container_width=True, type="primary"):
            st.session_state.gs = init_game(opponent, seed)
            st.session_state.results = None
            st.rerun()

        st.divider()
        st.markdown("**Ovládání:**")
        st.markdown("1. Klikni na placement\n2. *Dokončit kolo* pro resolution\n3. Opakuj do konce hry")

    # Initialize game state
    if "gs" not in st.session_state:
        st.session_state.gs = init_game(opponent, seed)
        st.session_state.results = None

    gs = st.session_state.gs
    engine = gs["engine"]

    # ── Game over screen ──
    if gs["phase"] == "game_over" or engine.game_over:
        if st.session_state.results is None:
            st.session_state.results = finalize_game(gs)
        results = st.session_state.results

        if results["winner"] == 0:
            st.balloons()
            st.success(f"🏆 Vyhrál jsi! {results['scores'][0]} vs {results['scores'][1]} VP")
        else:
            st.error(f"💀 Prohrál jsi. {results['scores'][0]} vs {results['scores'][1]} VP")

        c1, c2 = st.columns(2)
        for pi, col in enumerate([c1, c2]):
            with col:
                bd = results["breakdowns"][pi]
                label = "👤 Ty" if pi == 0 else f"🤖 {gs['opponent_name']}"
                st.subheader(f"{label}: {results['scores'][pi]} VP")
                st.markdown(f"""
                | Kategorie | VP |
                |---|---:|
                | Během hry | {bd['during_game']} |
                | 🟢 Zelené karty | +{bd['green_cards']} |
                | 🟡 Pískové karty | +{bd['sand_cards']} |
                | Zbylé suroviny | +{bd['leftover_resources']} |
                | **Celkem** | **{results['scores'][pi]}** |
                """)

        # Score progression chart
        if engine.round_history:
            import pandas as pd
            data = []
            for rh in engine.round_history:
                for snap in rh:
                    name = "Ty" if snap["player"] == 0 else gs["opponent_name"]
                    data.append({"Kolo": snap["round"], "Hráč": name, "VP": snap["score"]})
            df = pd.DataFrame(data)
            st.subheader("📈 Průběh skóre")
            st.line_chart(df.pivot(index="Kolo", columns="Hráč", values="VP"))
        return

    # ── Active game ──
    st.subheader(f"Kolo {engine.round_number} | Start: {'👤 Ty' if engine.start_player == 0 else '🤖 AI'}")

    # Player states
    c1, c2 = st.columns(2)
    with c1:
        render_player_state(engine.players[0], "Ty", True)
    with c2:
        render_player_state(engine.players[1], gs["opponent_name"], False)

    # Board state
    with st.expander("🃏 Civilizační karty", expanded=True):
        render_civ_display(engine)

    with st.expander("🏗️ Budovy", expanded=True):
        render_building_stacks(engine)

    st.divider()

    # ── Placement phase ──
    if gs["phase"] == "placement":
        # First advance AI placements
        engine.placements = gs["round_placements"]
        status = advance_placements(gs)

        if status == "human_turn" and gs["unplaced"][0] > 0:
            available = get_available_for_human(gs)

            st.markdown(f"**Tvůj tah** — zbývá {gs['unplaced'][0]} panáčků")

            # Group options by category
            options = render_placement_options(available)

            # Display as button grid
            cols_per_row = 4
            for row_start in range(0, len(options), cols_per_row):
                row_options = options[row_start:row_start + cols_per_row]
                cols = st.columns(cols_per_row)
                for j, (label, loc, num) in enumerate(row_options):
                    with cols[j]:
                        if st.button(label, key=f"place_{loc.value}_{num}", use_container_width=True):
                            do_human_placement(gs, loc, num)
                            # Continue placement alternation
                            gs["placement_turn"] = 1
                            status2 = advance_placements(gs)
                            if status2 == "placement_done" or (gs["unplaced"][0] <= 0 and gs["unplaced"][1] <= 0):
                                gs["phase"] = "resolve_ready"
                            st.rerun()
        else:
            gs["phase"] = "resolve_ready"
            st.rerun()

    # ── Resolution ready ──
    if gs["phase"] == "resolve_ready":
        # Show placements summary
        st.markdown("### 📋 Rozmístění tohoto kola")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**👤 Ty:**")
            for loc, num in gs["round_placements"][0].items():
                emoji = LOC_EMOJI.get(loc, "")
                st.markdown(f"  {emoji} {loc.value} × {num}")
        with c2:
            st.markdown(f"**🤖 {gs['opponent_name']}:**")
            for loc, num in gs["round_placements"][1].items():
                emoji = LOC_EMOJI.get(loc, "")
                st.markdown(f"  {emoji} {loc.value} × {num}")

        if st.button("⚡ Vyhodnotit kolo", type="primary", use_container_width=True):
            game_over = resolve_round(gs)
            if game_over:
                gs["phase"] = "game_over"
            else:
                start_new_round(gs)
            st.rerun()

    # ── Round log ──
    if gs["round_log"]:
        with st.expander("📜 Log tohoto kola", expanded=False):
            for line in gs["round_log"]:
                st.markdown(line)


if __name__ == "__main__":
    main()
