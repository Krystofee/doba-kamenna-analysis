"""
Stone Age – Champion strategy (autoresearch target).

Started from GreedyStrategy baseline, iteratively tuned via autoresearch.
Optimizes combined win rate across 2P, 3P, and 4P formats.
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
    CivSymbol,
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


def _me(state, pi):
    return state["players"][pi]


def _my_symbols(state, pi):
    symbols = set()
    for cd in _me(state, pi).get("civ_card_details", []):
        s = cd.get("symbol")
        if s is not None:
            symbols.add(s)
    return symbols


def _my_multiplier_counts(state, pi):
    counts = {}
    for cd in _me(state, pi).get("civ_card_details", []):
        m = cd.get("multiplier")
        if m is not None:
            counts[m] = counts.get(m, 0) + 1
    return counts


def _card_at_slot(state, slot_idx):
    cards = state.get("civ_display_cards", [])
    return cards[slot_idx] if slot_idx < len(cards) else None


def _green_score_delta(state, pi, symbol):
    """How many VP does adding this symbol give us?"""
    symbols = []
    for cd in _me(state, pi).get("civ_card_details", []):
        s = cd.get("symbol")
        if s is not None:
            symbols.append(s)

    def _calc(syms):
        counts = {}
        for s in syms:
            counts[s] = counts.get(s, 0) + 1
        if not counts:
            return 0
        total = 0
        for sn in range(1, max(counts.values()) + 1):
            sz = sum(1 for c in counts.values() if c >= sn)
            total += sz * sz
        return total

    return _calc(symbols + [symbol]) - _calc(symbols)


def _sand_score_delta(state, pi, mult_type):
    """How many VP does adding this multiplier card give us?"""
    me = _me(state, pi)
    if mult_type == MultiplierType.FARMER:
        return me["food_track"]
    elif mult_type == MultiplierType.TOOL_MAKER:
        return sum(me["tools"])
    elif mult_type == MultiplierType.BUILDER:
        return me["buildings_built"]
    elif mult_type == MultiplierType.SHAMAN:
        return me["people"]
    return 0


# ── State value estimator ────────────────────────────────────────────────

def _projected_final_vp(state, pi, extra_res=None, extra_ft=0, extra_tools=0,
                       extra_people=0, extra_cards=None, extra_buildings=0):
    """Estimate total final VP from current state + deltas."""
    me = state["players"][pi]
    
    ft = me["food_track"] + extra_ft
    tools = sum(me["tools"]) + extra_tools
    people = me["people"] + extra_people
    buildings = me["buildings_built"] + extra_buildings
    score = me["score"]
    
    # Resources
    res = {}
    for k, v in me["resources"].items():
        rk = k if isinstance(k, Resource) else Resource(k)
        res[rk] = v
    if extra_res:
        for r, v in extra_res.items():
            res[r] = res.get(r, 0) + v
    total_res = sum(res.values())
    
    # Green card scoring (actual)
    symbols = []
    for cd in me.get("civ_card_details", []):
        s = cd.get("symbol")
        if s is not None:
            symbols.append(s)
    if extra_cards:
        symbols.extend(extra_cards)
    sym_counts = {}
    for s in symbols:
        sym_counts[s] = sym_counts.get(s, 0) + 1
    green_vp = 0
    if sym_counts:
        for layer in range(1, max(sym_counts.values()) + 1):
            sz = sum(1 for c in sym_counts.values() if c >= layer)
            green_vp += sz * sz
    
    # Sand card scoring
    mult_counts = {}
    for cd in me.get("civ_card_details", []):
        m = cd.get("multiplier")
        if m is not None:
            mult_counts[m] = mult_counts.get(m, 0) + 1
    sand_vp = 0
    for mt, cnt in mult_counts.items():
        if mt == MultiplierType.FARMER:
            sand_vp += cnt * ft
        elif mt == MultiplierType.TOOL_MAKER:
            sand_vp += cnt * tools
        elif mt == MultiplierType.BUILDER:
            sand_vp += cnt * buildings
        elif mt == MultiplierType.SHAMAN:
            sand_vp += cnt * people
    
    # Future potential: expected VP from remaining rounds
    rounds_left = max(1, 16 - state["round"])
    food_deficit = max(0, people - ft)
    
    # Workers produce VP through cards, buildings, and resources
    # But food deficit costs productivity  
    productive_workers = max(0, people - food_deficit * 0.5)
    
    # Expected card VP per round: adjusted for player count (more competition in MP)
    np = state.get("num_players", 2)
    cards_avail = max(0.5, 3.0 - (np - 2) * 0.5)  # 2P:3.0, 3P:2.5, 4P:2.0
    card_potential = min(productive_workers * 0.5, cards_avail) * 4.0
    
    # Building potential: slightly more important in MP (shorter games)
    build_potential = min(productive_workers * (0.1 + (np - 2) * 0.02), 1.0) * 15.0
    
    # Infrastructure compounding
    infra_value = ft * 0.5 + tools * 0.3
    
    future = rounds_left * (card_potential + build_potential + infra_value - food_deficit * 2.0)
    
    return score + green_vp + sand_vp + total_res + future


# ── Dice probability ──────────────────────────────────────────────────────

def _dice_dist(n: int) -> Dict[int, float]:
    """Probability distribution of sum of n d6."""
    dist: Dict[int, float] = {0: 1.0}
    for _ in range(n):
        nd: Dict[int, float] = {}
        for s, p in dist.items():
            for f in range(1, 7):
                nd[s + f] = nd.get(s + f, 0) + p / 6.0
        dist = nd
    return dist

_DICE = {n: _dice_dist(n) for n in range(8)}

def _exact_expected_resources(n_dice: int, divisor: int, tool_bonus: int = 0) -> float:
    """Exact expected resources from n dice + tool_bonus, divided by divisor."""
    if n_dice <= 0:
        return max(0, tool_bonus // divisor)
    dist = _DICE.get(n_dice, _dice_dist(n_dice))
    return sum((k + tool_bonus) // divisor * p for k, p in dist.items())


def _building_vp(tile, res):
    """Calculate VP we'd get from this building."""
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


# ── Opponent profiling ────────────────────────────────────────────────────────

def _profile_opponent(state, opp_pi):
    """Infer opponent strategy from their visible card collection."""
    me = _me(state, opp_pi)
    symbols = set()
    for cd in me.get("civ_card_details", []):
        s = cd.get("symbol")
        if s is not None:
            symbols.add(s)
    n = len(symbols)
    # Next unique symbol is worth n² → (n+1)² = 2n+1
    green_next_value = 2 * n + 1 if n < 8 else 0

    mults = _my_multiplier_counts(state, opp_pi)
    dom_type = max(mults, key=mults.get) if mults else None
    dom_count = mults.get(dom_type, 0) if dom_type else 0

    return {
        "green_count": n,
        "missing": set(CivSymbol) - symbols,
        "green_next": green_next_value,
        "dom_mult": dom_type,
        "dom_count": dom_count,
    }


def _smart_denial(state, my_pi, card):
    """Estimate card value to the strongest opponent using profiling.

    Returns the max VP any opponent would gain from this card,
    accounting for their detected strategy."""
    best = 0.0
    for opp in range(state["num_players"]):
        if opp == my_pi:
            continue
        prof = _profile_opponent(state, opp)
        v = 0.0
        if hasattr(card, 'symbol') and card.symbol:
            if card.symbol in prof["missing"]:
                v += prof["green_next"]  # they want this symbol!
            else:
                v += 1.0  # duplicate
        if hasattr(card, 'multiplier') and card.multiplier:
            if card.multiplier == prof["dom_mult"]:
                v += _sand_score_delta(state, opp, card.multiplier)
                if prof["dom_count"] >= 2:
                    v += 3.0  # stacking specialist
            else:
                v += _sand_score_delta(state, opp, card.multiplier) * 0.5
        best = max(best, v)
    return best


class Champion(Strategy):
    """
    Champion strategy — tuned for maximum combined win rate.

    Key design principles:
    - Moderate infrastructure: food_track 4-5, tools 3-5, people 6-7
    - Aggressive civ card acquisition (biggest VP source in the game)
    - Smart card evaluation: green set delta + sand multiplier value
    - Buildings when affordable (VP during game + builder multiplier)
    - Resource diversity for flex/any buildings
    - Efficient food management (never overhunt)
    - OPPONENT PROFILING: detect opponent strategies, deny critical cards
    - BLOCKING: place workers on cards even without buying to deny opponents
    """

    def choose_placement(self, state, pi, available):
        me = _me(state, pi)
        res = _player_resources(state, pi)
        total_res = sum(res.values())
        food_track = me["food_track"]
        tools_total = sum(me["tools"])
        people = me["people"]
        round_num = state["round"]
        my_syms = _my_symbols(state, pi)
        num_players = state["num_players"]

        # ── Round context: estimate future resources from earlier placements ──
        my_pl = state.get("placements", {}).get(pi, {})
        projected_res = dict(res)  # resources AFTER this round's gatherings
        projected_ft = food_track
        for placed_loc_str, placed_num in my_pl.items():
            placed_loc = placed_loc_str if isinstance(placed_loc_str, Location) else None
            if placed_loc is None:
                for rl in RESOURCE_LOCATIONS:
                    if rl.value == placed_loc_str:
                        placed_loc = rl
                        break
            if placed_loc and placed_loc in RESOURCE_LOCATIONS:
                r = LOCATION_RESOURCE.get(placed_loc)
                if r and r != Resource.FOOD:
                    d = RESOURCE_VALUES[r]
                    exp = _exact_expected_resources(placed_num, d, min(tools_total, 4))
                    projected_res[r] = projected_res.get(r, 0) + exp
            elif placed_loc_str == Location.FIELD.value or placed_loc == Location.FIELD:
                projected_ft = food_track + 1
        projected_total = sum(projected_res.values())
        projected_cheap = projected_res.get(Resource.WOOD, 0) + projected_res.get(Resource.BRICK, 0)

        # Score all options with heuristic
        scored = []
        for loc, mn, mx in available:
            score, num = self._eval(
                loc, mn, mx, me, res, total_res, food_track, tools_total,
                people, round_num, my_syms, num_players, state, pi,
                projected_res, projected_total, projected_cheap, projected_ft,
            )
            scored.append((score, loc, num))

        scored.sort(key=lambda x: -x[0])

        # Use value function to enhance decisions
        if len(scored) >= 2:
            # Use projected final VP to evaluate all competitive options
            base_v = _projected_final_vp(state, pi)
            best = scored[0]
            best_delta = -999.0
            cutoff = max(scored[0][0] - 12.0, scored[-1][0])  # consider options within 12pts
            for s, loc, num in scored[:8]:  # top 8 candidates
                if s < cutoff:
                    break
                # Project delta VP from this placement
                extra_res = {}
                extra_ft = 0
                extra_tools = 0
                extra_people = 0
                extra_cards = []
                if loc in RESOURCE_LOCATIONS and LOCATION_RESOURCE.get(loc) != Resource.FOOD:
                    r2 = LOCATION_RESOURCE[loc]
                    d2 = RESOURCE_VALUES[r2]
                    exp = _exact_expected_resources(num, d2, min(tools_total, 4))
                    extra_res[r2] = exp
                elif loc == Location.FIELD:
                    extra_ft = 1
                elif loc == Location.TOOL_MAKER:
                    extra_tools = 1
                elif loc == Location.HUT:
                    extra_people = 1
                elif loc in CIV_CARD_LOCATIONS:
                    slot_idx = CIV_CARD_LOCATIONS.index(loc)
                    card = _card_at_slot(state, slot_idx)
                    if card and hasattr(card, 'symbol') and card.symbol:
                        extra_cards = [card.symbol]
                
                delta_v = _projected_final_vp(
                    state, pi, extra_res=extra_res, extra_ft=extra_ft,
                    extra_tools=extra_tools, extra_people=extra_people,
                    extra_cards=extra_cards if extra_cards else None,
                ) - base_v
                
                # In 2P: also consider denial effect on opponent
                denial_v = 0.0
                if num_players == 2 and loc in RESOURCE_LOCATIONS:
                    r2 = LOCATION_RESOURCE.get(loc)
                    if r2 and r2 != Resource.FOOD:
                        # Opponent loses this resource area for the round
                        opp_pi = 1 - pi
                        opp_base = _projected_final_vp(state, opp_pi)
                        # Opponent gets 0 from this resource (denied)
                        opp_loss = _exact_expected_resources(3, RESOURCE_VALUES[r2],
                            min(sum(state["players"][opp_pi]["tools"]), 4))
                        denial_v = opp_loss * 0.5  # half credit for denial
                
                # VF weight scales by player count: more VF in MP
                vf_w = 0.42 if num_players == 2 else 0.50
                combined = s + (delta_v + denial_v) * vf_w
                if combined > best_delta:
                    best_delta = combined
                    best = (s, loc, num)
        else:
            best = scored[0] if scored else (-999, available[0][0], available[0][1])


        self.think(f"champion: {best[1].value}×{best[2]} ({best[0]:.1f})")
        return best[1], best[2]

    def _eval(self, loc, mn, mx, me, res, total_res, food_track, tools_total,
              people, round_num, my_syms, num_players, state, pi,
              proj_res=None, proj_total=None, proj_cheap=None, proj_ft=None):

        my_mults = _my_multiplier_counts(state, pi)

        # Estimate rounds remaining (games usually end around round 13-17)
        # Use building stack depletion as a signal
        min_stack = min((si.get("size", 7) for si in state.get("building_stacks", [{}])), default=7)
        late_game = round_num >= 12 or min_stack <= 2

        # ── Field ──
        if loc == Location.FIELD:
            if late_game:
                # Late game: field only if farmer synergy is huge
                farmer_cnt = my_mults.get(MultiplierType.FARMER, 0)
                return (3.0 + farmer_cnt * 2.0 if farmer_cnt >= 2 and food_track < 8 else 2.0), 1
            if food_track < 4:
                base = 26.0 - food_track * 3
            elif food_track < 7:
                base = 14.0 - food_track
            else:
                base = 3.0
            farmer_cnt = my_mults.get(MultiplierType.FARMER, 0)
            if farmer_cnt > 0 and food_track < 8:
                base += farmer_cnt * 1.5
            # Deny field to opponent stacking Farmer cards
            for opp in range(num_players):
                if opp != pi:
                    p = _profile_opponent(state, opp)
                    if p["dom_mult"] == MultiplierType.FARMER and p["dom_count"] >= 2:
                        base += p["dom_count"] * 0.8
                        break
            return base, 1

        # ── Tool maker ──
        if loc == Location.TOOL_MAKER:
            if late_game:
                tm_cnt = my_mults.get(MultiplierType.TOOL_MAKER, 0)
                return (3.0 + tm_cnt * 2.0 if tm_cnt >= 2 and tools_total < 10 else 2.0), 1
            if tools_total < 4:
                base = 22.0 - tools_total * 2
            elif tools_total < 8:
                base = 12.0 - tools_total
            else:
                base = 3.0
            tm_cnt = my_mults.get(MultiplierType.TOOL_MAKER, 0)
            if tm_cnt > 0 and tools_total < 10:
                base += tm_cnt * 1.5
            # Deny tools to opponent stacking ToolMaker cards
            for opp in range(num_players):
                if opp != pi:
                    p = _profile_opponent(state, opp)
                    if p["dom_mult"] == MultiplierType.TOOL_MAKER and p["dom_count"] >= 2:
                        base += p["dom_count"] * 0.8
                        break
            return base, 1

        # ── Hut ──
        if loc == Location.HUT:
            if late_game:
                shaman_cnt = my_mults.get(MultiplierType.SHAMAN, 0)
                return (3.0 + shaman_cnt * 2.0 if shaman_cnt >= 2 and people < 10 else 1.0), 2
            # People compound: each extra person = +1 worker for ALL remaining rounds.
            # But ONLY valuable when food_track can absorb the extra mouth.
            rounds_left = max(1, 16 - round_num)
            food_surplus = food_track - people  # negative = deficit
            if people < 6 and food_track >= 3 and round_num <= 4:
                # Safe to add person: food track covers it
                base = 15.0 + rounds_left * 0.6  # ~22 in R3
            elif people < 7 and food_track >= people - 1 and round_num <= 6:
                base = 14.0 + rounds_left * 0.4  # ~18 in R4
            elif people < 8:
                base = 12.0 - people
            else:
                base = 3.0
            shaman_cnt = my_mults.get(MultiplierType.SHAMAN, 0)
            if shaman_cnt > 0 and people < 10:
                base += shaman_cnt * 1.5
            # Deny hut to opponent stacking Shaman cards
            for opp in range(num_players):
                if opp != pi:
                    p = _profile_opponent(state, opp)
                    if p["dom_mult"] == MultiplierType.SHAMAN and p["dom_count"] >= 2:
                        base += p["dom_count"] * 0.8
                        break
            return base, 2

        # ── Civilization cards (with opponent profiling + blocking) ──
        if loc in CIV_CARD_LOCATIONS:
            slot_idx = CIV_CARD_LOCATIONS.index(loc)
            cost = slot_idx + 1
            can_afford = total_res >= cost
            # Use projected resources (after earlier gatherings resolve)
            proj_t = proj_total if proj_total is not None else total_res
            can_likely = proj_t >= cost or total_res + people * 1.5 >= cost

            card = _card_at_slot(state, slot_idx)

            # ── Case 1: We can afford → evaluate normally + denial bonus ──
            if can_likely:
                base = 20.0 - cost * 2.5
                # Card urgency: scale with game progress
                my_card_count = len(me.get("civ_card_details", []))
                if my_card_count <= 2:
                    base += 3.0  # must start collecting ASAP
                # Cards-per-round tracking: Champion should maintain ~1.5 cards/round
                expected_cards = round_num * 1.3
                if my_card_count < expected_cards - 2:
                    base += 1.5  # falling behind on card collection
                # Late-game expensive card penalty: don't waste resources on bad cards
                if late_game and cost >= 2:
                    base -= cost * 0.8  # penalize by cost in late game
                # Resource efficiency: expensive slots need strong justification
                # Slot 1 (cost 1): always take — resources are cheap
                # Slot 2 (cost 2): slight hesitation
                # Slot 3 (cost 3): moderate penalty
                # Slot 4 (cost 4): strong penalty
                if not late_game and cost >= 2:
                    base -= (cost - 1) * 0.8
                # Multiplayer: slot 1 is premium (cheapest, most efficient)
                if num_players >= 3 and cost == 1:
                    base += 2.0
                if card:
                    if hasattr(card, 'symbol') and card.symbol:
                        base += _green_score_delta(state, pi, card.symbol) * 2.2
                    if hasattr(card, 'multiplier') and card.multiplier:
                        delta = _sand_score_delta(state, pi, card.multiplier)
                        rounds_left = max(1, 16 - round_num)
                        future = min(rounds_left * 0.3, 3.0)
                        base += (delta + future) * 1.0
                        already = my_mults.get(card.multiplier, 0)
                        if already >= 1:
                            base += 2.0
                    # Card immediate effect value
                    if hasattr(card, 'effect') and card.effect:
                        from stone_age.game_data import CardEffectType as CE
                        eff = card.effect
                        if eff.effect_type == CE.RESOURCE_CHOICE:
                            base += eff.value * 0.8  # free resources!
                        elif eff.effect_type == CE.EXTRA_CARD:
                            base += 3.0  # free card
                        elif eff.effect_type == CE.VP:
                            base += eff.value * 0.3
                        elif eff.effect_type == CE.AGRI_UP:
                            base += 1.0 + my_mults.get(MultiplierType.FARMER, 0) * 0.5
                        elif eff.effect_type == CE.TOOL_UP:
                            base += 0.8 + my_mults.get(MultiplierType.TOOL_MAKER, 0) * 0.5
                        elif eff.effect_type == CE.FOOD:
                            base += min(eff.value * 0.1, 0.8)
                    # Smart denial
                    denial = _smart_denial(state, pi, card)
                    if denial > 6:
                        base += (denial - 6) * 0.3
                if not can_afford:
                    base -= 4.0
                return base, 1

            # ── Case 2: Can't afford → consider PURE BLOCKING ──
            # Place a worker just to deny opponent, even without buying
            # Only worth it if denial value exceeds worker opportunity cost (~5 VP)
            if card:  # blocking works in all player counts
                denial = _smart_denial(state, pi, card)
                # Worker opportunity cost: ~5 VP (what a worker could do elsewhere)
                if denial >= 10:  # opponent gains 10+ VP → block is worth 1 worker
                    return denial * 0.4 - 2.0, 1  # blocking score

            return -10.0, 1

        # ── Resource gathering ──
        if loc in RESOURCE_LOCATIONS:
            resource = LOCATION_RESOURCE[loc]

            if resource == Resource.FOOD:
                food_needed = people - food_track
                food = me["food"]
                # Hunt when sacrificing would cost expensive resources
                if food + food_track + total_res < people:
                    # Even sacrificing ALL resources won't help — must hunt
                    shortfall = people - food - food_track - total_res
                    num = max(mn, min(mx, max(2, shortfall)))
                    return 5.0 + shortfall, max(mn, num)
                # Check: would feeding sacrifice expensive resources?
                food_deficit = max(0, people - food - food_track)
                if food_deficit > 0:
                    # What resources would be sacrificed?
                    cheap_avail = res.get(Resource.WOOD, 0) + res.get(Resource.BRICK, 0)
                    if cheap_avail < food_deficit:
                        # Would sacrifice stone/gold — hunting saves VP
                        expensive_sacrifice = food_deficit - cheap_avail
                        return 2.0 + expensive_sacrifice * 1.5, max(mn, min(mx, food_deficit))
                return 0.0, mn

            value = RESOURCE_VALUES[resource]
            current = res.get(resource, 0)
            est_tool_bonus = min(tools_total, 4)
            
            # Optimize worker count: try 2 and 3, pick best VP/worker
            best_num = max(mn, min(mx, 3))
            if mx >= 2 and mn <= 2:
                exp2 = _exact_expected_resources(2, value, est_tool_bonus)
                exp3 = _exact_expected_resources(min(mx, 3), value, est_tool_bonus)
                # Marginal value of 3rd worker
                marginal = (exp3 - exp2) * RESOURCE_VALUES.get(resource, 3)
                if marginal < 2.0:  # 3rd worker gives < 2 VP worth of resources
                    best_num = max(mn, min(mx, 2))  # save worker for other action
            num = best_num
            expected = _exact_expected_resources(num, value, est_tool_bonus)

            diversity = max(0, 5 - current) * 0.5
            value_bonus = (value - 3) * 0.8

            building_need = 0.0
            for si in state.get("building_stacks", []):
                tile = si.get("top")
                if tile and tile.building_type == BuildingType.FIXED and tile.cost:
                    building_need += tile.cost.get(resource, 0) * 1.0
            building_need = min(building_need, 3.0)

            # Wood/brick are CRITICAL for card payments — always need some
            cheap_res = res.get(Resource.WOOD, 0) + res.get(Resource.BRICK, 0)
            card_fuel_bonus = 0.0
            if cheap_res < 5 and value <= 4:
                card_fuel_bonus = (5 - cheap_res) * 0.6

            # In 2P: resource areas are exclusive. Prefer areas where we
            # get more value per worker (factoring in exact dice + tools)
            res_base = 9.0 - num_players * 0.3

            # 2P exclusive area bonus: deny opponent their most-needed resource
            exclusive_bonus = 0.0
            if num_players == 2:
                opp = state["players"][1 - pi]
                opp_res = {Resource(k) if isinstance(k, str) else k: v for k, v in opp["resources"].items()}
                opp_total = sum(opp_res.values())
                opp_tools = sum(opp["tools"])

                # Denial value: how much does opponent need THIS resource?
                opp_has = opp_res.get(resource, 0)
                # Opponent needs cheap resources for cards
                opp_cheap = opp_res.get(Resource.WOOD, 0) + opp_res.get(Resource.BRICK, 0)
                if resource in (Resource.WOOD, Resource.BRICK) and opp_cheap < 3:
                    exclusive_bonus += 1.5  # deny card fuel
                # Opponent needs this specific resource for buildings
                for si2 in state.get("building_stacks", []):
                    tile2 = si2.get("top")
                    if tile2 and tile2.building_type == BuildingType.FIXED and tile2.cost:
                        if tile2.cost.get(resource, 0) > opp_has:
                            exclusive_bonus += 0.8  # deny building resource
                            break
                # Efficiency advantage
                if expected >= 2.0:
                    opp_expected = _exact_expected_resources(3, value, min(opp_tools, 4))
                    if expected > opp_expected + 0.5:
                        exclusive_bonus += 0.5

            score = res_base + expected * 1.2 + diversity + value_bonus + building_need + card_fuel_bonus + exclusive_bonus
            return score, num

        # ── Buildings ──
        if loc in BUILDING_LOCATIONS:
            idx = BUILDING_LOCATIONS.index(loc)
            if idx < len(state["building_stacks"]):
                si = state["building_stacks"][idx]
                tile = si.get("top")
                if tile:
                    # Use projected resources (after earlier gatherings resolve)
                    eval_res = proj_res if proj_res else res
                    vp = _building_vp(tile, eval_res)
                    if vp is None:
                        vp = _building_vp(tile, res)  # fallback to current
                    if vp is not None:
                        score = 12.0 + vp * 0.4
                        builder_cnt = _my_multiplier_counts(state, pi).get(MultiplierType.BUILDER, 0)
                        if builder_cnt > 0:
                            score += builder_cnt * 1.0
                        if late_game:
                            score += 3.0  # spend everything!
                        return score, 1
                    # Can't afford — check if opponent can and it's worth blocking
                    opp_can_score = 0
                    for opp in range(num_players):
                        if opp != pi:
                            opp_res = _player_resources(state, opp)
                            opp_vp = _building_vp(tile, opp_res)
                            if opp_vp:
                                opp_can_score = max(opp_can_score, opp_vp)
                    if opp_can_score >= 15:  # opponent would get big VP
                        return opp_can_score * 0.3, 1  # block!
                    # How close am I?
                    if tile.building_type == BuildingType.FIXED:
                        missing = sum(max(0, n - res.get(r, 0)) for r, n in tile.cost.items())
                        if missing <= 2:
                            return 6.0, 1
                    elif tile.building_type in (BuildingType.FLEXIBLE, BuildingType.ANY):
                        if total_res >= 2:
                            return 5.0, 1
                    return 1.0, 1
            return 0.0, 1

        return 0.0, mn

    # ── Non-placement decisions ──

    def choose_tools(self, state, pi, dice_total, resource, available_tools):
        """Optimal tool allocation using marginal VP analysis."""
        divisor = RESOURCE_VALUES[resource]
        pip = RESOURCE_PIPS.get(resource, 2)

        # Sort tools by value (use smallest first for threshold crossing)
        sorted_tools = sorted(available_tools, key=lambda t: t[1])
        used = []
        running = dice_total

        # Pass 1: use tools that individually cross a threshold
        for idx, value in sorted_tools:
            if (running + value) // divisor > running // divisor:
                used.append(idx)
                running += value

        # Pass 2: for expensive resources (stone/gold), check if combining
        # unused tools together would cross the next threshold
        if divisor >= 5:
            remaining = [(i, v) for i, v in sorted_tools if i not in used]
            total_remaining = sum(v for _, v in remaining)
            if total_remaining > 0 and (running + total_remaining) // divisor > running // divisor:
                for idx, _ in remaining:
                    used.append(idx)

        return used

    def choose_building_payment(self, state, pi, tile):
        """Pay for buildings with most expensive resources to maximize VP."""
        res = _player_resources(state, pi)
        if tile.building_type == BuildingType.FIXED:
            return tile.cost if all(res.get(r, 0) >= n for r, n in tile.cost.items()) else None
        elif tile.building_type == BuildingType.FLEXIBLE:
            return _make_flex_payment(res, tile.count, tile.min_types, maximize_vp=True)
        elif tile.building_type == BuildingType.ANY:
            total = sum(res.values())
            if total <= 0:
                return None
            # Always maximize VP: use ALL resources (up to 7)
            count = min(7, total)
            return _pay_most_expensive(res, count)
        return None

    def choose_card_payment(self, state, pi, cost):
        """Pay for cards using VF-guided resource selection."""
        res = _player_resources(state, pi)
        
        # Try two orders: cheapest and most expensive
        cheapest = _pay_cheapest(res, cost)
        expensive = _pay_most_expensive(res, cost)
        
        if cheapest == expensive or not expensive or not cheapest:
            return cheapest or expensive
        
        # Use VF to decide which payment preserves more long-term value
        vf_cheap = _projected_final_vp(state, pi, extra_res={
            r: -v for r, v in cheapest.items()
        })
        vf_exp = _projected_final_vp(state, pi, extra_res={
            r: -v for r, v in expensive.items()
        })
        
        return cheapest if vf_cheap >= vf_exp else expensive

    def choose_resources(self, state, pi, count):
        res = _player_resources(state, pi)
        result = {}
        for _ in range(count):
            best_r = min(GATHERING_RESOURCES, key=lambda r: res.get(r, 0) + result.get(r, 0))
            result[best_r] = result.get(best_r, 0) + 1
        return result

    def choose_feed_resources(self, state, pi, food_needed):
        """Sacrifice cheapest resources for food (preserve expensive for buildings)."""
        return _pay_cheapest(_player_resources(state, pi), food_needed) or {}

    def choose_resources(self, state, pi, count):
        """When getting free resources, diversify but prefer expensive."""
        res = _player_resources(state, pi)
        result = {}
        for _ in range(count):
            # Pick resource we have least of, weighted toward expensive
            best_r = min(GATHERING_RESOURCES,
                         key=lambda r: (res.get(r, 0) + result.get(r, 0)) * 0.8
                                        - RESOURCE_VALUES[r] * 0.1)
            result[best_r] = result.get(best_r, 0) + 1
        return result
