"""
Stone Age ML – Strategy wrappers for ML agents.

PlaceholderMLStrategy: Used during training (env.py sets actions externally).
DQNStrategy / LinearQLStrategy: Inference wrappers for trained models.
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

from stone_age.game_data import (
    BuildingTile, BuildingType, Location, Resource,
    RESOURCE_PIPS, RESOURCE_VALUES, GATHERING_RESOURCES,
)
from stone_age.strategy import (
    Strategy, _can_pay_flex, _make_flex_payment,
    _pay_cheapest, _pay_most_expensive, _player_resources,
)


class PlaceholderMLStrategy(Strategy):
    """
    Strategy stub used during RL training.
    The environment sets the next action externally via set_next_action().
    Non-placement decisions use greedy heuristics.
    """

    def __init__(self, name: str, seed=None):
        super().__init__(name, seed)
        self._next_loc: Optional[Location] = None
        self._next_num: int = 1

    def set_next_action(self, loc: Location, num: int):
        self._next_loc = loc
        self._next_num = num

    def choose_placement(self, state, player_idx, available):
        if self._next_loc is not None:
            loc, num = self._next_loc, self._next_num
            self._next_loc = None
            # Validate
            for a_loc, mn, mx in available:
                if a_loc == loc:
                    return loc, max(mn, min(mx, num))
            # Fallback
            return available[0][0], available[0][1]
        return available[0][0], available[0][1]

    # ── Non-placement decisions: use greedy heuristics ────────────────

    def choose_tools(self, state, pi, dice_total, resource, available_tools):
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
        result: Dict[Resource, int] = {}
        for _ in range(count):
            best_r = min(GATHERING_RESOURCES, key=lambda r: res.get(r, 0) + result.get(r, 0))
            result[best_r] = result.get(best_r, 0) + 1
        return result

    def choose_feed_resources(self, state, pi, food_needed):
        return _pay_cheapest(_player_resources(state, pi), food_needed) or {}


class TrainedMLStrategy(Strategy):
    """
    Inference wrapper for a trained ML agent.
    Loads model weights and uses them to select actions.
    """

    def __init__(self, name: str, model_path: str, agent_type: str = "dqn", seed=None):
        super().__init__(name, seed)
        self.model_path = model_path
        self.agent_type = agent_type
        self._agent = None
        self._load_agent()

    def _load_agent(self):
        import torch
        from stone_age.ml.features import extract_features, FEATURE_DIM
        from stone_age.ml.actions import NUM_ACTIONS, get_action_mask, action_to_placement

        if self.agent_type == "dqn":
            from stone_age.ml.dqn import DQNAgent
            self._agent = DQNAgent(FEATURE_DIM, NUM_ACTIONS)
            self._agent.load(self.model_path)
        elif self.agent_type == "linear":
            from stone_age.ml.linear_ql import LinearQLAgent
            self._agent = LinearQLAgent(FEATURE_DIM, NUM_ACTIONS)
            self._agent.load(self.model_path)

    def choose_placement(self, state, player_idx, available):
        from stone_age.ml.features import extract_features
        from stone_age.ml.actions import get_action_mask, action_to_placement

        obs = extract_features(state, player_idx)
        mask = get_action_mask(available)
        action = self._agent.act(obs, mask, epsilon=0.0)  # greedy
        loc, num = action_to_placement(action)

        # Validate
        for a_loc, mn, mx in available:
            if a_loc == loc:
                return loc, max(mn, min(mx, num))
        return available[0][0], available[0][1]

    # Non-placement: same greedy heuristics as Placeholder
    def choose_tools(self, state, pi, dice_total, resource, available_tools):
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
        result: Dict[Resource, int] = {}
        for _ in range(count):
            best_r = min(GATHERING_RESOURCES, key=lambda r: res.get(r, 0) + result.get(r, 0))
            result[best_r] = result.get(best_r, 0) + 1
        return result

    def choose_feed_resources(self, state, pi, food_needed):
        return _pay_cheapest(_player_resources(state, pi), food_needed) or {}
