"""
Stone Age ML – RL Environment wrapper.

Wraps the game engine to provide a step-based interface for RL training.
Each "step" corresponds to one placement decision by the learning agent.
The opponent uses a fixed strategy (self-play or vs heuristic).
"""
from __future__ import annotations

import random
from typing import List, Optional, Tuple

import numpy as np

from stone_age.engine import StoneAgeEngine, GameResult
from stone_age.game_data import Location
from stone_age.ml.actions import (
    ACTION_DEFS,
    NUM_ACTIONS,
    action_to_placement,
    get_action_mask,
)
from stone_age.ml.features import FEATURE_DIM, extract_features
from stone_age.strategy import Strategy, GreedyStrategy

from stone_age.ml.ml_strategy import PlaceholderMLStrategy


class StoneAgeEnv:
    """
    RL environment for Stone Age.

    The learning agent controls player 0. All other players use `opponent_strategy`.
    Each call to `step(action)` makes one placement decision and advances the game
    until it's player 0's turn again (or the game ends).

    Observation: feature vector (FEATURE_DIM,)
    Action: int [0, NUM_ACTIONS)
    Reward: VP gained since last step (shaped) + terminal bonus
    """

    def __init__(
        self,
        num_players: int = 2,
        opponent_cls: str = "GreedyStrategy",
        seed: Optional[int] = None,
    ):
        self.num_players = num_players
        self.opponent_cls = opponent_cls
        self.seed = seed
        self._rng = random.Random(seed)
        self.observation_dim = FEATURE_DIM
        self.action_dim = NUM_ACTIONS

        # Filled on reset
        self.engine: Optional[StoneAgeEngine] = None
        self._ml_strategy: Optional[PlaceholderMLStrategy] = None
        self._prev_score: int = 0
        self._step_count: int = 0

    def reset(self) -> Tuple[np.ndarray, List[bool]]:
        """Reset environment to a new game. Returns (observation, action_mask)."""
        game_seed = self._rng.randint(0, 2**31)

        # Build strategies: player 0 = ML placeholder, rest = opponent
        self._ml_strategy = PlaceholderMLStrategy("MLAgent", seed=game_seed)
        strategies = [self._ml_strategy]
        for i in range(1, self.num_players):
            strategies.append(self._create_opponent(game_seed + i * 1000))

        self.engine = StoneAgeEngine(
            num_players=self.num_players,
            strategies=strategies,
            seed=game_seed,
            verbose=False,
        )

        # Setup game
        self.engine._setup()
        self.engine.round_number = 1
        self._prev_score = 0
        self._step_count = 0

        # Start the game loop until ML agent needs to decide
        return self._advance_to_ml_decision()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, dict]:
        """
        Execute one placement action for the ML agent.

        Returns: (observation, reward, done, info)
        """
        # Execute the ML agent's placement directly
        e = self.engine
        loc, num = action_to_placement(action)

        # Validate against available
        available = e._get_available_placements(0, e._unplaced[0])
        valid = [(l, mn, mx) for l, mn, mx in available if l == loc]
        if valid:
            _, mn, mx = valid[0]
            num = max(mn, min(mx, num))
        else:
            # Fallback to first available
            loc, mn, _ = available[0] if available else (Location.HUNTING, 1, 1)
            num = mn

        e.placements[0][loc] = num
        e._unplaced[0] -= num
        e._placement_current = (0 + 1) % e.num_players

        # Resume game until next ML decision (or game ends)
        obs, mask = self._advance_to_ml_decision()

        done = self.engine.game_over
        current_score = self.engine.players[0].score

        # Shaped reward: VP gained this step
        reward = (current_score - self._prev_score) * 0.01
        self._prev_score = current_score

        info = {"mask": mask}

        if done:
            # Run final scoring FIRST (green cards, sand multipliers, leftover resources)
            for fpi in range(self.engine.num_players):
                self.engine._final_score_player(fpi)
            final_scores = [p.score for p in self.engine.players]

            my_score = final_scores[0]
            best_opp = max(final_scores[1:])
            margin = (my_score - best_opp) / max(abs(best_opp), 1)

            # Terminal reward: big signal based on outcome
            reward = 0.0  # reset shaped reward — terminal dominates
            if my_score > best_opp:
                reward = 2.0 + margin  # win: 2.0 + margin bonus
            elif my_score == best_opp:
                reward = 0.5
            else:
                reward = -1.0 + margin  # lose: -1.0 + (negative) margin

            info["final_scores"] = final_scores
            info["winner"] = 0 if my_score >= best_opp else -1
            info["my_score"] = my_score
            info["opp_score"] = best_opp

        self._step_count += 1
        return obs, reward, done, info

    def _advance_to_ml_decision(self) -> Tuple[np.ndarray, List[bool]]:
        """
        Run the game forward until the ML agent (player 0) needs to make
        a placement decision. Returns (observation, action_mask).
        """
        safety = 0
        while not self.engine.game_over:
            safety += 1
            if safety > 5000:
                self.engine.game_over = True
                break
            try:
                self._run_one_round_step()
            except _NeedAction as e:
                state = self.engine._create_state_view()
                obs = extract_features(state, 0)
                mask = get_action_mask(e.available)
                return obs, mask

        state = self.engine._create_state_view()
        obs = extract_features(state, 0)
        mask = [False] * NUM_ACTIONS
        return obs, mask

    def _run_one_round_step(self):
        """Run game logic, potentially raising _NeedAction."""
        if self.engine.game_over:
            return

        # We need to manually drive the game loop to intercept ML decisions
        e = self.engine

        if not hasattr(e, '_in_round') or not e._in_round:
            # Start a new round
            e._in_round = True
            e._refill_civ_display()
            e._round_phase = 'placement'
            e.placements = {i: {} for i in range(e.num_players)}
            e._unplaced = {i: e.players[i].people for i in range(e.num_players)}
            e._placement_current = e.start_player

        if e._round_phase == 'placement':
            self._do_placement_step(e)
        elif e._round_phase == 'resolution':
            e._resolution_phase()
            e._round_phase = 'feeding'
        elif e._round_phase == 'feeding':
            e._feeding_phase()
            e._capture_round_snapshot()
            e._round_phase = 'cleanup'
        elif e._round_phase == 'cleanup':
            e._cleanup_phase()
            e._check_game_end()
            e._in_round = False
            if not e.game_over:
                e.round_number += 1

    def _do_placement_step(self, e):
        """Handle one placement step - may raise _NeedAction for player 0."""
        # Check if placement phase is done
        if not any(e._unplaced[i] > 0 for i in range(e.num_players)):
            e._round_phase = 'resolution'
            return

        current = e._placement_current

        # Skip players with no workers left
        attempts = 0
        while e._unplaced[current] <= 0:
            current = (current + 1) % e.num_players
            attempts += 1
            if attempts >= e.num_players:
                e._round_phase = 'resolution'
                return

        available = e._get_available_placements(current, e._unplaced[current])
        if not available:
            # Force hunting
            e.placements[current][Location.HUNTING] = e._unplaced[current]
            e._unplaced[current] = 0
        elif current == 0:
            # ML agent's turn - check if action is pre-set (from step())
            if self._ml_strategy._next_loc is not None:
                loc = self._ml_strategy._next_loc
                num = self._ml_strategy._next_num
                self._ml_strategy._next_loc = None
                valid = [(l, mn, mx) for l, mn, mx in available if l == loc]
                if valid:
                    _, mn, mx = valid[0]
                    num = max(mn, min(mx, num))
                else:
                    loc, num = available[0][0], available[0][1]
                e.placements[0][loc] = num
                e._unplaced[0] -= num
            else:
                # Need action from the RL agent
                raise _NeedAction(available)
        else:
            # Opponent's turn - let their strategy decide
            state_view = e._create_state_view()
            strategy = e.strategies[current]
            loc, num = strategy.choose_placement(state_view, current, available)

            # Validate
            valid = [(l, mn, mx) for l, mn, mx in available if l == loc]
            if not valid:
                loc = Location.HUNTING
                num = e._unplaced[current]
            else:
                _, mn, mx = valid[0]
                num = max(mn, min(mx, num))

            e.placements[current][loc] = num
            e._unplaced[current] -= num
            _ = strategy.get_thoughts()

        e._placement_current = (current + 1) % e.num_players

    def _create_opponent(self, seed: int) -> Strategy:
        from stone_age.strategy import GreedyStrategy, RandomStrategy
        if self.opponent_cls == "GreedyStrategy":
            return GreedyStrategy("Greedy", seed=seed)
        elif self.opponent_cls == "RandomStrategy":
            return RandomStrategy("Random", seed=seed)
        else:
            return GreedyStrategy("Greedy", seed=seed)


class _NeedAction(Exception):
    """Raised when the ML agent needs to make a decision."""
    def __init__(self, available):
        self.available = available
