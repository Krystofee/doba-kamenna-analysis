#!/usr/bin/env python3
"""
Stone Age – ML Training Script with detailed monitoring.

Usage:
  python train.py dqn     --episodes 5000
  python train.py linear  --episodes 5000
  python train.py both    --episodes 5000
"""
import argparse
import os
import time
from collections import deque, Counter

import numpy as np

from stone_age.ml.env import StoneAgeEnv
from stone_age.ml.actions import NUM_ACTIONS, ACTION_DEFS
from stone_age.ml.features import FEATURE_DIM
from stone_age.ml.dqn import DQNAgent, Transition
from stone_age.ml.linear_ql import LinearQLAgent


# ─── Evaluation ───────────────────────────────────────────────────────────────

def evaluate(model_path: str, agent_type: str, num_games: int = 50, verbose_game: bool = False) -> dict:
    """Evaluate trained agent vs Greedy. Optionally trace one game."""
    from stone_age.ml.ml_strategy import TrainedMLStrategy
    from stone_age.engine import StoneAgeEngine
    from stone_age.strategy import GreedyStrategy

    wins = 0
    scores, opp_scores = [], []
    breakdowns = []

    for seed in range(num_games):
        ml = TrainedMLStrategy(f"ML", model_path, agent_type, seed=seed)
        gr = GreedyStrategy("Greedy", seed=seed + 1000)
        engine = StoneAgeEngine(2, [ml, gr], seed=seed + 2000, verbose=False)
        r = engine.run()
        if r.winner == 0:
            wins += 1
        scores.append(r.scores[0])
        opp_scores.append(r.scores[1])
        breakdowns.append(r.score_breakdown[0])

    result = {
        "win_rate": wins / num_games,
        "avg_score": np.mean(scores),
        "avg_opp": np.mean(opp_scores),
        "score_std": np.std(scores),
        "margin": np.mean(scores) - np.mean(opp_scores),
        "avg_during": np.mean([b["during_game"] for b in breakdowns]),
        "avg_green": np.mean([b["green_cards"] for b in breakdowns]),
        "avg_sand": np.mean([b["sand_cards"] for b in breakdowns]),
        "avg_left": np.mean([b["leftover_resources"] for b in breakdowns]),
    }

    # Trace one game if requested
    if verbose_game:
        ml = TrainedMLStrategy("ML", model_path, agent_type, seed=999)
        gr = GreedyStrategy("Greedy", seed=1999)
        engine = StoneAgeEngine(2, [ml, gr], seed=2999, verbose=False)
        r = engine.run()
        result["trace"] = r

    return result


def print_eval(ev: dict, label: str = ""):
    """Print evaluation results."""
    wr = ev["win_rate"] * 100
    print(f"    {'→ ' + label + ' ' if label else ''}vsGreedy: "
          f"win={wr:.0f}%  score={ev['avg_score']:.0f}±{ev['score_std']:.0f} "
          f"vs {ev['avg_opp']:.0f}  margin={ev['margin']:+.0f}")
    print(f"      breakdown: during={ev['avg_during']:.0f} "
          f"green={ev['avg_green']:.0f} sand={ev['avg_sand']:.0f} "
          f"left={ev['avg_left']:.0f}")


def print_trace_summary(ev: dict):
    """Print a sample game trace summary."""
    r = ev.get("trace")
    if not r:
        return
    print(f"    📋 Sample game ({r.num_rounds} rounds):")
    for pi in range(r.num_players):
        bd = r.score_breakdown[pi]
        w = " 🏆" if pi == r.winner else ""
        print(f"       P{pi} ({r.strategy_names[pi]}): {r.scores[pi]} VP "
              f"[game={bd['during_game']}, green={bd['green_cards']}, "
              f"sand={bd['sand_cards']}, left={bd['leftover_resources']}]{w}")
    # Show last few rounds of score progression
    if r.round_history:
        print(f"       Score by round: ", end="")
        for rh in r.round_history[-5:]:
            scores = "/".join(str(rh[pi]["score"]) for pi in range(r.num_players))
            print(f"R{rh[0]['round']}:{scores}  ", end="")
        print()


# ─── Training loop ────────────────────────────────────────────────────────────

class TrainingMonitor:
    """Tracks and displays detailed training metrics."""

    def __init__(self, window: int = 100):
        self.w = window
        self.rewards = deque(maxlen=window)
        self.wins = deque(maxlen=window)
        self.scores = deque(maxlen=window)
        self.opp_scores = deque(maxlen=window)
        self.steps_per_ep = deque(maxlen=window)
        self.actions = Counter()  # action index → count (reset periodically)
        self.q_values = deque(maxlen=1000)  # track Q-value magnitudes

    def record_episode(self, reward, won, my_score, opp_score, num_steps, ep_actions):
        self.rewards.append(reward)
        self.wins.append(1 if won else 0)
        self.scores.append(my_score)
        self.opp_scores.append(opp_score)
        self.steps_per_ep.append(num_steps)
        self.actions.update(ep_actions)

    def record_q(self, q_val):
        self.q_values.append(q_val)

    def format_line(self, ep, total, epsilon, opponent, elapsed):
        wr = np.mean(self.wins) * 100 if self.wins else 0
        r = np.mean(self.rewards) if self.rewards else 0
        sc = np.mean(self.scores) if self.scores else 0
        osc = np.mean(self.opp_scores) if self.opp_scores else 0
        spe = np.mean(self.steps_per_ep) if self.steps_per_ep else 0
        qm = np.mean(self.q_values) if self.q_values else 0

        return (f"  {ep:5d}/{total}  "
                f"r={r:+.2f}  w={wr:4.0f}%  "
                f"sc={sc:5.0f}vs{osc:4.0f}  "
                f"steps={spe:4.1f}  Q={qm:+.2f}  "
                f"ε={epsilon:.2f}  vs={opponent:3s}  {elapsed:.0f}s")

    def format_actions(self, top_n: int = 8):
        """Show top actions being taken."""
        if not self.actions:
            return ""
        total = sum(self.actions.values())
        top = self.actions.most_common(top_n)
        parts = []
        for idx, count in top:
            loc, num = ACTION_DEFS[idx]
            name = loc.value.replace("_", "")[:6]
            pct = count / total * 100
            parts.append(f"{name}×{num}:{pct:.0f}%")
        return "      actions: " + "  ".join(parts)

    def reset_actions(self):
        self.actions.clear()


def _train_loop(agent, env_args, episodes, eval_every, save_dir, tag,
                phase1_frac=0.35):
    is_dqn = isinstance(agent, DQNAgent)
    phase1_end = int(episodes * phase1_frac)

    env = StoneAgeEnv(**env_args, opponent_cls="RandomStrategy")
    os.makedirs(save_dir, exist_ok=True)

    mon = TrainingMonitor()
    best_wr = 0.0
    best_margin = -999
    t0 = time.time()

    for ep in range(1, episodes + 1):
        if ep == phase1_end + 1:
            print(f"\n  {'─'*55}")
            print(f"  CURRICULUM: Random → Greedy (ep {ep})")
            print(f"  {'─'*55}\n")
            env = StoneAgeEnv(**env_args, opponent_cls="GreedyStrategy")

        obs, mask = env.reset()
        ep_reward = 0.0
        ep_actions = []
        done = False
        steps = 0

        while not done:
            eps = agent.get_epsilon()
            action = agent.act(obs, mask, epsilon=eps)
            ep_actions.append(action)

            # Track Q-values for DQN
            if is_dqn and steps == 0:
                import torch
                with torch.no_grad():
                    qv = agent.q_net(torch.FloatTensor(obs).unsqueeze(0)).squeeze()
                    valid_q = qv[[i for i, m in enumerate(mask) if m]]
                    if len(valid_q) > 0:
                        mon.record_q(valid_q.max().item())

            next_obs, reward, done, info = env.step(action)
            next_mask = info.get("mask", [False] * NUM_ACTIONS)

            if is_dqn:
                agent.store(Transition(obs, action, reward, next_obs, done, mask, next_mask))
                agent.train_step()
            else:
                agent.update(obs, action, reward, next_obs, done, next_mask)

            ep_reward += reward
            obs, mask = next_obs, next_mask
            steps += 1

        my_score = info.get("my_score", 0)
        opp_score = info.get("opp_score", 0)
        won = info.get("winner") == 0
        mon.record_episode(ep_reward, won, my_score, opp_score, steps, ep_actions)

        # ── Periodic output ──
        if ep % 50 == 0:
            opp = "Rnd" if ep <= phase1_end else "Grd"
            elapsed = time.time() - t0
            print(mon.format_line(ep, episodes, agent.get_epsilon(), opp, elapsed))

        if ep % 200 == 0:
            print(mon.format_actions())
            mon.reset_actions()

        # ── Evaluation ──
        if ep % eval_every == 0:
            ext = ".pt" if is_dqn else ""
            path = os.path.join(save_dir, f"{tag}_ep{ep}{ext}")
            agent.save(path)

            do_trace = (ep % (eval_every * 2) == 0)  # trace every other eval
            ev = evaluate(path, "dqn" if is_dqn else "linear", 50, verbose_game=do_trace)
            print_eval(ev, f"ep{ep}")

            if do_trace:
                print_trace_summary(ev)

            wr = ev["win_rate"]
            margin = ev["margin"]
            if wr > best_wr or (wr == best_wr and margin > best_margin):
                best_wr = wr
                best_margin = margin
                bp = os.path.join(save_dir, f"{tag}_best{ext}")
                agent.save(bp)
                print(f"    ★ best={best_wr*100:.0f}% margin={best_margin:+.0f} → {bp}")

    ext = ".pt" if is_dqn else ""
    fp = os.path.join(save_dir, f"{tag}_final{ext}")
    agent.save(fp)

    # Final comprehensive eval
    print(f"\n  {'='*55}")
    print(f"  FINAL EVALUATION ({tag})")
    print(f"  {'='*55}")
    ev = evaluate(fp, "dqn" if is_dqn else "linear", 100, verbose_game=True)
    print_eval(ev, "final")
    print_trace_summary(ev)
    print(f"  Best: wr={best_wr*100:.0f}% margin={best_margin:+.0f}")
    return fp, best_wr


# ─── Agent constructors ──────────────────────────────────────────────────────

def train_dqn(episodes, eval_every, save_dir):
    print(f"\n{'='*60}")
    print(f"  DQN – {episodes} eps (curriculum Random→Greedy)")
    print(f"{'='*60}\n")
    agent = DQNAgent(
        state_dim=FEATURE_DIM, action_dim=NUM_ACTIONS, hidden=256,
        lr=3e-4, gamma=0.99, buffer_size=50_000, batch_size=128,
        target_update=300, epsilon_start=1.0, epsilon_end=0.05,
        epsilon_decay=int(episodes * 10),
    )
    return _train_loop(agent, {"num_players": 2, "seed": 42}, episodes,
                       eval_every, save_dir, "dqn")


def train_linear(episodes, eval_every, save_dir):
    print(f"\n{'='*60}")
    print(f"  Linear QL – {episodes} eps (curriculum Random→Greedy)")
    print(f"{'='*60}\n")
    agent = LinearQLAgent(
        state_dim=FEATURE_DIM, action_dim=NUM_ACTIONS,
        lr=0.003, gamma=0.99, epsilon_start=1.0, epsilon_end=0.05,
        epsilon_decay=int(episodes * 10),
    )
    return _train_loop(agent, {"num_players": 2, "seed": 123}, episodes,
                       eval_every, save_dir, "linear")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("agent", choices=["dqn", "linear", "both"])
    p.add_argument("--episodes", type=int, default=5000)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--save-dir", default="models")
    a = p.parse_args()

    if a.agent in ("dqn", "both"):
        train_dqn(a.episodes, a.eval_every, a.save_dir)
    if a.agent in ("linear", "both"):
        train_linear(a.episodes, a.eval_every, a.save_dir)


if __name__ == "__main__":
    main()
