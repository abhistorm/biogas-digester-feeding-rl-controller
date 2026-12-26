"""Training loop and held-out evaluation."""
from __future__ import annotations
import numpy as np
from .agent import SarsaLambdaAgent, discretise
from .baselines import BASELINES
from .simulator import ACTIONS, DigesterConfig, DigesterEnv

def train_agent(episodes: int = 3000, episode_days: int = 270, seed: int = 7):
    """Train SARSA(lambda) on randomised digesters and random start seasons."""
    rng = np.random.default_rng(seed)
    agent = SarsaLambdaAgent(seed=seed)
    history = {"episode_reward": [], "episode_gas_per_m3": [], "episode_sour_days": []}
    for ep in range(episodes):
        frac = ep / max(1, episodes - 1)
        agent.epsilon = 0.3 * (1 - frac) + 0.01 * frac
        agent.alpha = 0.12 * (1 - 0.75 * frac)
        config = DigesterConfig.randomised(rng, wide_initial=True)
        env = DigesterEnv(config, seed=int(rng.integers(1 << 31)))
        obs = env.reset()
        agent.reset_traces()
        total_reward = 0.0
        state = discretise(obs)
        action = agent.act(state, explore=True)
        for day in range(episode_days):
            obs, reward, _ = env.step(action)
            next_state = discretise(obs)
            next_action = agent.act(next_state, explore=True)
            agent.update(state, action, reward, next_state, next_action,
                         done=(day == episode_days - 1))
            state, action = next_state, next_action
            total_reward += reward
        history["episode_reward"].append(total_reward)
        history["episode_gas_per_m3"].append(env.total_gas_m3 / config.volume_m3)
        history["episode_sour_days"].append(env.sour_days)
    return agent, history

def run_policy(policy_name: str, agent: SarsaLambdaAgent | None,
               n_digesters: int = 80, days: int = 365, seed: int = 20261226):
    """Evaluate one policy on held-out randomised digesters.

    Every policy sees the identical set of digester configs and the same
    per-digester weather/feedstock random streams, so comparisons are paired.
    """
    rng = np.random.default_rng(seed)
    configs = [DigesterConfig.randomised(rng) for _ in range(n_digesters)]
    env_seeds = [int(rng.integers(1 << 31)) for _ in range(n_digesters)]
    rows, example = [], None
    for i, (config, env_seed) in enumerate(zip(configs, env_seeds)):
        env = DigesterEnv(config, seed=env_seed)
        obs = env.reset()
        ph_trace, gas_trace, vfa_trace = [], [], []
        for _ in range(days):
            if policy_name == "rl_sarsa_lambda":
                action = agent.greedy_action(discretise(obs))
                obs, _, info = env.step(action)
            else:
                feed, mix = BASELINES[policy_name](obs)
                obs, _, info = env.step_feed(feed, mix)
            ph_trace.append(info["ph"]); gas_trace.append(info["gas_per_m3"])
            vfa_trace.append(info["vfa"])
        rows.append({
            "gas_m3_per_m3_year": env.total_gas_m3 / config.volume_m3,
            "sour_days": env.sour_days,
            "feed_kg_per_m3_year": env.total_feed_kg / config.volume_m3,
            "gas_per_kg_feed": (env.total_gas_m3 / env.total_feed_kg
                                if env.total_feed_kg > 0 else 0.0),
            "mean_ph": float(np.mean(ph_trace)),
            "ph_std": float(np.std(ph_trace)),
            "mean_vfa": float(np.mean(vfa_trace)),
        })
        if i == 0:
            example = {"ph": ph_trace, "gas_per_m3": gas_trace, "vfa": vfa_trace}
    summary = {}
    for key in rows[0]:
        values = np.array([r[key] for r in rows], dtype=float)
        summary[key] = {"mean": float(values.mean()), "std": float(values.std()),
                        "min": float(values.min()), "max": float(values.max())}
    return summary, example
