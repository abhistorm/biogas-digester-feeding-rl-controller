"""Non-learning feeding policies used as baselines.

Each policy maps an observation dict to (requested_feed_kg_m3, mix).
"""
from __future__ import annotations

def fixed_feeding(obs: dict):
    """Same balanced ration every day, whatever the digester state."""
    return 0.9, "balanced"

def threshold_rule(obs: dict):
    """Hand-written operator rule using pH, VFA and temperature."""
    if obs["ph"] < 6.6 or obs["vfa"] > 3.0:
        return 0.0, "none"
    if obs["ph"] < 6.9 or obs["vfa"] > 1.5:
        return 0.4, "balanced"
    if obs["temperature"] < 23.0:
        return 0.5, "balanced"
    if obs["temperature"] > 30.0 and obs["vfa"] < 0.8:
        return 1.3, "balanced"
    return 0.9, "balanced"

def greedy_feeding(obs: dict):
    """Feed as much as possible while the digester looks healthy today."""
    if obs["ph"] >= 6.8 and obs["vfa"] < 2.0:
        return 1.5, "balanced"
    return 0.0, "none"

BASELINES = {
    "fixed_feeding": fixed_feeding,
    "threshold_rule": threshold_rule,
    "greedy_feeding": greedy_feeding,
}
