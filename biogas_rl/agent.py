"""Tabular SARSA(lambda) with replacing eligibility traces, from scratch (NumPy).

On-policy SARSA(lambda) is used rather than off-policy Q(lambda): with
eligibility traces and epsilon-greedy exploration, on-policy updates are
 markedly more stable in this delayed-reward, slow-dynamics problem.
"""
from __future__ import annotations
import numpy as np
from .simulator import ACTIONS

TEMP_EDGES = (22.0, 27.0, 32.0)
VFA_EDGES = (0.5, 1.5, 3.0)
M_EDGES = (0.5, 1.0)
S_EDGES = (4.0, 8.0)
PH_EDGES = (6.6, 7.0)
N_STATES = 4 * 4 * 3 * 3   # temp x VFA x pH x substrate (all directly measurable)

def _bin(value: float, edges) -> int:
    return int(np.searchsorted(edges, value, side="right"))

def discretise(obs: dict) -> int:
    t = _bin(obs["temperature"], TEMP_EDGES)
    v = _bin(obs["vfa"], VFA_EDGES)
    s = _bin(obs["substrate"], S_EDGES)
    ph = _bin(obs["ph"], PH_EDGES)
    return (((t * 4 + v) * 3 + ph) * 3 + s)

class SarsaLambdaAgent:
    def __init__(self, n_states: int = N_STATES, n_actions: int = len(ACTIONS),
                 alpha: float = 0.12, gamma: float = 0.98, lam: float = 0.8,
                 epsilon: float = 0.3, seed: int = 0):
        # Weak prior favouring feeding, so unvisited states do not default to
        # the no-feed action; training quickly overwrites it where visited.
        prior = np.array([0.0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.65, 0.75])
        self.Q = np.tile(prior[:n_actions], (n_states, 1)).astype(float)
        self._prior = prior[:n_actions]
        self.traces = np.zeros_like(self.Q)
        self.alpha, self.gamma, self.lam = alpha, gamma, lam
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)
        self.n_actions = n_actions

    def act(self, state: int, explore: bool = True) -> int:
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        return int(np.argmax(self.Q[state]))

    def greedy_action(self, state: int) -> int:
        return int(np.argmax(self.Q[state]))

    def reset_traces(self):
        self.traces[:] = 0.0

    def update(self, state: int, action: int, reward: float,
               next_state: int, next_action: int | None = None,
               done: bool = False) -> float:
        """One SARSA(lambda) update; returns the TD error."""
        if done:
            target = reward
        elif next_action is None:
            target = reward + self.gamma * float(np.max(self.Q[next_state]))
        else:
            target = reward + self.gamma * float(self.Q[next_state, next_action])
        td_error = target - self.Q[state, action]
        self.traces[state, action] = 1.0  # replacing traces
        self.Q += self.alpha * td_error * self.traces
        self.traces *= 0.0 if done else self.gamma * self.lam
        return float(td_error)

    def visited_fraction(self) -> float:
        return float(np.mean(np.any(self.Q != self._prior, axis=1)))

QLambdaAgent = SarsaLambdaAgent  # backwards-compatible alias
