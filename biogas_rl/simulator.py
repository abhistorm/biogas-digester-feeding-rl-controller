"""Physics-lite anaerobic digester simulator (synthetic, daily time step).

State (per m^3 of digester volume):
  S    undegraded volatile solids substrate, kg VS / m^3
  VFA  volatile fatty acids, g/L (= kg/m^3)
  M    methanogen population index, dimensionless in [0.2, 1.6]
  alk  alkalinity buffer, g/L

Daily dynamics:
  temperature   seasonal sinusoid + noise; microbial rate factor is a
                Gaussian around the mesophilic optimum of 37 C.
  hydrolysis    substrate -> VFA at rate kh * f(T) * S (mix dependent)
  methanogenesis VFA -> biogas, Monod in VFA, scaled by M, f(T) and a
                sigmoid pH-inhibition term
  pH            7.55 - 2.0 * VFA / (VFA + alk)
  methanogens   grow with VFA consumption, decay slowly, extra loss when sour
  washout       substrate and VFA leave with effluent
  feedstock     daily availability varies seasonally with noise; the feed
                actually delivered is capped by availability
A day is "sour" when pH < 6.5. This is a deliberately simplified,
synthetic model for controller research -- not a calibrated plant model.
"""
from __future__ import annotations
from dataclasses import dataclass, replace
import numpy as np

# action index -> (requested feed kg VS/m^3/day, mix name)
ACTIONS = [
    (0.0, "none"),
    (0.3, "balanced"),
    (0.6, "balanced"),
    (0.9, "balanced"),
    (1.2, "balanced"),
    (1.5, "balanced"),
    (0.9, "carbon_rich"),
    (1.3, "carbon_rich"),
]
MIX = {  # hydrolysis multiplier, alkalinity added per kg feed, gas yield factor
    "none": (1.0, 0.0, 1.0),
    "balanced": (1.0, 0.05, 1.0),
    "carbon_rich": (0.72, 0.10, 0.94),
}
SOUR_PH = 6.5

@dataclass
class DigesterConfig:
    volume_m3: float = 10.0
    base_temp_c: float = 27.0
    temp_amplitude_c: float = 7.0
    season_phase_days: float = 0.0
    alkalinity: float = 3.0
    hydrolysis_rate: float = 0.15
    methanogenesis_rate: float = 2.6
    initial_substrate: float = 4.0
    initial_vfa: float = 1.0
    initial_methanogens: float = 0.8
    feedstock_level: float = 1.0   # scales daily availability
    start_day: int = 0

    @classmethod
    def randomised(cls, rng: np.random.Generator, wide_initial: bool = False) -> "DigesterConfig":
        return cls(
            volume_m3=float(rng.uniform(4, 40)),
            base_temp_c=float(rng.uniform(24, 30)),
            temp_amplitude_c=float(rng.uniform(4, 9)),
            season_phase_days=float(rng.uniform(0, 365)),
            alkalinity=float(rng.uniform(2.2, 4.0)),
            hydrolysis_rate=float(rng.uniform(0.12, 0.18)),
            methanogenesis_rate=float(rng.uniform(2.3, 2.9)),
            initial_substrate=float(rng.uniform(1, 14) if wide_initial else rng.uniform(2, 7)),
            initial_vfa=float(rng.uniform(0.2, 4.5) if wide_initial else rng.uniform(0.4, 2.0)),
            initial_methanogens=float(rng.uniform(0.25, 1.5) if wide_initial else rng.uniform(0.5, 1.1)),
            feedstock_level=float(rng.uniform(0.8, 1.25)),
            start_day=int(rng.integers(0, 365)),
        )

class DigesterEnv:
    """Daily-step digester environment with a Gym-like reset/step API."""
    def __init__(self, config: DigesterConfig | None = None, seed: int = 0):
        self.config = config or DigesterConfig()
        self.rng = np.random.default_rng(seed)
        self.reset(seed=seed)

    def reset(self, seed: int | None = None, config: DigesterConfig | None = None):
        if config is not None:
            self.config = config
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        c = self.config
        self.S = c.initial_substrate
        self.VFA = c.initial_vfa
        self.M = c.initial_methanogens
        self.alk = c.alkalinity
        self.day = 0
        self.total_gas_m3 = 0.0
        self.total_feed_kg = 0.0
        self.sour_days = 0
        return self.observation()

    # -- derived quantities -------------------------------------------------
    @property
    def ph(self) -> float:
        return 7.55 - 2.0 * self.VFA / (self.VFA + self.alk)

    def temperature(self, day: int | None = None) -> float:
        d = self.day if day is None else day
        c = self.config
        return c.base_temp_c + c.temp_amplitude_c * np.sin(
            2 * np.pi * (c.start_day + d + c.season_phase_days) / 365.0)

    @staticmethod
    def temp_factor(temp_c: float) -> float:
        return float(np.exp(-((temp_c - 37.0) / 14.0) ** 2))

    def availability(self) -> float:
        """Feedstock available today, kg VS/m^3 (seasonal + noise)."""
        c = self.config
        seasonal = 1.0 + 0.35 * np.sin(2 * np.pi * (c.start_day + self.day) / 365.0 + 1.0)
        noise = float(self.rng.lognormal(mean=0.0, sigma=0.25))
        return max(0.0, 1.7 * c.feedstock_level * seasonal * noise)

    def observation(self, available: float | None = None) -> dict:
        return {
            "substrate": self.S, "vfa": self.VFA, "methanogens": self.M,
            "ph": self.ph, "temperature": float(self.temperature()),
            "alkalinity": self.alk, "day": self.day,
            "available_feed": self._peek_availability if available is None else available,
        }

    _peek_availability = 1.7

    def clone(self) -> "DigesterEnv":
        other = DigesterEnv.__new__(DigesterEnv)
        other.config = replace(self.config)
        other.rng = np.random.default_rng(0)
        other.S, other.VFA, other.M, other.alk = self.S, self.VFA, self.M, self.alk
        other.day = self.day
        other.total_gas_m3, other.total_feed_kg, other.sour_days = (
            self.total_gas_m3, self.total_feed_kg, self.sour_days)
        other._peek_availability = self._peek_availability
        return other

    # -- dynamics -----------------------------------------------------------
    def step(self, action: int):
        if not 0 <= action < len(ACTIONS):
            raise ValueError(f"action {action} out of range")
        requested, mix = ACTIONS[action]
        return self.step_feed(requested, mix)

    def step_feed(self, requested_feed: float, mix: str = "balanced"):
        if requested_feed < 0:
            raise ValueError("feed cannot be negative")
        if mix not in MIX:
            raise ValueError(f"unknown mix {mix!r}")
        c = self.config
        available = self.availability()
        feed = min(requested_feed, available)          # kg VS/m^3 delivered
        temp = float(self.temperature() + self.rng.normal(0, 0.8))
        f_t = self.temp_factor(temp)
        ph_before = self.ph
        inhibition = 1.0 / (1.0 + np.exp(-(ph_before - 6.2) * 3.5))
        hyd_mult, alk_add, yield_mult = MIX[mix]

        hydrolysis = c.hydrolysis_rate * hyd_mult * f_t * self.S
        methanogenesis = min(
            c.methanogenesis_rate * self.M * f_t * self.VFA / (0.8 + self.VFA) * inhibition,
            self.VFA + hydrolysis)
        gas_per_m3 = 0.55 * yield_mult * methanogenesis   # m^3 biogas / m^3 / day

        self.S = max(0.0, self.S + feed - hydrolysis - 0.025 * self.S)
        self.VFA = max(0.0, self.VFA + hydrolysis - methanogenesis - 0.08 * self.VFA)
        self.alk = float(np.clip(self.alk + alk_add * feed - 0.01 * (self.alk - c.alkalinity), 1.0, 6.0))
        sour = self.ph < SOUR_PH
        self.M = float(np.clip(
            self.M + 0.035 * methanogenesis * inhibition - 0.018 * self.M
            - (0.02 if sour else 0.0), 0.2, 1.6))

        gas_m3 = gas_per_m3 * c.volume_m3
        self.total_gas_m3 += gas_m3
        self.total_feed_kg += feed * c.volume_m3
        self.sour_days += int(sour)
        self.day += 1
        self._peek_availability = available

        reward = (3.0 * gas_per_m3 - 0.05 * feed
                  - (1.0 if sour else 0.0)
                  - (0.3 if self.VFA > 3.0 else 0.0))
        info = {"gas_m3": gas_m3, "gas_per_m3": gas_per_m3, "feed_kg_m3": feed,
                "requested_feed": requested_feed, "available_feed": available,
                "temperature": temp, "ph": self.ph, "vfa": self.VFA,
                "substrate": self.S, "methanogens": self.M, "sour": bool(sour),
                "mix": mix}
        return self.observation(available), float(reward), info
