# Biogas Digester Feeding RL Controller

A reinforcement-learning controller that decides **how much feedstock to add to a household/community anaerobic biogas digester each day, and in what mix**, trained and evaluated entirely inside a physics-lite simulator built from scratch in NumPy.

> **Synthetic simulation disclaimer:** every number in this repository comes from the simplified simulator in `biogas_rl/simulator.py`. No real digester data was used, the model is not calibrated against any plant, and nothing here is feeding advice for a real digester. The point is controller research: can a tabular RL agent learn seasonal, stability-aware feeding from delayed rewards?

## The problem

Anaerobic digestion is a slow, easily-upset biological process. Feed too little and you waste gas potential; feed too much, especially in cold weather when methanogens slow down, and volatile fatty acids (VFA) accumulate, pH falls, methanogens are inhibited, and the digester "sours" — gas production collapses and recovery takes weeks. The right ration depends on temperature season, current VFA/pH, how much undegraded substrate is already banked in the tank, and how much feedstock is actually available that day. Rewards are delayed: today's feed becomes gas over the following days and weeks.

## Simulator dynamics

Daily time step, state per m³ of digester volume (`biogas_rl/simulator.py`):

- **Substrate S** (kg volatile solids/m³): increases with feeding, decreases by hydrolysis and effluent washout.
- **VFA** (g/L): produced by hydrolysis of substrate, consumed by methanogenesis, washed out with effluent.
- **Methanogen index M** ∈ [0.2, 1.6]: grows with VFA consumption, decays slowly, extra loss on sour days.
- **Alkalinity buffer**: raised by feeding (more by carbon-rich mix), relaxes toward the digester's baseline.
- **pH** = 7.55 − 2.0 · VFA / (VFA + alkalinity). A day with pH < 6.5 counts as a **sour day**.
- **Temperature**: seasonal sinusoid (randomised base 24–30 °C, amplitude 4–9 °C, random phase) plus daily noise. Microbial rate factor is a Gaussian around the mesophilic optimum of 37 °C, so winter digestion is much slower.
- **Hydrolysis**: rate ∝ f(T) · S, slower for carbon-rich mix. **Methanogenesis**: Monod kinetics in VFA, scaled by M, f(T), and a sigmoid pH-inhibition term. Biogas = 0.55 m³ per kg VFA consumed (×0.94 for carbon-rich mix).
- **Feedstock availability**: seasonal + lognormal noise; delivered feed is capped by what is available that day.
- **Randomised digesters**: volume 4–40 m³, alkalinity, hydrolysis/methanogenesis rates, feedstock level and start season all vary per digester, so the controller cannot memorise one plant.

**Actions (8):** feed 0 / 0.3 / 0.6 / 0.9 / 1.2 / 1.5 kg VS/m³/day of balanced mix, or 0.9 / 1.3 kg VS/m³/day of carbon-rich mix (slower hydrolysis, more alkalinity, slightly lower gas yield).

**Reward:** `3.0 · gas_per_m3 − 0.05 · feed − 1.0 · (sour day) − 0.3 · (VFA > 3 g/L)`.

## Method

Tabular **SARSA(λ)** with replacing eligibility traces, implemented from scratch in NumPy (`biogas_rl/agent.py`; no RL libraries). On-policy SARSA(λ) was markedly more stable than off-policy Q(λ) in this delayed-reward problem during development.

- **State (144):** discretised temperature (4 bins) × VFA (4) × pH (3) × substrate (3) — only quantities measurable on a real plant; the latent methanogen population is deliberately excluded.
- α decays 0.12 → 0.03, γ = 0.98, λ = 0.8, ε decays 0.30 → 0.01.
- **Training:** 6,000 episodes × 270 days on randomised digesters with wide-ranging initial conditions (domain randomisation), 66.0% of states visited.
- **Evaluation:** 80 held-out randomised digesters × 365 days. Every policy faces the identical digester set and identical weather/feedstock random streams, so comparisons are paired.

**Baselines** (`biogas_rl/baselines.py`): fixed feeding (0.9 kg VS/m³/day every day), a hand-written threshold rule (pH/VFA/temperature operator logic), and greedy feeding (maximum 1.5 kg whenever pH ≥ 6.8 and VFA < 2, else nothing).

## Results (held-out, synthetic)

Mean over 80 held-out digesters × 365 days, from `results.json`:

| Policy | Biogas (m³/m³/yr) | Sour days/yr | Feed used (kg VS/m³/yr) | Biogas per kg feed (m³/kg) | Mean pH | pH std | Mean VFA (g/L) |
|---|---|---|---|---|---|---|---|
| **RL SARSA(λ)** | **159.5** ± 23.6 | **0.0** | 422.1 | 0.376 | 7.289 | 0.129 | 0.877 |
| Fixed feeding | 116.0 ± 15.1 | 0.9 | 326.1 | 0.356 | 7.275 | 0.184 | 1.023 |
| Threshold rule | 121.9 ± 20.4 | 0.0 | 313.4 | **0.386** | 7.334 | **0.115** | 0.669 |
| Greedy feeding | **171.4** ± 24.8 | 0.0 | 458.0 | 0.373 | 7.262 | 0.154 | 1.003 |

**Honest reading:** the RL controller produces **37% more biogas than fixed feeding** (159.5 vs 116.0 m³/m³/yr) and **31% more than the threshold rule**, with zero sour days — but it does **not** win outright. **Greedy feeding produces the most gas of all (171.4)**, by banking substrate aggressively whenever the digester looks healthy, and the **threshold rule is the most feed-efficient (0.386 m³/kg) and the most pH-stable**. RL sits in between: near-greedy gas at slightly better feed efficiency than greedy (0.376 vs 0.373 m³/kg) using 8% less feed, and far more gas than the cautious rule. Where feedstock is scarce, the threshold rule's efficiency wins; where gas output is the goal and feed is plentiful, greedy is hard to beat in this simulator. Closing the remaining gap to greedy (finer state bins, function approximation, longer training) is the obvious next step.

![Example held-out digester trajectories](docs/images/trajectories.png)

![Held-out baseline comparison](docs/images/comparison.png)

![SARSA(lambda) training curves](docs/images/training.png)

## How to run

```bash
pip install -r requirements.txt          # numpy + matplotlib only
python scripts/run_experiment.py         # full run (~2 min): results.json + 3 figures
python -m biogas_rl.cli --episodes 1500  # quicker train + compare, JSON to stdout
python -m unittest discover -s tests     # 43 tests
```

## Project layout

```
biogas_rl/
  simulator.py   physics-lite digester environment (reset/step API)
  agent.py       SARSA(lambda) with replacing traces + state discretisation
  baselines.py   fixed / threshold-rule / greedy feeding policies
  evaluate.py    training loop + paired held-out evaluation
  cli.py         command-line train-and-compare
scripts/run_experiment.py   full experiment: results.json + docs/images/*.png
tests/test_biogas_rl.py     43 tests (invariants, agent updates, determinism, baselines)
results.json                exact metrics behind the table above
```

## Limitations

- The simulator is a deliberately simplified, **uncalibrated synthetic model**: no ADM1 kinetics, no ammonia inhibition, no mixing/heating control, no gas storage or demand side, and pH is a two-parameter function of VFA and alkalinity.
- Tabular state bins are coarse (144 states, 66% visited); unvisited states fall back to a weak feeding prior.
- Feedstock is treated as a single VS stream with two mixes; real feedstocks vary in biodegradability and C:N ratio far more.
- Results say something about the controller in this simulator, not about any real digester. Do not use for real feeding decisions.

## License

MIT — see [LICENSE](LICENSE).
