import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from biogas_rl.simulator import ACTIONS, DigesterConfig, DigesterEnv, SOUR_PH
from biogas_rl.agent import QLambdaAgent, discretise, N_STATES
from biogas_rl.baselines import BASELINES, fixed_feeding, threshold_rule, greedy_feeding
from biogas_rl.evaluate import train_agent, run_policy

def obs(**kw):
    base = {"substrate": 4.0, "vfa": 1.0, "methanogens": 0.8, "ph": 7.1,
            "temperature": 28.0, "alkalinity": 3.0, "day": 0, "available_feed": 1.7}
    base.update(kw); return base

class SimulatorTests(unittest.TestCase):
    def test_eight_actions(self): self.assertEqual(len(ACTIONS), 8)
    def test_first_action_is_no_feed(self): self.assertEqual(ACTIONS[0][0], 0.0)
    def test_reset_observation_keys(self):
        o = DigesterEnv(seed=1).reset()
        for k in ["substrate","vfa","methanogens","ph","temperature","available_feed"]:
            self.assertIn(k, o)
    def test_ph_in_range(self):
        env = DigesterEnv(seed=2)
        for _ in range(200):
            o,_,_ = env.step(3); self.assertTrue(5.0 < o["ph"] < 7.6)
    def test_state_variables_nonnegative(self):
        env = DigesterEnv(seed=3)
        for a in [5,5,0,7,4]*40:
            o,_,info = env.step(a)
            self.assertGreaterEqual(o["substrate"],0); self.assertGreaterEqual(o["vfa"],0)
            self.assertGreaterEqual(info["gas_m3"],0)
    def test_methanogens_bounded(self):
        env = DigesterEnv(seed=4)
        for _ in range(365):
            o,_,_ = env.step(5); self.assertTrue(0.2 <= o["methanogens"] <= 1.6)
    def test_feed_capped_by_availability(self):
        env = DigesterEnv(DigesterConfig(feedstock_level=0.01), seed=5)
        _,_,info = env.step(5)
        self.assertLessEqual(info["feed_kg_m3"], info["available_feed"] + 1e-9)
        self.assertLess(info["feed_kg_m3"], 0.2)
    def test_no_feed_no_feed_mass(self):
        env = DigesterEnv(seed=6); env.step(0)
        self.assertEqual(env.total_feed_kg, 0.0)
    def test_total_gas_accumulates(self):
        env = DigesterEnv(seed=7); gases=[]
        for _ in range(60):
            _,_,info = env.step(3); gases.append(info["gas_m3"])
        self.assertAlmostEqual(env.total_gas_m3, sum(gases), places=6)
    def test_determinism_same_seed(self):
        def run():
            env=DigesterEnv(seed=42); return [env.step(3)[2]["gas_m3"] for _ in range(50)]
        self.assertEqual(run(), run())
    def test_different_seeds_differ(self):
        def run(s):
            env=DigesterEnv(seed=s); return [env.step(3)[2]["gas_m3"] for _ in range(50)]
        self.assertNotEqual(run(1), run(2))
    def test_invalid_action_raises(self):
        with self.assertRaises(ValueError): DigesterEnv(seed=1).step(99)
    def test_negative_feed_raises(self):
        with self.assertRaises(ValueError): DigesterEnv(seed=1).step_feed(-1.0)
    def test_unknown_mix_raises(self):
        with self.assertRaises(ValueError): DigesterEnv(seed=1).step_feed(1.0, "plastic")
    def test_warm_beats_cold_gas(self):
        def total(base):
            env=DigesterEnv(DigesterConfig(base_temp_c=base,temp_amplitude_c=0),seed=8)
            for _ in range(180): env.step(2)
            return env.total_gas_m3
        self.assertGreater(total(35), total(16))
    def test_overfeeding_cold_sours(self):
        env=DigesterEnv(DigesterConfig(base_temp_c=17,temp_amplitude_c=0),seed=9)
        for _ in range(180): env.step(5)
        self.assertGreater(env.sour_days, 30)
    def test_moderate_warm_feeding_stays_healthy(self):
        env=DigesterEnv(DigesterConfig(base_temp_c=33,temp_amplitude_c=0),seed=10)
        for _ in range(180): env.step(2)
        self.assertEqual(env.sour_days, 0)
    def test_temp_factor_peaks_at_37(self):
        self.assertGreater(DigesterEnv.temp_factor(37), DigesterEnv.temp_factor(20))
        self.assertAlmostEqual(DigesterEnv.temp_factor(37), 1.0)
    def test_seasonal_temperature_varies(self):
        env=DigesterEnv(DigesterConfig(base_temp_c=27,temp_amplitude_c=7),seed=1)
        temps=[env.temperature(d) for d in range(365)]
        self.assertGreater(max(temps)-min(temps), 12)
    def test_clone_is_independent(self):
        env=DigesterEnv(seed=11); clone=env.clone(); clone.step(5)
        self.assertEqual(env.day, 0); self.assertEqual(clone.day, 1)
    def test_randomised_config_ranges(self):
        rng=np.random.default_rng(0)
        for _ in range(50):
            c=DigesterConfig.randomised(rng)
            self.assertTrue(4<=c.volume_m3<=40); self.assertTrue(24<=c.base_temp_c<=30)
    def test_carbon_rich_adds_alkalinity(self):
        a=DigesterEnv(seed=12); b=DigesterEnv(seed=12)
        a.step(3); b.step(6)  # same 0.9 feed, different mix
        self.assertGreater(b.alk, a.alk)
    def test_sour_flag_matches_ph(self):
        env=DigesterEnv(DigesterConfig(base_temp_c=17,temp_amplitude_c=0),seed=13)
        for _ in range(120):
            _,_,info=env.step(5)
            self.assertEqual(info["sour"], info["ph"] < SOUR_PH)

class AgentTests(unittest.TestCase):
    def test_state_space_size(self): self.assertEqual(N_STATES, 144)
    def test_discretise_in_range(self):
        for t in [10,25,30,40]:
            for v in [0.1,1.0,2.0,6.0]:
                s=discretise(obs(temperature=t,vfa=v))
                self.assertTrue(0<=s<N_STATES)
    def test_discretise_distinguishes_temperature(self):
        self.assertNotEqual(discretise(obs(temperature=18)), discretise(obs(temperature=35)))
    def test_discretise_distinguishes_vfa(self):
        self.assertNotEqual(discretise(obs(vfa=0.2)), discretise(obs(vfa=5.0)))
    def test_q_update_moves_toward_reward(self):
        agent=QLambdaAgent(alpha=0.5,lam=0.0)
        agent.update(0,1,reward=2.0,next_state=0,done=True)
        self.assertAlmostEqual(agent.Q[0,1],1.1)  # prior 0.2 + 0.5*(2.0-0.2)
    def test_traces_decay(self):
        agent=QLambdaAgent(gamma=0.9,lam=0.5)
        agent.update(0,1,0.0,1)
        self.assertAlmostEqual(agent.traces[0,1],0.45)
    def test_traces_cleared_on_done(self):
        agent=QLambdaAgent(); agent.update(0,1,1.0,1,done=True)
        self.assertEqual(float(np.abs(agent.traces).sum()),0.0)
    def test_greedy_action_is_argmax(self):
        agent=QLambdaAgent(); agent.Q[3]=[0,1,5,2,0,0,0,0]
        self.assertEqual(agent.greedy_action(3),2)
    def test_exploration_uses_rng(self):
        agent=QLambdaAgent(epsilon=1.0,seed=3)
        actions={agent.act(0) for _ in range(50)}
        self.assertGreater(len(actions),3)
    def test_no_exploration_is_greedy(self):
        agent=QLambdaAgent(epsilon=0.0); agent.Q[0,4]=9
        self.assertTrue(all(agent.act(0)==4 for _ in range(10)))
    def test_visited_fraction(self):
        agent=QLambdaAgent(); self.assertEqual(agent.visited_fraction(),0.0)
        agent.Q[0,0]=2.0; self.assertAlmostEqual(agent.visited_fraction(),1/N_STATES)

class BaselineTests(unittest.TestCase):
    def test_three_baselines(self): self.assertEqual(len(BASELINES),3)
    def test_fixed_always_same(self):
        self.assertEqual(fixed_feeding(obs(ph=6.0)),(0.9,"balanced"))
        self.assertEqual(fixed_feeding(obs(ph=7.4)),(0.9,"balanced"))
    def test_threshold_stops_when_sour(self):
        self.assertEqual(threshold_rule(obs(ph=6.4))[0],0.0)
        self.assertEqual(threshold_rule(obs(vfa=4.0))[0],0.0)
    def test_threshold_feeds_more_when_warm_and_clean(self):
        warm=threshold_rule(obs(temperature=33,vfa=0.3,ph=7.3))[0]
        cold=threshold_rule(obs(temperature=20,vfa=0.3,ph=7.3))[0]
        self.assertGreater(warm,cold)
    def test_greedy_max_or_nothing(self):
        self.assertEqual(greedy_feeding(obs(ph=7.2,vfa=0.5))[0],1.5)
        self.assertEqual(greedy_feeding(obs(ph=6.6,vfa=0.5))[0],0.0)

class TrainingEvaluationTests(unittest.TestCase):
    def test_short_training_learns_something(self):
        agent,history=train_agent(episodes=60,episode_days=90,seed=5)
        self.assertEqual(len(history["episode_reward"]),60)
        self.assertGreater(agent.visited_fraction(),0.1)
    def test_training_deterministic(self):
        _,h1=train_agent(episodes=30,episode_days=60,seed=5)
        _,h2=train_agent(episodes=30,episode_days=60,seed=5)
        self.assertEqual(h1["episode_reward"],h2["episode_reward"])
    def test_run_policy_summary_shape(self):
        summary,example=run_policy("fixed_feeding",None,n_digesters=4,days=90)
        self.assertIn("gas_m3_per_m3_year",summary)
        self.assertEqual(len(example["ph"]),90)
    def test_run_policy_paired_and_positive_gas(self):
        s,_=run_policy("threshold_rule",None,n_digesters=5,days=180)
        self.assertGreater(s["gas_m3_per_m3_year"]["mean"],0)
        self.assertGreaterEqual(s["sour_days"]["mean"],0)

if __name__=="__main__":
    unittest.main()
