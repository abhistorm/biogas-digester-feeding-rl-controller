"""Command line: train briefly and compare policies on held-out digesters."""
import argparse, json
from .evaluate import train_agent, run_policy

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=1500)
    parser.add_argument("--digesters", type=int, default=40)
    args = parser.parse_args(argv)
    agent, _ = train_agent(episodes=args.episodes)
    results = {}
    for name in ["rl_sarsa_lambda", "fixed_feeding", "threshold_rule", "greedy_feeding"]:
        summary, _ = run_policy(name, agent, n_digesters=args.digesters)
        results[name] = {k: round(v["mean"], 3) for k, v in summary.items()}
    print(json.dumps(results, indent=2))
    return results

if __name__ == "__main__":
    main()
