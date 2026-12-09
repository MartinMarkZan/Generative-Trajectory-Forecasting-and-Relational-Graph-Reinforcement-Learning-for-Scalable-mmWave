import sys
import os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import json
import numpy as np

from src.environment import RISEnvironment
from src.models import RISAllocatorGNN
from src.metrics import calculate_metrics, calculate_jains_fairness, calculate_jains_fairness_rate, calculate_p5_snr
from src.baselines import (
    evaluate_baseline_episode,
    evaluate_idealistic_episode,
    evaluate_gnn_episode,
    greedy_assignment_baseline,
    random_assignment_baseline
)
from src.utils import load_config


def run_standard_evaluation(env, model, config, device):
    """Single-budget test evaluated across T_max dynamic frames with holding parameter H, saves eval_results.json."""
    num_test_episodes = config["num_test_episodes"]
    test_seeds = list(range(10_000_000, 10_000_000 + num_test_episodes))
    checkpoint_interval = max(1, num_test_episodes // 10)
    T_max = config['T_max']
    H = config['H']

    results_data = {
        "seeds": test_seeds,
        "metrics": {
            "no_ris":     {"coverage": [], "frame_coverages": [], "p_u": [], "jains_fairness": [], "jains_fairness_rate": [], "p5_snr_db": []},
            "random":     {"coverage": [], "frame_coverages": [], "p_u": [], "jains_fairness": [], "jains_fairness_rate": [], "p5_snr_db": [], "assignments": [], "bs_allocations": []},
            "greedy":     {"coverage": [], "frame_coverages": [], "p_u": [], "jains_fairness": [], "jains_fairness_rate": [], "p5_snr_db": [], "assignments": [], "bs_allocations": []},
            "gnn":        {"coverage": [], "frame_coverages": [], "p_u": [], "jains_fairness": [], "jains_fairness_rate": [], "p5_snr_db": [], "assignments": [], "bs_allocations": []},
            "idealistic": {"coverage": [], "frame_coverages": [], "p_u": [], "jains_fairness": [], "jains_fairness_rate": [], "p5_snr_db": []}
        }
    }

    print(f"--- Running Standard Evaluation ({num_test_episodes} geometries) ---")
    print("!!! Warning: This evaluation uses the 'max_active_ris' budget !!!")

    with torch.inference_mode():
        for i, seed in enumerate(test_seeds):
            if (i + 1) % checkpoint_interval == 0:
                print(f"Processing: {round(((i + 1) / num_test_episodes) * 100)}% "
                      f"({i+1}/{num_test_episodes})", flush=True)
            
            # No RIS Baseline
            env.reset(seed=seed, max_active_ris=config['max_active_ris'], device=device)
            cov, f_covs, pu, _ = evaluate_baseline_episode(env, None, T_max, H, device)
            results_data["metrics"]["no_ris"]["coverage"].append(cov)
            results_data["metrics"]["no_ris"]["frame_coverages"].append(f_covs)
            results_data["metrics"]["no_ris"]["p_u"].append(pu)
            results_data["metrics"]["no_ris"]["jains_fairness"].append(calculate_jains_fairness(pu))
            results_data["metrics"]["no_ris"]["jains_fairness_rate"].append(calculate_jains_fairness_rate(pu, env.sigma_n2))
            results_data["metrics"]["no_ris"]["p5_snr_db"].append(calculate_p5_snr(pu, env.sigma_n2))

            # Random Baseline
            env.reset(seed=seed, max_active_ris=config['max_active_ris'], device=device)
            cov, f_covs, pu, assign = evaluate_baseline_episode(env, random_assignment_baseline, T_max, H, device)
            results_data["metrics"]["random"]["coverage"].append(cov)
            results_data["metrics"]["random"]["frame_coverages"].append(f_covs)
            results_data["metrics"]["random"]["p_u"].append(pu)
            results_data["metrics"]["random"]["jains_fairness"].append(calculate_jains_fairness(pu))
            results_data["metrics"]["random"]["jains_fairness_rate"].append(calculate_jains_fairness_rate(pu, env.sigma_n2))
            results_data["metrics"]["random"]["p5_snr_db"].append(calculate_p5_snr(pu, env.sigma_n2))
            results_data["metrics"]["random"]["assignments"].append(assign.tolist())
            results_data["metrics"]["random"]["bs_allocations"].append([int(np.sum(assign == b)) for b in range(env.Nbs[0])])

            # Greedy Baseline
            env.reset(seed=seed, max_active_ris=config['max_active_ris'], device=device)
            cov, f_covs, pu, assign = evaluate_baseline_episode(env, greedy_assignment_baseline, T_max, H, device)
            results_data["metrics"]["greedy"]["coverage"].append(cov)
            results_data["metrics"]["greedy"]["frame_coverages"].append(f_covs)
            results_data["metrics"]["greedy"]["p_u"].append(pu)
            results_data["metrics"]["greedy"]["jains_fairness"].append(calculate_jains_fairness(pu))
            results_data["metrics"]["greedy"]["jains_fairness_rate"].append(calculate_jains_fairness_rate(pu, env.sigma_n2))
            results_data["metrics"]["greedy"]["p5_snr_db"].append(calculate_p5_snr(pu, env.sigma_n2))
            results_data["metrics"]["greedy"]["assignments"].append(assign.tolist())
            results_data["metrics"]["greedy"]["bs_allocations"].append([int(np.sum(assign == b)) for b in range(env.Nbs[0])])

            # Idealistic Upper Bound
            env.reset(seed=seed, max_active_ris=config['max_active_ris'], device=device)
            cov, f_covs, pu = evaluate_idealistic_episode(env, T_max, device)
            results_data["metrics"]["idealistic"]["coverage"].append(cov)
            results_data["metrics"]["idealistic"]["frame_coverages"].append(f_covs)
            results_data["metrics"]["idealistic"]["p_u"].append(pu)
            results_data["metrics"]["idealistic"]["jains_fairness"].append(calculate_jains_fairness(pu))
            results_data["metrics"]["idealistic"]["jains_fairness_rate"].append(calculate_jains_fairness_rate(pu, env.sigma_n2))
            results_data["metrics"]["idealistic"]["p5_snr_db"].append(calculate_p5_snr(pu, env.sigma_n2))

            # GNN
            state = env.reset(seed=seed, max_active_ris=config['max_active_ris'], device=device)
            cov, f_covs, last_pu, assign = evaluate_gnn_episode(env, model, state, T_max, H, device, beta=config.get('beta', 1.0))
            results_data["metrics"]["gnn"]["coverage"].append(cov)
            results_data["metrics"]["gnn"]["frame_coverages"].append(f_covs)
            results_data["metrics"]["gnn"]["p_u"].append(last_pu)
            results_data["metrics"]["gnn"]["jains_fairness"].append(calculate_jains_fairness(last_pu))
            results_data["metrics"]["gnn"]["jains_fairness_rate"].append(calculate_jains_fairness_rate(last_pu, env.sigma_n2))
            results_data["metrics"]["gnn"]["p5_snr_db"].append(calculate_p5_snr(last_pu, env.sigma_n2))
            results_data["metrics"]["gnn"]["assignments"].append(assign.tolist())
            results_data["metrics"]["gnn"]["bs_allocations"].append([int(np.sum(assign == b)) for b in range(env.Nbs[0])])

    # Compute mean frame coverage trajectories
    for m in results_data["metrics"]:
        if results_data["metrics"][m]["frame_coverages"]:
            results_data["metrics"][m]["mean_frame_coverage"] = np.mean(
                results_data["metrics"][m]["frame_coverages"], axis=0
            ).tolist()

    m = results_data["metrics"]
    print("\n--- FINAL RESULTS ---")
    print(f"No RIS:     {np.mean(m['no_ris']['coverage'])*100:.2f}% (Jain: {np.mean(m['no_ris']['jains_fairness']):.3f}, P5: {np.mean(m['no_ris']['p5_snr_db']):.1f} dB)")
    print(f"Random:     {np.mean(m['random']['coverage'])*100:.2f}% (Jain: {np.mean(m['random']['jains_fairness']):.3f}, P5: {np.mean(m['random']['p5_snr_db']):.1f} dB)")
    print(f"Greedy:     {np.mean(m['greedy']['coverage'])*100:.2f}% (Jain: {np.mean(m['greedy']['jains_fairness']):.3f}, P5: {np.mean(m['greedy']['p5_snr_db']):.1f} dB)")
    print(f"GNN Model:  {np.mean(m['gnn']['coverage'])*100:.2f}% (Jain: {np.mean(m['gnn']['jains_fairness']):.3f}, P5: {np.mean(m['gnn']['p5_snr_db']):.1f} dB)")
    print(f"Idealistic: {np.mean(m['idealistic']['coverage'])*100:.2f}% (Jain: {np.mean(m['idealistic']['jains_fairness']):.3f}, P5: {np.mean(m['idealistic']['p5_snr_db']):.1f} dB)")

    output_file = os.path.join(config["log_dir"], "eval_results.json")
    with open(output_file, 'w') as f:
        json.dump(results_data, f)
    print(f"\nDetailed results saved to {output_file}")


def run_max_active_ris_sweep(env, model, config, device):
    """Sweep over max_active_ris values across T_max dynamic time frames, saves max_active_ris_comparison.json."""
    max_ris_values = config["ris_budget_values"]
    num_episodes = config["num_sweep_episodes"]
    T_max = config['T_max']
    H = config['H']
    all_results = {}

    with torch.inference_mode():
        for max_ris in max_ris_values:
            print(f"Sweep: max_active_ris = {max_ris}...")
            test_seeds = list(range(10_000_000, 10_000_000 + num_episodes))

            budget_data = {
                "no_ris": {"coverage": [], "frame_coverages": [], "jains_fairness": [], "jains_fairness_rate": [], "p5_snr_db": []},
                "random": {"coverage": [], "frame_coverages": [], "jains_fairness": [], "jains_fairness_rate": [], "p5_snr_db": [], "bs_allocations": []},
                "greedy": {"coverage": [], "frame_coverages": [], "jains_fairness": [], "jains_fairness_rate": [], "p5_snr_db": [], "bs_allocations": []},
                "gnn": {"coverage": [], "frame_coverages": [], "jains_fairness": [], "jains_fairness_rate": [], "p5_snr_db": [], "bs_allocations": []},
                "idealistic": {"coverage": [], "frame_coverages": [], "jains_fairness": [], "jains_fairness_rate": [], "p5_snr_db": []}
            }

            for seed in test_seeds:
                # No RIS
                env.reset(seed=seed, max_active_ris=max_ris, device=device)
                cov, f_covs, pu, _ = evaluate_baseline_episode(env, None, T_max, H, device)
                budget_data["no_ris"]["coverage"].append(cov)
                budget_data["no_ris"]["frame_coverages"].append(f_covs)
                budget_data["no_ris"]["jains_fairness"].append(calculate_jains_fairness(pu))
                budget_data["no_ris"]["jains_fairness_rate"].append(calculate_jains_fairness_rate(pu, env.sigma_n2))
                budget_data["no_ris"]["p5_snr_db"].append(calculate_p5_snr(pu, env.sigma_n2))

                # Random
                env.reset(seed=seed, max_active_ris=max_ris, device=device)
                cov, f_covs, pu, assign = evaluate_baseline_episode(env, random_assignment_baseline, T_max, H, device)
                budget_data["random"]["coverage"].append(cov)
                budget_data["random"]["frame_coverages"].append(f_covs)
                budget_data["random"]["jains_fairness"].append(calculate_jains_fairness(pu))
                budget_data["random"]["jains_fairness_rate"].append(calculate_jains_fairness_rate(pu, env.sigma_n2))
                budget_data["random"]["p5_snr_db"].append(calculate_p5_snr(pu, env.sigma_n2))
                budget_data["random"]["bs_allocations"].append([int(np.sum(assign == b)) for b in range(env.Nbs[0])])

                # Greedy
                env.reset(seed=seed, max_active_ris=max_ris, device=device)
                cov, f_covs, pu, assign = evaluate_baseline_episode(env, greedy_assignment_baseline, T_max, H, device)
                budget_data["greedy"]["coverage"].append(cov)
                budget_data["greedy"]["frame_coverages"].append(f_covs)
                budget_data["greedy"]["jains_fairness"].append(calculate_jains_fairness(pu))
                budget_data["greedy"]["jains_fairness_rate"].append(calculate_jains_fairness_rate(pu, env.sigma_n2))
                budget_data["greedy"]["p5_snr_db"].append(calculate_p5_snr(pu, env.sigma_n2))
                budget_data["greedy"]["bs_allocations"].append([int(np.sum(assign == b)) for b in range(env.Nbs[0])])

                # Idealistic
                env.reset(seed=seed, max_active_ris=max_ris, device=device)
                cov, f_covs, pu = evaluate_idealistic_episode(env, T_max, device)
                budget_data["idealistic"]["coverage"].append(cov)
                budget_data["idealistic"]["frame_coverages"].append(f_covs)
                budget_data["idealistic"]["jains_fairness"].append(calculate_jains_fairness(pu))
                budget_data["idealistic"]["jains_fairness_rate"].append(calculate_jains_fairness_rate(pu, env.sigma_n2))
                budget_data["idealistic"]["p5_snr_db"].append(calculate_p5_snr(pu, env.sigma_n2))

                # GNN
                state = env.reset(seed=seed, max_active_ris=max_ris, device=device)
                cov, f_covs, pu, assign = evaluate_gnn_episode(env, model, state, T_max, H, device, beta=config.get('beta', 1.0))
                budget_data["gnn"]["coverage"].append(cov)
                budget_data["gnn"]["frame_coverages"].append(f_covs)
                budget_data["gnn"]["jains_fairness"].append(calculate_jains_fairness(pu))
                budget_data["gnn"]["jains_fairness_rate"].append(calculate_jains_fairness_rate(pu, env.sigma_n2))
                budget_data["gnn"]["p5_snr_db"].append(calculate_p5_snr(pu, env.sigma_n2))
                budget_data["gnn"]["bs_allocations"].append([int(np.sum(assign == b)) for b in range(env.Nbs[0])])

            summary_b = {"max_active_ris": max_ris}
            for m in ["no_ris", "random", "greedy", "gnn", "idealistic"]:
                c_list = budget_data[m]["coverage"]
                n_s = len(c_list)
                summary_b[m] = {
                    "coverage": c_list,
                    "mean": float(np.mean(c_list)),
                    "std": float(np.std(c_list)),
                    "ci_95": float(1.96 * np.std(c_list) / np.sqrt(n_s)) if n_s > 1 else 0.0,
                    "mean_frame_coverage": np.mean(budget_data[m]["frame_coverages"], axis=0).tolist(),
                    "jains_fairness_mean": float(np.mean(budget_data[m]["jains_fairness"])),
                    "jains_fairness_rate_mean": float(np.mean(budget_data[m]["jains_fairness_rate"])),
                    "p5_snr_db_mean": float(np.mean(budget_data[m]["p5_snr_db"]))
                }
                if "bs_allocations" in budget_data[m] and budget_data[m]["bs_allocations"]:
                    summary_b[m]["bs_allocations_mean"] = np.mean(budget_data[m]["bs_allocations"], axis=0).tolist()

            all_results[str(max_ris)] = summary_b

    out_file = os.path.join(config["log_dir"], "max_active_ris_comparison.json")
    with open(out_file, 'w') as f:
        json.dump(all_results, f)
    print(f"\nSweep results saved to {out_file}")


def evaluate(args=None):
    # Load Config with optional CLI overrides
    config = load_config("scripts/config.yaml", args=args)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Evaluating on device: {device} (log_dir: {config['log_dir']})")

    run_standard = config["run_standard_test"]
    run_sweep = config["run_ris_budget_sweep"]

    if not run_standard and not run_sweep:
        print("No tests enabled. Exiting.")
        return

    # Setup environment and load model once
    env = RISEnvironment(config)
    model = RISAllocatorGNN(hidden_dim=config["hidden_dim"],
                            use_attention=config["use_attention"]).to(device)
    model_path = os.path.join(config["log_dir"], "best_model.pth")
    if not os.path.exists(model_path):
        print(f"Warning: Model not found at {model_path}. Exiting.")
        return
    else:
        model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    if run_standard:
        run_standard_evaluation(env, model, config, device)
    if run_sweep:
        run_max_active_ris_sweep(env, model, config, device)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate Trained RIS Allocator GNN")
    parser.add_argument("--forecast_mode", type=str, choices=["none", "cv", "rnn", "cvae"], default=None,
                        help="Forecaster mode ('none', 'cv', 'rnn', 'cvae')")
    parser.add_argument("--exp_name", type=str, default=None,
                        help="Experiment name (sets log_dir to runs/<exp_name>)")
    parser.add_argument("--log_dir", type=str, default=None,
                        help="Full path to log directory")
    parser.add_argument("--quick_test", action="store_true", default=False,
                        help="Run fast debugging pass with truncated episodes")
    args = parser.parse_args()
    evaluate(args=args)
