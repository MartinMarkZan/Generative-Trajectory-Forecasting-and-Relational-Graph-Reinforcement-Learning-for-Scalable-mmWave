import sys
import os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import yaml
import json
import numpy as np
import matplotlib.pyplot as plt

from src.environment import RISEnvironment
from src.metrics import calculate_metrics
from src.visualization import (
    plot_aggregated_snr_ecdf,
    plot_geometry,
    plot_connectivity_graph,
    plot_coverage_map,
    plot_ris_budget_comparison,
    plot_time_resolved_coverage,
    plot_fairness_comparison
)
from src.utils import load_config


def main(args=None):
    # Load Configuration with CLI overrides
    config = load_config("scripts/config.yaml", args=args)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    plots_folder = os.path.join(config["log_dir"], "plots")    
    os.makedirs(plots_folder, exist_ok=True)
    
    # Load Evaluation JSON
    json_path = os.path.join(config["log_dir"], "eval_results.json")
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Cannot find {json_path}. Please run evaluate.py first.")
        
    with open(json_path, 'r') as f:
        eval_data = json.load(f)
        
    print(f"Loaded evaluation data spanning {len(eval_data['seeds'])} test episodes.")

    # Initialize Environment
    env = RISEnvironment(config)
    
    # Aggregated SNR ECDF
    # This uses ALL seeds from the JSON file
    plot_aggregated_snr_ecdf(env, eval_data, savedir=plots_folder)
    print(f"Saved Aggregated SNR ECDF plot.")

    # Visual Maps for a Single Example Geometry ---
    # Pick the first seed from the evaluation data to visualize
    example_seed = eval_data["seeds"][0]
    print(f"Reconstructing geometry for Example Seed: {example_seed}")
    env.reset(seed=example_seed, max_active_ris=config['max_active_ris'], device=device)
    
    # Geometry Plot
    plot_geometry(env.Nop, env.bs_coords, env.ris_coords, env.ue_coords, savedir=plots_folder)
    print("Saved Geometry Plot.")

    # Tripartite Connectivity Subgraph (Auto-selects adjacent BS pair with highest shared RIS contention)
    if env.Nbs[0] >= 2:
        plot_connectivity_graph('auto', env.bs_coords, env.ris_coords, env.ue_coords, 
                                env.A_BU[0], env.A_BR[0], env.A_RU[0], no=0, savedir=plots_folder)
        print("Saved Tripartite Connectivity Subgraph (Maximum Contention BS Pair).")

    # Coverage Map for the RL Agent
    if "assignments" in eval_data["metrics"]["gnn"] and len(eval_data["metrics"]["gnn"]["assignments"]) > 0:
        # We grab the exact assignment the GNN made for this specific seed (index 0)
        gnn_assignment = np.array(eval_data["metrics"]["gnn"]["assignments"][0])
        
        # Quickly recalculate the coverage mask and serving BS for plotting purposes
        gnn_results = calculate_metrics(env, gnn_assignment)
        
        plot_coverage_map(env, gnn_results, gnn_assignment, savedir=plots_folder, savefile="coverage_map_gnn.pdf")
        print("Saved Coverage Map (RL Agent).")
    else:
        print("Warning: GNN assignments not found in the JSON data. Skipping coverage map.")

    # Time-resolved coverage plot across frames
    plot_time_resolved_coverage(eval_data, H=config.get('H', 5), savedir=plots_folder)
    print("Saved Time-Resolved Coverage plot.")

    # RIS budget sweep plots (if data available)
    budget_json = os.path.join(config["log_dir"], "max_active_ris_comparison.json")
    if os.path.exists(budget_json):
        plot_ris_budget_comparison(budget_json, plots_folder)
        print("Saved RIS Budget Comparison plot.")
        plot_fairness_comparison(budget_json, plots_folder)
        print("Saved User Fairness vs. Budget plot.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Plot RIS Allocator Evaluation Results")
    parser.add_argument("--forecast_mode", type=str, choices=["none", "cv", "rnn", "cvae"], default=None,
                        help="Forecaster mode ('none', 'cv', 'rnn', 'cvae')")
    parser.add_argument("--exp_name", type=str, default=None,
                        help="Experiment name (sets log_dir to runs/<exp_name>)")
    parser.add_argument("--log_dir", type=str, default=None,
                        help="Full path to log directory")
    parser.add_argument("--quick_test", action="store_true", default=False,
                        help="Run fast debugging pass with truncated episodes")
    args = parser.parse_args()
    main(args=args)
