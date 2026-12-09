import os
import json
import argparse
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

# -----------------------------------------------------------------------------
# IEEE Transactions Publication Styling (No Titles, Professional Typography)
# -----------------------------------------------------------------------------
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42

plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 10,
    'axes.labelsize': 10.5,
    'axes.titlesize': 10.5,
    'xtick.labelsize': 9.0,
    'ytick.labelsize': 9.0,
    'legend.fontsize': 8.5,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'text.usetex': False,
    'mathtext.fontset': 'cm',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

parser = argparse.ArgumentParser(description="Generate WONS 2027 publication figures (Figs. 1-3).")
parser.add_argument("--runs_dir", type=str, default="runs", help="Directory containing <mode>_v{1,2,3}/max_active_ris_comparison.json.")
parser.add_argument("--out_dir", type=str, default="paper_plots", help="Output directory for generated PDF/PNG figures.")
args = parser.parse_args()

RUNS_DIR = args.runs_dir
OUT_DIR = args.out_dir
os.makedirs(OUT_DIR, exist_ok=True)

# -----------------------------------------------------------------------------
# 1. Load Data
# -----------------------------------------------------------------------------
modes = ["none", "cv", "rnn", "cvae"]
budget_data = {m: [] for m in modes}

for mode in modes:
    for v in [1, 2, 3]:
        p_b = os.path.join(RUNS_DIR, f"{mode}_v{v}", "max_active_ris_comparison.json")
        if os.path.exists(p_b):
            with open(p_b, 'r') as f:
                budget_data[mode].append(json.load(f))

missing_modes = [m for m in modes if not budget_data[m]]
if missing_modes:
    raise FileNotFoundError(
        f"Missing max_active_ris_comparison.json under '{RUNS_DIR}' for modes: {missing_modes}. "
        f"Expected files like '{os.path.join(RUNS_DIR, 'none_v1', 'max_active_ris_comparison.json')}'."
    )

budgets = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
ref_b = budget_data["none"][0]

baselines = {
    "no_ris": [ref_b[str(b)]["no_ris"]["mean"] * 100 for b in budgets],
    "random": [ref_b[str(b)]["random"]["mean"] * 100 for b in budgets],
    "greedy": [ref_b[str(b)]["greedy"]["mean"] * 100 for b in budgets],
    "idealistic": [ref_b[str(b)]["idealistic"]["mean"] * 100 for b in budgets],
}

gnn_budget = {}
for mode in modes:
    means_seeds = []
    for d in budget_data[mode]:
        row = [d[str(b)]["gnn"]["mean"] * 100 for b in budgets]
        means_seeds.append(row)
    arr = np.array(means_seeds)
    gnn_budget[mode] = {
        "mean": np.mean(arr, axis=0),
        "std": np.std(arr, axis=0)
    }

# Common figure dimensions for all 3 publication plots
FIG_SIZE = (5.6, 3.8)

# -----------------------------------------------------------------------------
# FIGURE 1: Coverage Scalability vs. Active RIS Budget (NO TITLE)
# -----------------------------------------------------------------------------
print("Generating Figure 1: Coverage vs Budget (No Title)...")
fig, ax = plt.subplots(figsize=FIG_SIZE)

ax.plot(budgets, baselines["no_ris"], color="#7f7f7f", linestyle=":", linewidth=1.4, label="No RIS (Direct Path)")
ax.plot(budgets, baselines["random"], color="#8c564b", linestyle="-.", linewidth=1.4, label="Random Assignment")
ax.plot(budgets, baselines["greedy"], color="#d62728", linestyle="--", marker="v", markersize=5, linewidth=1.8, label="Iterative Greedy Baseline")
ax.plot(budgets, baselines["idealistic"], color="#2ca02c", linestyle="--", linewidth=1.2, alpha=0.7, label="Idealistic Upper Bound")

ax.plot(budgets, gnn_budget["none"]["mean"], color="#9467bd", linestyle="-", marker="s", markersize=5, linewidth=1.8, label="GNN (No Forecasting)")
ax.fill_between(budgets, gnn_budget["none"]["mean"] - gnn_budget["none"]["std"], gnn_budget["none"]["mean"] + gnn_budget["none"]["std"], color="#9467bd", alpha=0.15)

ax.plot(budgets, gnn_budget["cv"]["mean"], color="#17becf", linestyle="-", marker="^", markersize=5, linewidth=1.8, label="GNN (CV Kinematic)")
ax.fill_between(budgets, gnn_budget["cv"]["mean"] - gnn_budget["cv"]["std"], gnn_budget["cv"]["mean"] + gnn_budget["cv"]["std"], color="#17becf", alpha=0.15)

ax.plot(budgets, gnn_budget["rnn"]["mean"], color="#1f77b4", linestyle="-", marker="o", markersize=5.5, linewidth=2.2, label="GNN (RNN Trajectory)")
ax.fill_between(budgets, gnn_budget["rnn"]["mean"] - gnn_budget["rnn"]["std"], gnn_budget["rnn"]["mean"] + gnn_budget["rnn"]["std"], color="#1f77b4", alpha=0.2)

ax.plot(budgets, gnn_budget["cvae"]["mean"], color="#ff7f0e", linestyle="-", marker="d", markersize=5, linewidth=1.8, label="GNN (CVAE Probabilistic)")
ax.fill_between(budgets, gnn_budget["cvae"]["mean"] - gnn_budget["cvae"]["std"], gnn_budget["cvae"]["mean"] + gnn_budget["cvae"]["std"], color="#ff7f0e", alpha=0.15)

ax.set_xlabel("Maximum Active RIS Budget ($K$)")
ax.set_ylabel("Global Coverage Probability (%)")
ax.set_xticks(budgets)
ax.set_xlim(8, 102)
ax.set_ylim(32, 83)
ax.grid(True, linestyle="--", alpha=0.4)
ax.legend(loc="lower right", framealpha=0.92, edgecolor="#cccccc")

plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "fig1_coverage_vs_budget.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(OUT_DIR, "fig1_coverage_vs_budget.png"), bbox_inches="tight")
plt.close(fig)

# -----------------------------------------------------------------------------
# FIGURE 2: Multi-Window Temporal Horizon (Sawtooth Dynamics, NO TITLE)
# -----------------------------------------------------------------------------
print("Generating Figure 2: Multi-Window Sawtooth Dynamics (No Title)...")
fig, ax = plt.subplots(figsize=FIG_SIZE)

t_full = np.arange(40)
full_trajectories = {}
for mode in modes:
    trajs = []
    for d in budget_data[mode]:
        if "30" in d and "gnn" in d["30"] and "mean_frame_coverage" in d["30"]["gnn"]:
            trajs.append(np.array(d["30"]["gnn"]["mean_frame_coverage"]) * 100.0)
    arr = np.array(trajs)
    full_trajectories[mode] = np.mean(arr, axis=0)

ax.plot(t_full, full_trajectories["none"], color="#9467bd", linestyle="-", linewidth=1.6, label="No Forecasting")
ax.plot(t_full, full_trajectories["cv"], color="#17becf", linestyle="-", linewidth=1.6, label="CV Kinematic")
ax.plot(t_full, full_trajectories["rnn"], color="#1f77b4", linestyle="-", linewidth=2.0, label="RNN Trajectory")
ax.plot(t_full, full_trajectories["cvae"], color="#ff7f0e", linestyle="-", linewidth=1.8, label="CVAE Probabilistic")

for ep in [0, 10, 20, 30]:
    ax.axvline(x=ep, color="black", linestyle=":", alpha=0.5, linewidth=1.1)
    if ep > 0:
        ax.text(ep + 0.3, 66.2, f"Epoch $t={ep}$ s", fontsize=7.5, color="dimgray")

ax.set_xlabel("Simulation Frame $t$ (seconds)")
ax.set_ylabel("Coverage Probability (%)")
ax.set_xticks(np.arange(0, 41, 5))
ax.set_xlim(0, 39)
ax.set_ylim(62.5, 66.8)
ax.grid(True, linestyle="--", alpha=0.4)
ax.legend(loc="lower left", framealpha=0.92, edgecolor="#cccccc")

plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "fig2_multi_window_sawtooth.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(OUT_DIR, "fig2_multi_window_sawtooth.png"), bbox_inches="tight")
plt.close(fig)

# -----------------------------------------------------------------------------
# FIGURE 3: Trajectory Prediction Error across All Maneuvers (NO TITLE)
# -----------------------------------------------------------------------------
print("Generating Figure 3: Maneuvers Trajectory Error Breakdown (No Title)...")
fig, ax = plt.subplots(figsize=FIG_SIZE)

maneuvers = ["Straight\nCruising", "90° Turn", "U-Turn", "Full Fleet\nAverage"]

# Data from empirical evaluation over H=10s:
ade_cv = [35.6, 42.3, 44.8, 39.3]
ade_rnn = [34.3, 31.9, 29.5, 32.9]
ade_cvae = [61.6, 55.5, 49.3, 58.0]

x = np.arange(len(maneuvers))
width = 0.25

rects1 = ax.bar(x - width, ade_cv, width, label="CV", color="#17becf", edgecolor="black", linewidth=0.8, alpha=0.85)
rects2 = ax.bar(x, ade_rnn, width, label="RNN", color="#1f77b4", edgecolor="black", linewidth=0.8, alpha=0.85)
rects3 = ax.bar(x + width, ade_cvae, width, label="CVAE", color="#ff7f0e", edgecolor="black", linewidth=0.8, alpha=0.85)

ax.set_ylabel("Displacement Error (meters)")
ax.set_xticks(x)
ax.set_xticklabels(maneuvers)
ax.set_ylim(0, 72)
ax.grid(True, linestyle="--", alpha=0.4, axis="y")
ax.legend(loc="upper right", framealpha=0.92, edgecolor="#cccccc")

# Annotate the turn reduction for RNN
ax.annotate("-24.6%",
            xy=(1, 31.9), xytext=(0.88, 36.5),
            fontsize=7.8, color="#1f77b4", fontweight="bold")

ax.annotate("-34.2%",
            xy=(2, 29.5), xytext=(1.88, 34.5),
            fontsize=7.8, color="#1f77b4", fontweight="bold")

plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "fig3_kinematics_error.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(OUT_DIR, "fig3_kinematics_error.png"), bbox_inches="tight")
plt.close(fig)

print("All 3 figures successfully regenerated in ./paper_plots/ with identical dimensions and unified styling!")
