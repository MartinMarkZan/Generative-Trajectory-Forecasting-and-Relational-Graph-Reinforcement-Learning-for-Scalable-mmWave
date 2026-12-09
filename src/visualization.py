import os
import json
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import csr_matrix
from typing import Dict, Any, List

# ---------------------------------------------------------
# IEEE Publication-Quality Styling
# ---------------------------------------------------------
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 11,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 8.5,
    'figure.titlesize': 12
})
# ---------------------------------------------------------

def plot_geometry(Nop: int, bs_coords: List[np.ndarray], ris_coords: np.ndarray, ue_coords: List[np.ndarray], savedir: str = None) -> None:
    """
    Plots the overall network geometry including Base Stations, RISs, and UEs.
    """
    plt.figure(figsize=(6, 6))
    plt.title("Network Geometry")
    plt.xlabel("x [m]")
    plt.ylabel("y [m]")
    plt.grid(True, alpha=0.3)

    # --- Base Stations ---
    for no in range(Nop):
        pts = bs_coords[no]
        plt.scatter(pts[:, 0], pts[:, 1], marker="^", s=100, edgecolor="black", linewidth=1, label=f"BS (Operator {no+1})")

    # --- RIS ---
    if len(ris_coords) > 0:
        plt.scatter(ris_coords[:, 0], ris_coords[:, 1], marker="s", s=40, edgecolor="black", linewidth=0.8, label="RIS")

    # --- UEs ---
    for no in range(Nop):
        ue_all = ue_coords[no]
        if len(ue_all) > 0:
            plt.scatter(ue_all[:, 0], ue_all[:, 1], marker="o", s=15, alpha=0.6, label=f"UE (Operator {no+1})")

    plt.legend(loc='best', framealpha=0.85)
    
    if savedir:
        plt.savefig(os.path.join(savedir, "network_geometry.pdf"), dpi=300, bbox_inches='tight')
    plt.close()


def plot_connectivity_graph(bs_indices, bs_coords: List[np.ndarray], ris_coords: np.ndarray, ue_coords: List[np.ndarray], 
                            A_BU: csr_matrix, A_BR: csr_matrix, A_RU: csr_matrix, no: int = 0, savedir: str = None,
                            show_links: bool = False) -> None:
    """
    Plots the tripartite physical connectivity subgraph for 2 Base Stations,
    showing mutual contention and coverage pathways using intuitive color mixing:
      - BS 0: Blue (#1f77b4)
      - BS 1: Red (#d62728)
      - Shared: Purple (#7b1fa2)
        - Shared RISs: Visible (LOS) to both BSs.
        - Shared UEs: Visible (LOS) to at least 1 of the shared RISs.
    Unconnected nodes outside the 2 BSs' coverage domains are omitted.
    Links are omitted by default to avoid visual clutter and highlight spatial clustering.
    If bs_indices is 'auto' or None, automatically selects the 2 adjacent BSs with maximum shared RIS contention.
    """
    all_bs = bs_coords[no]
    ue_all = ue_coords[no]
    Nbs = len(all_bs)

    if bs_indices is None or bs_indices == 'auto':
        # Automatically select the pair of Base Stations with maximum shared RISs (richest mutual contention)
        best_pair = (0, 1)
        max_shared = -1
        for i in range(Nbs):
            for j in range(i + 1, Nbs):
                s = len(set(A_BR[:, i].nonzero()[0]) & set(A_BR[:, j].nonzero()[0]))
                if s > max_shared:
                    max_shared = s
                    best_pair = (i, j)
        b0, b1 = best_pair
    elif isinstance(bs_indices, int):
        bs_indices = [bs_indices, (bs_indices + 1) % Nbs]
        b0, b1 = bs_indices[0], bs_indices[1]
    else:
        b0, b1 = bs_indices[0], bs_indices[1]

    # Color palette
    C_BS0 = '#1f77b4'    # Blue
    C_BS1 = '#d62728'    # Red
    C_MIX = '#7b1fa2'    # Purple (Blue + Red mixed)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_title("Tripartite Physical Connectivity Subgraph")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.grid(True, alpha=0.25, linestyle='--')
    ax.set_xlim(-20, 1050)
    ax.set_ylim(-20, 1050)
    ax.set_aspect('equal', 'box')

    # Identify connected RISs (A_BR shape is Nris, Nbs)
    ris_b0 = set(A_BR[:, b0].nonzero()[0])
    ris_b1 = set(A_BR[:, b1].nonzero()[0])
    ris_both = ris_b0 & ris_b1
    ris_only0 = ris_b0 - ris_both
    ris_only1 = ris_b1 - ris_both
    all_rel_ris = ris_b0 | ris_b1

    # UE sets: purely indirect RIS connections
    ue_via_b0_ris = set()
    for r in ris_b0:
        ue_via_b0_ris.update(A_RU[:, r].nonzero()[0])

    ue_via_b1_ris = set()
    for r in ris_b1:
        ue_via_b1_ris.update(A_RU[:, r].nonzero()[0])

    ue_shared = ue_via_b0_ris & ue_via_b1_ris
    ue_only0 = ue_via_b0_ris - ue_shared
    ue_only1 = ue_via_b1_ris - ue_shared

    # Optional: Draw links if explicitly requested
    if show_links:
        for r in all_rel_ris:
            r_pt = ris_coords[r]
            ues = A_RU[:, r].nonzero()[0]
            for u in ues:
                u_pt = ue_all[u]
                ax.plot([r_pt[0], u_pt[0]], [r_pt[1], u_pt[1]], color='goldenrod', alpha=0.08, linewidth=0.5, zorder=1)
        for r in ris_b0:
            ax.plot([all_bs[b0, 0], ris_coords[r, 0]], [all_bs[b0, 1], ris_coords[r, 1]], color=C_BS0, alpha=0.65, linewidth=1.3, zorder=2)
        for r in ris_b1:
            ax.plot([all_bs[b1, 0], ris_coords[r, 0]], [all_bs[b1, 1], ris_coords[r, 1]], color=C_BS1, alpha=0.65, linewidth=1.3, zorder=2)

    # 1. Plot UEs (Circles)
    if ue_only0:
        ax.scatter(ue_all[list(ue_only0), 0], ue_all[list(ue_only0), 1], marker='o', s=20, color=C_BS0, alpha=0.55, zorder=3)
    if ue_only1:
        ax.scatter(ue_all[list(ue_only1), 0], ue_all[list(ue_only1), 1], marker='o', s=20, color=C_BS1, alpha=0.55, zorder=3)
    if ue_shared:
        ax.scatter(ue_all[list(ue_shared), 0], ue_all[list(ue_shared), 1], marker='o', s=25, color=C_MIX, alpha=0.65, zorder=4)

    # 2. Plot RISs (Squares)
    if ris_only0:
        ax.scatter(ris_coords[list(ris_only0), 0], ris_coords[list(ris_only0), 1], marker='s', s=55, color=C_BS0, edgecolor='black', linewidth=0.8, zorder=5)
    if ris_only1:
        ax.scatter(ris_coords[list(ris_only1), 0], ris_coords[list(ris_only1), 1], marker='s', s=55, color=C_BS1, edgecolor='black', linewidth=0.8, zorder=5)
    if ris_both:
        ax.scatter(ris_coords[list(ris_both), 0], ris_coords[list(ris_both), 1], marker='s', s=70, color=C_MIX, edgecolor='black', linewidth=1.5, zorder=6)

    # 3. Plot Base Stations (Triangles)
    ax.scatter(all_bs[b0, 0], all_bs[b0, 1], marker='^', s=200, color=C_BS0, edgecolor='black', linewidth=1.5, zorder=7)
    ax.scatter(all_bs[b1, 0], all_bs[b1, 1], marker='^', s=200, color=C_BS1, edgecolor='black', linewidth=1.5, zorder=7)

    if savedir:
        plt.savefig(os.path.join(savedir, "connectivity_subgraph.pdf"), dpi=300, bbox_inches='tight')
    plt.close()


def plot_coverage_map(env, results, assignment, savedir: str = None, savefile: str = "coverage_map_gnn.pdf") -> None:
    """
    Plots the spatial deployment color-coded by cell association and coverage.
    """
    plt.figure(figsize=(6, 6))
    plt.title("Coverage Map (RL Agent)")
    plt.xlabel("x [m]")
    plt.ylabel("y [m]")
    plt.grid(True, alpha=0.3)

    no = 0 
    bs_pts = env.bs_coords[no]
    ris_pts = env.ris_coords
    ue_pts = env.ue_coords[no]
    
    serving_bs = results['serving_bs']
    covered_mask = results['covered_mask']

    colors = plt.get_cmap('tab10', len(bs_pts))

    # Plot Base Stations
    for b in range(len(bs_pts)):
        plt.scatter(bs_pts[b, 0], bs_pts[b, 1], marker="^", s=100, color=colors(b), edgecolor="black", zorder=3, label=f"BS {b}" if b < 4 else "")

    # Plot RISs (Assigned color-coded, Unassigned Grey)
    for r in range(len(ris_pts)):
        b = assignment[r]
        if b != -1:
            plt.scatter(ris_pts[r, 0], ris_pts[r, 1], marker="s", s=50, color=colors(b), edgecolor="black", zorder=2)
        else:
            plt.scatter(ris_pts[r, 0], ris_pts[r, 1], marker="s", s=30, color="grey", alpha=0.3, zorder=1)

    # Plot UEs (Covered color-coded, Outage Grey)
    for u in range(len(ue_pts)):
        if covered_mask[u]:
            plt.scatter(ue_pts[u, 0], ue_pts[u, 1], marker="o", s=15, color=colors(serving_bs[u]), zorder=2)
        else:
            plt.scatter(ue_pts[u, 0], ue_pts[u, 1], marker="o", s=10, color="grey", alpha=0.3, zorder=1)
  
    if savedir:
        if not savefile.endswith('.pdf'):
            savefile = os.path.splitext(savefile)[0] + '.pdf'
        plt.savefig(os.path.join(savedir, savefile), dpi=300, bbox_inches='tight')
    plt.close()


def plot_aggregated_snr_ecdf(env, eval_data: Dict[str, Any], savedir: str = None) -> None:
    """
    Plots the Empirical Cumulative Distribution Function of user SNRs across methods.
    """
    plt.figure(figsize=(5, 4))
    
    methods = ["no_ris", "random", "greedy", "gnn", "idealistic"]
    labels  = ["No RIS", "Random", "Greedy", "GNN", "Idealistic"]
    line_colors = ["gray", "blue", "orange", "red", "green"]
    linestyles = ["-", "--", "-.", "-", ":"]

    for method, label, color, lstyle in zip(methods, labels, line_colors, linestyles):
        # Flatten all users' received powers (P_u) across all validation seeds
        if method in eval_data["metrics"] and "p_u" in eval_data["metrics"][method] and len(eval_data["metrics"][method]["p_u"]) > 0:
            all_pu_linear = np.concatenate(eval_data["metrics"][method]["p_u"])
            
            # Calculate SNR in dB
            all_snr_db = 10 * np.log10(all_pu_linear / env.sigma_n2)
            
            # Sort for ECDF
            sorted_snr = np.sort(all_snr_db)
            yvals = np.arange(1, len(sorted_snr) + 1) / len(sorted_snr)
            
            plt.plot(sorted_snr, yvals, label=label, color=color, linestyle=lstyle, linewidth=1.5)

    # Plot Target SNR Threshold Line
    target_snr_db = env.config['SNR_threshold_db']
    plt.axvline(x=target_snr_db, color='black', linestyle='--', linewidth=1, alpha=0.5, label="Target SNR")

    plt.xlabel("User SNR (dB)")
    plt.ylabel("CDF")
    plt.title("Empirical CDF of User SNR")
    plt.legend(loc='lower right', framealpha=0.9)
    plt.grid(True, alpha=0.3)
    plt.xlim(target_snr_db - 15, target_snr_db + 25) # Keep the interesting bounds in focus

    if savedir:
        plt.savefig(os.path.join(savedir, "aggregated_snr_ecdf.pdf"), dpi=300, bbox_inches='tight')
    plt.close()


def plot_ris_budget_comparison(json_path: str, savedir: str = None) -> None:
    """
    Plots the global coverage probability as a function of the active RIS budget K.
    """
    if not os.path.exists(json_path):
        return

    with open(json_path, 'r') as f:
        data = json.load(f)

    budgets = sorted(data.keys(), key=int)

    methods = ["no_ris", "random", "greedy", "gnn", "idealistic"]
    labels  = ["No RIS", "Random", "Greedy", "GNN", "Idealistic"]
    colors  = ["gray", "blue", "orange", "red", "green"]
    markers = ["o", "s", "D", "^", "*"]

    plt.figure(figsize=(5, 4))
    
    for method, label, color, marker in zip(methods, labels, colors, markers):
        if method in data[budgets[0]]:
            means = []
            for b in budgets:
                vals = data[b][method]
                if isinstance(vals, dict):
                    vals = vals.get("coverage", vals.get("mean"))
                means.append(np.mean(vals) * 100)
            
            plt.plot([int(b) for b in budgets], means, label=label,
                     color=color, marker=marker, markersize=6,
                     linewidth=1.5)

    plt.xlabel("Maximum Active RISs")
    plt.ylabel("Coverage Probability (%)")
    plt.title("Coverage vs. RIS Budget")
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.legend(loc='lower right', framealpha=0.9)
    plt.xticks([int(b) for b in budgets])

    if savedir:
        plt.savefig(os.path.join(savedir, "max_active_ris_comparison.pdf"), dpi=300, bbox_inches='tight')
    plt.close()


def plot_time_resolved_coverage(eval_data: Dict[str, Any], H: int = 5, savedir: str = None) -> None:
    """
    Plots coverage probability over time frames t = 0 ... T_max - 1,
    highlighting the degradation and reallocation epochs at multiples of H.
    Auto-zooms the y-axis to the dynamic range of the curves.
    """
    metrics = eval_data.get("metrics", {})
    methods = ["no_ris", "random", "greedy", "gnn", "idealistic"]
    labels = ["No RIS", "Random", "Greedy", "GNN", "Idealistic"]
    colors = ["gray", "blue", "orange", "red", "green"]
    styles = ["--", ":", "-.", "-", "-"]

    plt.figure(figsize=(6, 4))
    T_max = 0
    all_y = []

    for method, label, color, style in zip(methods, labels, colors, styles):
        if method not in metrics:
            continue
        m_data = metrics[method]
        if "mean_frame_coverage" in m_data and len(m_data["mean_frame_coverage"]) > 0:
            curve = np.array(m_data["mean_frame_coverage"]) * 100.0
        elif "frame_coverages" in m_data and len(m_data["frame_coverages"]) > 0:
            curve = np.mean(m_data["frame_coverages"], axis=0) * 100.0
        else:
            continue

        all_y.extend(curve.tolist())
        T_max = len(curve)
        t_frames = np.arange(T_max)
        plt.plot(t_frames, curve, label=label, color=color, linestyle=style, linewidth=1.5)

    if T_max > 0:
        # Mark reallocation epochs (t % H == 0)
        realloc_epochs = [t for t in range(0, T_max, H)]
        for ep in realloc_epochs:
            plt.axvline(x=ep, color='black', linestyle=':', alpha=0.4, linewidth=1.0)

        plt.xlabel("Time Frame $t$ (seconds)")
        plt.ylabel("Coverage Probability (%)")
        plt.title(f"Time-Resolved Coverage Across Mobility Horizon ($H={H}\\text{{ s}}$)")
        plt.grid(True, alpha=0.3, linestyle='--')
        plt.legend(loc='lower right', framealpha=0.9)
        plt.xticks(np.arange(0, T_max, 2))

        # Auto-zoom Y-axis to dynamic range
        if len(all_y) > 0:
            y_min = float(np.min(all_y))
            y_max = float(np.max(all_y))
            margin = max(0.5, (y_max - y_min) * 0.08)
            plt.ylim(y_min - margin, y_max + margin)

        if savedir:
            plt.savefig(os.path.join(savedir, "time_resolved_coverage.pdf"), dpi=300, bbox_inches='tight')
    plt.close()


def plot_fairness_comparison(json_path: str, savedir: str = None) -> None:
    """
    Plots a 2-panel publication figure:
      (a) User Fairness (Jain's Index on Spectral Efficiency) vs. Active RIS Budget K
      (b) Cell-Edge Experience (5th-Percentile SNR P_5 in dB) vs. Active RIS Budget K
    """
    if not os.path.exists(json_path):
        return

    with open(json_path, 'r') as f:
        data = json.load(f)

    budgets = sorted(data.keys(), key=int)
    methods = ["no_ris", "random", "greedy", "gnn", "idealistic"]
    labels = ["No RIS", "Random", "Greedy", "GNN", "Idealistic"]
    colors = ["gray", "blue", "orange", "red", "green"]
    markers = ["o", "s", "D", "^", "*"]

    # Check available metrics
    first_b = data[budgets[0]]
    has_fairness = False
    has_p5 = False

    for m in methods:
        if m in first_b and isinstance(first_b[m], dict):
            if "jains_fairness_rate_mean" in first_b[m] or "jains_fairness_mean" in first_b[m] or "jains_fairness" in first_b[m]:
                has_fairness = True
            if "p5_snr_db_mean" in first_b[m] or "p5_snr_db" in first_b[m]:
                has_p5 = True

    if not has_fairness and not has_p5:
        return

    if has_fairness and has_p5:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    else:
        fig, ax1 = plt.subplots(1, 1, figsize=(5, 4))
        ax2 = None

    int_budgets = [int(b) for b in budgets]

    for method, label, color, marker in zip(methods, labels, colors, markers):
        if method in data[budgets[0]]:
            fairness_vals = []
            p5_vals = []
            for b in budgets:
                m_info = data[b][method]
                if isinstance(m_info, dict):
                    # Rate-based Jain's index prioritized over raw linear power
                    if "jains_fairness_rate_mean" in m_info:
                        fairness_vals.append(m_info["jains_fairness_rate_mean"])
                    elif "jains_fairness_mean" in m_info:
                        fairness_vals.append(m_info["jains_fairness_mean"])
                    elif "jains_fairness" in m_info:
                        fairness_vals.append(float(np.mean(m_info["jains_fairness"])))

                    if "p5_snr_db_mean" in m_info:
                        p5_vals.append(m_info["p5_snr_db_mean"])
                    elif "p5_snr_db" in m_info:
                        p5_vals.append(float(np.mean(m_info["p5_snr_db"])))

            if fairness_vals and len(fairness_vals) == len(budgets):
                ax1.plot(int_budgets, fairness_vals, label=label,
                         color=color, marker=marker, markersize=6, linewidth=1.5)
            if ax2 is not None and p5_vals and len(p5_vals) == len(budgets):
                ax2.plot(int_budgets, p5_vals, label=label,
                         color=color, marker=marker, markersize=6, linewidth=1.5)

    # Configure Panel (a)
    ax1.set_xlabel("Maximum Active RISs ($K$)")
    ax1.set_ylabel("Jain's Fairness Index")
    title_a = "(a) User Fairness (Spectral Efficiency)" if ax2 is not None else "User Fairness vs. RIS Budget"
    ax1.set_title(title_a)
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.legend(loc='lower right', framealpha=0.9)
    ax1.set_xticks(int_budgets)

    # Configure Panel (b) if present
    if ax2 is not None:
        ax2.set_xlabel("Maximum Active RISs ($K$)")
        ax2.set_ylabel("5th-Percentile SNR (dB)")
        ax2.set_title("(b) Cell-Edge User SNR ($P_5$)")
        ax2.grid(True, alpha=0.3, linestyle='--')
        ax2.legend(loc='lower right', framealpha=0.9)
        ax2.set_xticks(int_budgets)

    plt.tight_layout()

    if savedir:
        plt.savefig(os.path.join(savedir, "fairness_vs_budget.pdf"), dpi=300, bbox_inches='tight')
    plt.close()

