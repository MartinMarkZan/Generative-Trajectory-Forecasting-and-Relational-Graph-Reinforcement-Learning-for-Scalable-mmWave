import numpy as np
import torch
from typing import Dict, Any


def calculate_metrics(env, assignment: np.ndarray) -> Dict[str, Any]:
    """
    Calculates P_u and coverage based on the system model.
    
    assignment: Array of length Nris, where entry r is the BS index assigned to RIS r (or -1 if unassigned).
    """

    # We assume a single operator for this calculation for now
    # If multiple, logic applies per operator pool
    no = 0 
    Nue = env.Nue[no]
    Nbs = env.Nbs[no]
    Nris = env.Nris

    # Construct the assignment matrix x[r, b]
    x = np.zeros((Nris, Nbs))
    for r, b in enumerate(assignment):
        if b != -1:
            x[r, b] = 1

    # Total effective path gain: gamma_total = gamma_ub + sum(x * gamma_rb * gamma_ur)
    # The term sum_r (x_rb * gamma_rb_rb * gamma_ur_ru)
    ris_term = np.zeros((Nue, Nbs))
    ris_term = np.matmul(env.gamma_ur[no], (env.gamma_rb[no] * x))
    gamma_total = env.gamma_ub[no] + ris_term
    
    # Received Power P_u = max_b (P * gamma_total)
    P_ub = env.P_linear * gamma_total
    P_u = np.max(P_ub, axis=1)
    serving_bs = np.argmax(P_ub, axis=1) # Index of the strongest BS per user
    
    # Coverage and Reward
    covered = P_u / env.sigma_n2 >= env.SNR_threshold_linear
    coverage_prob = np.mean(covered)

    return {
        'P_u': P_u,
        'serving_bs': serving_bs,
        'coverage': coverage_prob,
        'covered_mask': covered
    }


def calculate_idealistic_metrics(env, no=0):
    """
    Calculates an idealistic coverage probability for each UE.
    Assumes every RIS with LOS to both a BS and a UE can assist that specific link,
    ignoring all BS-RIS association constraints.
    """
    # Total effective path gain
    # (Nue, Nris) @ (Nris, Nbs) -> (Nue, Nbs)
    cascaded_gain_matrix = np.matmul(env.gamma_ur[no], env.gamma_rb[no])
    gamma_total = env.gamma_ub[no] + cascaded_gain_matrix

    # Received Power P_u = max_b (P * gamma_total)
    P_ub = env.P_linear * gamma_total
    P_u = np.max(P_ub, axis=1)
    serving_bs = np.argmax(P_ub, axis=1) # Index of the strongest BS per user
    
    # Coverage and Reward
    covered = P_u / env.sigma_n2 >= env.SNR_threshold_linear
    coverage_prob = np.mean(covered)

    return {
        'P_u': P_u,
        'serving_bs': serving_bs,
        'coverage': coverage_prob,
        'covered_mask': covered
    }


def calculate_smooth_coverage(env, results, kappa=10.0):
    """
    Implements the smooth coverage function.
    """
    P_u = results['P_u']
    if isinstance(P_u, torch.Tensor):
        SNR_u = P_u.float() / env.sigma_n2
    else:
        SNR_u = torch.from_numpy(P_u).float() / env.sigma_n2
    
    # Smooth sigmoid approximation
    # sigma( kappa * (SNR_u - SNR_min) / SNR_min )
    diff = (SNR_u - env.SNR_threshold_linear) / env.SNR_threshold_linear
    smooth_coverage = torch.sigmoid(kappa * diff)
    reward = torch.mean(smooth_coverage)
    return reward


def calculate_jains_fairness(p_u) -> float:
    """Calculates Jain's Fairness Index across user received powers."""
    if isinstance(p_u, torch.Tensor):
        p_u = p_u.cpu().numpy()
    p_u = np.asarray(p_u, dtype=np.float64)
    denom = len(p_u) * np.sum(p_u ** 2)
    if denom <= 0:
        return 0.0
    return float((np.sum(p_u) ** 2) / denom)


def calculate_p5_snr(p_u, sigma_n2: float) -> float:
    """Calculates the 5th percentile user SNR in dB."""
    if isinstance(p_u, torch.Tensor):
        p_u = p_u.cpu().numpy()
    p_u = np.asarray(p_u, dtype=np.float64)
    p_u_pos = np.maximum(p_u, 1e-25)
    snr_db = 10.0 * np.log10(p_u_pos / sigma_n2)
    return float(np.percentile(snr_db, 5))


def calculate_jains_fairness_rate(p_u, sigma_n2: float) -> float:
    """Calculates Jain's Fairness Index across user achievable spectral efficiency (Shannon rate in bps/Hz):
    R_u = log2(1 + SNR_u) where SNR_u = P_u / sigma_n2.
    """
    if isinstance(p_u, torch.Tensor):
        p_u = p_u.cpu().numpy()
    p_u = np.asarray(p_u, dtype=np.float64)
    snr_linear = np.maximum(p_u / sigma_n2, 0.0)
    rates = np.log2(1.0 + snr_linear)
    denom = len(rates) * np.sum(rates ** 2)
    if denom <= 0:
        return 0.0
    return float((np.sum(rates) ** 2) / denom)


