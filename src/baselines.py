import numpy as np
from typing import Any, List, Tuple

from src.environment import RISEnvironment
from src.metrics import calculate_idealistic_metrics, calculate_metrics


def random_assignment_baseline(env: RISEnvironment, no: int = 0) -> np.ndarray:
    """
    Randomly selects up to 'max_active_ris' RISs and assigns each 
    to a random visible BS.
    """
    Nris = env.Nris
    A_BR = env.A_BR[no].toarray() # Connectivity matrix (Nris, Nbs)
    
    assignment = np.full(Nris, -1, dtype=int)

    # Find RISs that actually have at least one visible BS candidate
    valid_ris = [r for r in range(Nris) if np.any(A_BR[r, :] == 1)]

    # Determine how many RISs we can actually assign
    num_to_assign = min(env.max_active_ris, len(valid_ris))

    if num_to_assign == 0:
            return assignment

    # Select a random subset of RISs to activate
    chosen_ris = np.random.choice(valid_ris, size=num_to_assign, replace=False)

    for r in chosen_ris:
        candidate_bs = np.where(A_BR[r, :] == 1)[0]
        assignment[r] = np.random.choice(candidate_bs)

    return assignment


def greedy_assignment_baseline(env: Any, no: int = 0) -> np.ndarray:
    """
    Iterative Greedy Assignment:
    Randomly selects up to 'max_active_ris' RISs, tries all available BSs and 
    keep the one that maximizes global reward.
    """
    Nris = env.Nris
    A_BR = env.A_BR[no].toarray()
    
    # Start with no assignments
    current_assignment = np.full(Nris, -1, dtype=int)

    # Find RISs that actually have at least one visible BS candidate
    valid_ris = [r for r in range(Nris) if np.any(A_BR[r, :] == 1)]

    # Determine how many RISs we can actually assign
    num_to_assign = min(env.max_active_ris, len(valid_ris))

    if num_to_assign == 0:
            return current_assignment

    # Select a random subset of RISs to activate
    chosen_ris = np.random.choice(valid_ris, size=num_to_assign, replace=False)

    # Iterate through RISs one by one
    for r in chosen_ris:
        best_bs = -1
        best_reward = -1.0
        
        # Candidate BSs are those with connection to this RIS
        candidate_bs = np.where(A_BR[r, :] == 1)[0]

        # Try each candidate BS
        for b in candidate_bs:
            trial_assignment = current_assignment.copy()
            trial_assignment[r] = b
            
            # Evaluate global impact
            res = calculate_metrics(env, trial_assignment)
            
            if res['coverage'] > best_reward:
                best_reward = res['coverage']
                best_bs = b
        
        # Lock in the best choice for this RIS
        if best_bs != -1:
            current_assignment[r] = best_bs
        
    return current_assignment


def evaluate_baseline_episode(env: RISEnvironment, baseline_fn, T_max: int, H: int, device) -> Tuple[float, List[float], List[float], np.ndarray]:
    """
    Evaluates a single episode for a given baseline strategy over T_max dynamic frames.
    
    Returns:
        mean_coverage (float): Average coverage across T_max frames.
        frame_coverages (list): Coverage value at each frame t in [0, T_max-1].
        last_pu (list): User powers at final time frame T_max - 1.
        assignment (np.ndarray): Final assignment array.
    """
    frame_coverages = []
    assignment = np.full(env.Nris, -1, dtype=int)
    last_pu = []
    
    for t in range(T_max):
        if t % H == 0 and baseline_fn is not None:
            assignment = baseline_fn(env)
            
        res = calculate_metrics(env, assignment)
        frame_coverages.append(float(res['coverage']))
        if t == T_max - 1:
            last_pu = res['P_u'].tolist()
        
        if t < T_max - 1:
            env.advance_time_frame(return_graph=False, device=device)
            
    return float(np.mean(frame_coverages)), frame_coverages, last_pu, assignment


def evaluate_idealistic_episode(env: RISEnvironment, T_max: int, device) -> Tuple[float, List[float], List[float]]:
    """
    Evaluates an unconstrained idealistic episode over T_max dynamic frames.
    
    Returns:
        mean_coverage (float): Average coverage across T_max frames.
        frame_coverages (list): Coverage value at each frame t in [0, T_max-1].
        last_pu (list): User powers at final time frame T_max - 1.
    """
    frame_coverages = []
    last_pu = []
    for t in range(T_max):
        res = calculate_idealistic_metrics(env, no=0)
        frame_coverages.append(float(res['coverage']))
        if t == T_max - 1:
            last_pu = res['P_u'].tolist()
        if t < T_max - 1:
            env.advance_time_frame(return_graph=False, device=device)
    return float(np.mean(frame_coverages)), frame_coverages, last_pu


def evaluate_gnn_episode(
    env: RISEnvironment, model, state, T_max: int, H: int, device, beta: float = 1.0
) -> Tuple[float, List[float], List[float], np.ndarray]:
    """
    Evaluates a single GNN episode with deterministic top-K PL allocation across
    T_max frames.  Each holding window uses one complete allocation decision.
    
    Returns:
        mean_coverage (float): Average coverage across T_max frames.
        frame_coverages (list): Coverage value at each frame t in [0, T_max-1].
        last_pu (list): User powers at final time frame T_max - 1.
        assignments (np.ndarray): Final assignments array.
    """
    frame_coverages = []
    last_pu = []

    for t in range(T_max):
        if t % H == 0:
            ris_scores, assignment_logits, _ = model(state)
            reach_context = env.get_marginal_reach_context(assignment_logits, device=device)
            sample_res = model.sample_action(
                ris_scores,
                assignment_logits,
                env.valid_bs_mask,
                env.max_active_ris,
                deterministic=True,
                beta=beta,
                reach_context=reach_context,
            )
            actions = sample_res[1]
            env.step(actions)

        res = calculate_metrics(env, env.assignments)
        frame_coverages.append(float(res['coverage']))
        if t == T_max - 1:
            last_pu = res['P_u'].tolist()

        if t < T_max - 1:
            need_graph = ((t + 1) % H == 0)
            next_state, _ = env.advance_time_frame(return_graph=need_graph, device=device)
            if need_graph:
                state = next_state

    return float(np.mean(frame_coverages)), frame_coverages, last_pu, env.assignments

