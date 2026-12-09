import sys
import os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gc
import json
import torch
from torch_geometric.data import Batch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import numpy as np

from src.environment import RISEnvironment
from src.models import RISAllocatorGNN
from src.metrics import calculate_metrics
from src.baselines import (
    evaluate_baseline_episode,
    evaluate_idealistic_episode,
    evaluate_gnn_episode,
    greedy_assignment_baseline,
    random_assignment_baseline
)
from src.utils import load_config


def light_clone_state(state):
    """Lightweight clone of HeteroData: reuses unchanged edge dicts and bs node features,
    cloning only mutable ris and ue features."""
    cloned = state.__class__()
    cloned['bs'].x = state['bs'].x
    cloned['ris'].x = state['ris'].x.clone()
    cloned['ue'].x = state['ue'].x.clone()
    cloned.budget = state.budget
    for edge_type in state.edge_types:
        cloned[edge_type].edge_index = state[edge_type].edge_index
        cloned[edge_type].edge_weight = state[edge_type].edge_weight
    return cloned


def evaluate_model(env, model, eval_seeds, config, device):
    """Evaluates the model deterministically over validation seeds with holding parameter H."""
    model.eval()
    eval_budgets = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    total_time_coverage = []
    T_max = config['T_max']
    H = config['H']

    with torch.inference_mode():
        for idx, seed in enumerate(eval_seeds):
            budget = eval_budgets[idx % len(eval_budgets)]
            state = env.reset(seed=seed, max_active_ris=budget, device=device)
            cov = evaluate_gnn_episode(env, model, state, T_max, H, device, beta=config.get('beta', 1.0))[0]
            total_time_coverage.append(cov)

    avg_coverage = float(np.mean(total_time_coverage) * 100.0)
    model.train()
    return avg_coverage


def run_baselines_on_evaluate_set(env, config, eval_seeds, device):
    """Evaluates the model deterministically over validation seeds with holding parameter H."""
    print("--- Evaluating Baselines on Evaluation Set ---")
    eval_budgets = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    cov_none, cov_rand, cov_greedy, cov_ideal = [], [], [], []
    T_max = config['T_max']
    H = config['H']
    
    for idx, seed in enumerate(eval_seeds):
        budget = eval_budgets[idx % len(eval_budgets)]
        
        # No RIS
        env.reset(seed=seed, max_active_ris=budget, device=device)
        cov = evaluate_baseline_episode(env, None, T_max, H, device)[0]
        cov_none.append(cov)
        
        # Random
        env.reset(seed=seed, max_active_ris=budget, device=device)
        cov = evaluate_baseline_episode(env, random_assignment_baseline, T_max, H, device)[0]
        cov_rand.append(cov)
        
        # Greedy
        env.reset(seed=seed, max_active_ris=budget, device=device)
        cov = evaluate_baseline_episode(env, greedy_assignment_baseline, T_max, H, device)[0]
        cov_greedy.append(cov)

        # Idealistic (Unconstrained)
        env.reset(seed=seed, max_active_ris=budget, device=device)
        cov = evaluate_idealistic_episode(env, T_max, device)[0]
        cov_ideal.append(cov)

    print(f"No RIS Baseline: {np.mean(cov_none)*100:.2f}%")
    print(f"Random Baseline: {np.mean(cov_rand)*100:.2f}%")
    print(f"Greedy Baseline: {np.mean(cov_greedy)*100:.2f}%")
    print(f"Idealistic Upper Bound (unconstrained):  {np.mean(cov_ideal)*100:.2f}%\n")


def collect_episode_rollout(env, model, sampled_k, config, device):
    """Collect one Plackett--Luce decision per holding window.

    An episode consequently contributes ``T_max / H`` PPO transitions, rather
    than K marginal-allocation transitions per window.  Each reward summarizes
    the physical gain over the whole holding window.
    """
    T_max = config['T_max']
    H = config['H']
    state = env.reset(max_active_ris=sampled_k, device=device)
    ep_rewards, ep_states, ep_selected_ris = [], [], []
    ep_actions, ep_log_probs, ep_selection_log_probs = [], [], []
    ep_assignment_log_probs, ep_critic_values, ep_budgets = [], [], []
    ep_selectable_masks, ep_valid_bs_masks = [], []
    ep_reach_vectors, ep_bs_reach_vectors, ep_reach_diags = [], [], []
    holding_raw_gains = None
    beta = config.get('beta', 1.0)

    for t in range(T_max):
        if t % H == 0:
            cloned_state = light_clone_state(state)
            with torch.no_grad():
                ris_scores, assignment_logits, critic_value = model(cloned_state)

            reach_context = env.get_marginal_reach_context(assignment_logits, device=device)
            sample_res = model.sample_action(
                ris_scores,
                assignment_logits,
                env.valid_bs_mask,
                sampled_k,
                deterministic=False,
                beta=beta,
                reach_context=reach_context,
            )
            (
                selected_ris, actions, log_prob, _,
                selection_log_prob, assignment_log_prob,
                reach_vectors, bs_reach_vectors, diag
            ) = sample_res

            if log_prob is None:
                log_prob = torch.zeros((), dtype=torch.float32, device=device)
                selection_log_prob = log_prob
                assignment_log_prob = log_prob

            holding_raw_gains = [env.step(actions)]
            ep_states.append(cloned_state)
            ep_selected_ris.append(selected_ris.detach().clone())
            ep_actions.append(actions)
            ep_log_probs.append(log_prob.detach())
            ep_selection_log_probs.append(selection_log_prob.detach())
            ep_assignment_log_probs.append(assignment_log_prob.detach())
            ep_critic_values.append(critic_value.squeeze().detach())
            ep_budgets.append(sampled_k)
            ep_selectable_masks.append(env.valid_bs_mask.any(dim=1).detach().clone())
            ep_valid_bs_masks.append(env.valid_bs_mask.detach().clone())
            ep_reach_vectors.append(reach_vectors)
            ep_bs_reach_vectors.append(bs_reach_vectors)
            ep_reach_diags.append(diag)

        if t < T_max - 1:
            need_graph = ((t + 1) % H == 0)
            next_state, subframe_gain = env.advance_time_frame(return_graph=need_graph, device=device)
            if need_graph:
                state = next_state

            # A boundary resets the allocation, so its empty gains must not be
            # included in the preceding holding-window reward.
            if not need_graph:
                holding_raw_gains.append(float(subframe_gain))

        if (t % H == H - 1) or (t == T_max - 1):
            # The one-shot reward is the mean smooth-coverage improvement over
            # the direct-link (no-RIS) baseline across this holding window.
            ep_rewards.append(float(np.mean(holding_raw_gains)))

    return {
        "states": ep_states,
        "selected_ris": ep_selected_ris,
        "actions": ep_actions,
        "log_probs": ep_log_probs,
        "selection_log_probs": ep_selection_log_probs,
        "assignment_log_probs": ep_assignment_log_probs,
        "critic_values": ep_critic_values,
        "rewards": ep_rewards,
        "budgets": ep_budgets,
        "selectable_ris_masks": ep_selectable_masks,
        "valid_bs_masks": ep_valid_bs_masks,
        "reach_vectors": ep_reach_vectors,
        "bs_reach_vectors": ep_bs_reach_vectors,
        "reach_diags": ep_reach_diags,
    }


def compute_gae(ep_rewards, ep_critic_values, gamma=1.0, gae_lambda=0.95):
    """Computes Generalized Advantage Estimation (GAE) and returns for an episode."""
    T = len(ep_rewards)
    if T == 0:
        return np.array([], dtype=np.float32), np.array([], dtype=np.float32)

    ep_advantages = np.zeros(T, dtype=np.float32)
    ep_returns = np.zeros(T, dtype=np.float32)
    gae = 0.0
    next_value = 0.0

    for t in reversed(range(T)):
        val_t = ep_critic_values[t].item()
        delta = ep_rewards[t] + gamma * next_value - val_t
        gae = delta + gamma * gae_lambda * gae
        ep_advantages[t] = gae
        ep_returns[t] = gae + val_t
        next_value = val_t

    return ep_advantages, ep_returns


def ppo_update(model, optimizer, buffer, config, entropy_coef, clip_eps, device):
    """Executes mini-batch PPO optimization passes over the collected rollout buffer."""
    returns_t = torch.stack(buffer['returns'])
    advantages_t = torch.stack(buffer['advantages'])
    old_log_probs_t = torch.stack(buffer['old_log_probs']).detach()
    old_selection_log_probs_t = torch.stack(buffer['old_selection_log_probs']).detach()
    old_assignment_log_probs_t = torch.stack(buffer['old_assignment_log_probs']).detach()
    budgets_t = torch.tensor(buffer['budgets'], device=device)

    advantages_t = (advantages_t - advantages_t.mean()) / (advantages_t.std() + 1e-8)
    dataset_size = len(buffer['states'])

    actor_losses, score_actor_losses, matching_actor_losses = [], [], []
    critic_losses, total_losses, grad_norms = [], [], []
    score_grad_norms, matching_grad_norms, critic_grad_norms = [], [], []
    step_critic_errors = torch.zeros(dataset_size, device=device)

    for _ in range(config['ppo_epochs']):
        permutation = torch.randperm(dataset_size)

        for start_idx in range(0, dataset_size, config['mini_batch_size']):
            batch_indices = permutation[start_idx : start_idx + config['mini_batch_size']]

            b_states = [buffer['states'][i] for i in batch_indices]
            batch_indices = batch_indices.tolist()
            b_selected_ris = [buffer['selected_ris'][i] for i in batch_indices]
            b_actions = [buffer['actions'][i] for i in batch_indices]
            b_old_log_probs = old_log_probs_t[batch_indices]
            b_old_selection_log_probs = old_selection_log_probs_t[batch_indices]
            b_old_assignment_log_probs = old_assignment_log_probs_t[batch_indices]
            b_returns = returns_t[batch_indices]
            b_advantages = advantages_t[batch_indices]
            b_selectable_masks = [buffer['selectable_ris_masks'][i] for i in batch_indices]
            b_valid_bs_masks = [buffer['valid_bs_masks'][i] for i in batch_indices]
            b_reach_vectors = [buffer['reach_vectors'][i] for i in batch_indices]
            b_bs_reach_vectors = [buffer['bs_reach_vectors'][i] for i in batch_indices]
            beta = config.get('beta', 1.0)

            batched_states = Batch.from_data_list(b_states).to(device)
            batched_ris_scores, batched_assignment_logits, new_values_t = model(batched_states)
            new_values_t = new_values_t.squeeze(-1)

            new_log_probs_t, new_selection_log_probs_t, new_assignment_log_probs_t, entropies_t = model.evaluate_actions_batch(
                batched_ris_scores,
                batched_assignment_logits,
                b_selected_ris,
                b_actions,
                b_selectable_masks,
                b_valid_bs_masks,
                reach_vectors_list=b_reach_vectors,
                bs_reach_vectors_list=b_bs_reach_vectors,
                beta=beta,
            )

            ratios = torch.exp(new_log_probs_t - b_old_log_probs)
            surr1 = ratios * b_advantages
            surr2 = torch.clamp(ratios, 1.0 - clip_eps, 1.0 + clip_eps) * b_advantages
            actor_loss = -torch.min(surr1, surr2).mean()

            # Diagnostic-only head losses.  PPO optimizes the joint likelihood
            # above; these independent clipped surrogates are logged to reveal
            # whether selection or BS matching is disproportionately unstable.
            score_ratios = torch.exp(new_selection_log_probs_t - b_old_selection_log_probs)
            score_actor_loss = -torch.min(
                score_ratios * b_advantages,
                torch.clamp(score_ratios, 1.0 - clip_eps, 1.0 + clip_eps) * b_advantages,
            ).mean()
            matching_ratios = torch.exp(new_assignment_log_probs_t - b_old_assignment_log_probs)
            matching_actor_loss = -torch.min(
                matching_ratios * b_advantages,
                torch.clamp(matching_ratios, 1.0 - clip_eps, 1.0 + clip_eps) * b_advantages,
            ).mean()

            per_step_critic_error = (new_values_t - b_returns) ** 2
            critic_loss = 0.5 * per_step_critic_error.mean()
            step_critic_errors[batch_indices] = per_step_critic_error.detach()

            mean_entropy = entropies_t.mean()
            total_loss = actor_loss + 0.5 * critic_loss - (entropy_coef * mean_entropy)

            optimizer.zero_grad()
            total_loss.backward()

            def grad_norm(parameters):
                squared_norm = sum(
                    (param.grad.detach().pow(2).sum() for param in parameters if param.grad is not None),
                    torch.zeros((), device=device),
                )
                return squared_norm.sqrt().item()

            score_grad_norms.append(grad_norm(model.score_head.parameters()))
            matching_grad_norms.append(grad_norm(
                list(model.assign_ris_mlp.parameters())
                + list(model.assign_bs_mlp.parameters())
                + [model.bilinear_W]
            ))
            critic_grad_norms.append(grad_norm(model.value_head.parameters()))
            total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            optimizer.step()

            actor_losses.append(actor_loss.item())
            score_actor_losses.append(score_actor_loss.item())
            matching_actor_losses.append(matching_actor_loss.item())
            critic_losses.append(critic_loss.item())
            total_losses.append(total_loss.item())
            grad_norms.append(total_norm.item())

    mask_b1 = (budgets_t >= 1) & (budgets_t <= 33)
    mask_b2 = (budgets_t >= 34) & (budgets_t <= 66)
    mask_b3 = (budgets_t >= 67) & (budgets_t <= 100)

    loss_b1 = step_critic_errors[mask_b1].mean().item() if mask_b1.any() else 0.0
    loss_b2 = step_critic_errors[mask_b2].mean().item() if mask_b2.any() else 0.0
    loss_b3 = step_critic_errors[mask_b3].mean().item() if mask_b3.any() else 0.0

    return {
        "actor_loss": float(np.mean(actor_losses)),
        "score_actor_loss": float(np.mean(score_actor_losses)),
        "matching_actor_loss": float(np.mean(matching_actor_losses)),
        "critic_loss": float(np.mean(critic_losses)),
        "total_loss": float(np.mean(total_losses)),
        "grad_norm": float(np.mean(grad_norms)),
        "score_grad_norm": float(np.mean(score_grad_norms)),
        "matching_grad_norm": float(np.mean(matching_grad_norms)),
        "critic_grad_norm": float(np.mean(critic_grad_norms)),
        "returns_mean": float(returns_t.mean().item()),
        "loss_b1": loss_b1,
        "loss_b2": loss_b2,
        "loss_b3": loss_b3,
        "mean_gnn_score": float(np.mean([d['mean_gnn_score'] for d in buffer['reach_diags']])) if buffer.get('reach_diags') else 0.0,
        "mean_reach_boost": float(np.mean([d['mean_reach_boost'] for d in buffer['reach_diags']])) if buffer.get('reach_diags') else 0.0,
        "redundant_selections_pct": float(np.mean([d['redundant_selections_pct'] for d in buffer['reach_diags']])) if buffer.get('reach_diags') else 0.0,
        "beta": float(config.get('beta', 1.0)),
    }


def train(args=None):
    config = load_config("scripts/config.yaml", args=args)
    print(f"Training model: {config['log_dir']} (forecast_mode: {config['forecast_mode']})")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    os.makedirs(config["log_dir"], exist_ok=True)
    writer = SummaryWriter(log_dir=os.path.join(config["log_dir"], "logs"))
    diagnostics_path = os.path.join(config["log_dir"], "training_diagnostics.jsonl")

    # Initialize Training Environment and Model
    env = RISEnvironment(config)
    model = RISAllocatorGNN(hidden_dim=config["hidden_dim"], use_attention=config["use_attention"]).to(device)
    
    initial_lr = config.get("lr", 1e-3)
    min_lr = config.get("min_lr", 1e-4)
    weight_decay = config.get("weight_decay", 1e-4)
    total_episodes = config['num_train_episodes']
    optimizer = optim.Adam(model.parameters(), lr=initial_lr, weight_decay=weight_decay)
    
    early_stop_patience = config.get("early_stop_patience", 20)
    no_improvement_count = 0
    eval_seeds = list(range(1, config['num_eval_episodes'] + 1))

    # Hyperparameters
    clip_eps = 0.2
    start_entropy = 0.1
    end_entropy = 0.001
    decay_steps = 250000
    gamma = 1.0
    gae_lambda = 0.95

    model_path = os.path.join(config["log_dir"], "best_model.pth")
    if os.path.exists(model_path):
        print(f"Loading weights from {model_path}...")
        model.load_state_dict(torch.load(model_path, map_location=device))
        best_eval_coverage = evaluate_model(env, model, eval_seeds, config, device)
    else:
        print("Starting training from scratch.")
        best_eval_coverage = 0.0

    run_baselines_on_evaluate_set(env, config, eval_seeds, device)

    print("--- Starting PPO Training ---")

    # Rollout buffer
    buffer = {
        "states": [], "selected_ris": [], "actions": [], "old_log_probs": [],
        "old_selection_log_probs": [], "old_assignment_log_probs": [],
        "returns": [], "advantages": [], "budgets": [],
        "selectable_ris_masks": [], "valid_bs_masks": [],
        "reach_vectors": [], "bs_reach_vectors": [], "reach_diags": []
    }

    for episode in range(1, config['num_train_episodes'] + 1):
        if episode % 1000 == 0:
            gc.collect()

        # Stratified budget sampling matching evaluation distribution
        budget_values = config["ris_budget_values"]
        sampled_k = int(np.random.choice(budget_values))
        ep_data = collect_episode_rollout(env, model, sampled_k, config, device)

        # Compute GAE and returns
        if len(ep_data["rewards"]) > 0:
            adv, ret = compute_gae(ep_data["rewards"], ep_data["critic_values"], gamma, gae_lambda)
            buffer["states"].extend(ep_data["states"])
            buffer["selected_ris"].extend(ep_data["selected_ris"])
            buffer["actions"].extend(ep_data["actions"])
            buffer["old_log_probs"].extend(ep_data["log_probs"])
            buffer["old_selection_log_probs"].extend(ep_data["selection_log_probs"])
            buffer["old_assignment_log_probs"].extend(ep_data["assignment_log_probs"])
            buffer["returns"].extend(torch.from_numpy(ret).to(device))
            buffer["advantages"].extend(torch.from_numpy(adv).to(device))
            buffer["budgets"].extend(ep_data["budgets"])
            buffer["selectable_ris_masks"].extend(ep_data["selectable_ris_masks"])
            buffer["valid_bs_masks"].extend(ep_data["valid_bs_masks"])
            buffer["reach_vectors"].extend(ep_data["reach_vectors"])
            buffer["bs_reach_vectors"].extend(ep_data["bs_reach_vectors"])
            buffer["reach_diags"].extend(ep_data["reach_diags"])

        # PPO Optimization Step
        if episode % config['rollout_episodes'] == 0 and len(buffer["states"]) > 0:
            # Linear learning rate decay over realistic horizon
            lr_decay_episodes = config.get("lr_decay_episodes", 150000)
            current_lr = max(min_lr, initial_lr - (episode / lr_decay_episodes) * (initial_lr - min_lr))
            for param_group in optimizer.param_groups:
                param_group['lr'] = current_lr

            entropy_coef = max(end_entropy, start_entropy - (episode / decay_steps) * (start_entropy - end_entropy))
            metrics = ppo_update(model, optimizer, buffer, config, entropy_coef, clip_eps, device)

            # Tensorboard Logging
            writer.add_scalar('Train/LearningRate', current_lr, episode)
            writer.add_scalar('Train/ActorLoss', metrics["actor_loss"], episode)
            writer.add_scalar('Train/ScoreActorDiagnosticLoss', metrics["score_actor_loss"], episode)
            writer.add_scalar('Train/MatchingActorDiagnosticLoss', metrics["matching_actor_loss"], episode)
            writer.add_scalar('Train/CriticLoss', metrics["critic_loss"], episode)
            writer.add_scalar('Train/TotalLoss', metrics["total_loss"], episode)
            writer.add_scalar('Train/GradNorm', metrics["grad_norm"], episode)
            writer.add_scalar('Train/ScoreHeadGradNorm', metrics["score_grad_norm"], episode)
            writer.add_scalar('Train/MatchingHeadGradNorm', metrics["matching_grad_norm"], episode)
            writer.add_scalar('Train/CriticHeadGradNorm', metrics["critic_grad_norm"], episode)
            writer.add_scalar('Train/Return', metrics["returns_mean"], episode)
            writer.add_scalar('Train/Beta', metrics["beta"], episode)
            writer.add_scalar('Train/MeanGNNScore', metrics["mean_gnn_score"], episode)
            writer.add_scalar('Train/MeanReachBoost', metrics["mean_reach_boost"], episode)
            writer.add_scalar('Train/RedundantSelectionsPct', metrics["redundant_selections_pct"], episode)

            writer.add_scalar('CriticLoss/Budget_1_to_33', metrics["loss_b1"], episode)
            writer.add_scalar('CriticLoss/Budget_34_to_66', metrics["loss_b2"], episode)
            writer.add_scalar('CriticLoss/Budget_67_to_100', metrics["loss_b3"], episode)

            with open(diagnostics_path, "a", encoding="utf-8") as diagnostics_file:
                json.dump({"episode": episode, **metrics}, diagnostics_file)
                diagnostics_file.write("\n")

            # Reset Buffer
            for k in buffer:
                buffer[k] = []

        # Evaluation & Checkpointing
        if episode % config['eval_interval'] == 0:
            avg_eval_coverage = evaluate_model(env, model, eval_seeds, config, device)

            writer.add_scalar('Eval/Coverage', avg_eval_coverage, episode)
            print(f"Episode {episode:4d} | Eval Coverage: {avg_eval_coverage:.2f}%", flush=True)

            if avg_eval_coverage > best_eval_coverage:
                best_eval_coverage = avg_eval_coverage
                torch.save(model.state_dict(), model_path)
                print(f"New best model saved with coverage: {avg_eval_coverage:.2f}%")
                no_improvement_count = 0
            else:
                no_improvement_count += 1

                if no_improvement_count >= early_stop_patience:
                    print(f"Early stopping triggered after {early_stop_patience} evaluations without improvement.")
                    break

    writer.close()
    print("Training finished successfully.", flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train RIS Allocator GNN with PPO")
    parser.add_argument("--forecast_mode", type=str, choices=["none", "cv", "rnn", "cvae"], default=None,
                        help="Forecaster mode ('none', 'cv', 'rnn', 'cvae')")
    parser.add_argument("--exp_name", type=str, default=None,
                        help="Experiment name (sets log_dir to runs/<exp_name>)")
    parser.add_argument("--log_dir", type=str, default=None,
                        help="Full path to log directory")
    parser.add_argument("--quick_test", action="store_true", default=False,
                        help="Run fast debugging pass with truncated episodes")
    args = parser.parse_args()
    train(args=args)
