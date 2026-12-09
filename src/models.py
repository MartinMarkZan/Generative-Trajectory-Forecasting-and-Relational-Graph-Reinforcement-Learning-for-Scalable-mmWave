import warnings
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Batch
from torch_geometric.nn import MessagePassing, HeteroConv, global_mean_pool
from torch_geometric.utils import to_dense_batch
from src.utils import _to_mask_2d

# Suppress PyG notice about source-only node types (UE is purely conditioning context)
warnings.filterwarnings('ignore', message='There exist node types.*do not get updated during message passing')


class WeightedEdgeConv(MessagePassing):
    """
    Message passing with concatenated edge weights.
    Supports temporal edge decomposition (e.g. edge_dim=2 for [PL_now, PL_future]).
    Each instance of this class represents one relation type (one W_tau).
    """
    def __init__(self, in_channels, out_channels, edge_dim=2):
        super().__init__(aggr=['max'])
        self.edge_dim = edge_dim
        self.msg_mlp = nn.Sequential(
            nn.Linear(in_channels + edge_dim, out_channels),
            nn.ReLU(),
            nn.Linear(out_channels, out_channels)
        )
        self.aggr_proj = nn.Linear(out_channels, out_channels)
        self.root_weight = nn.Linear(in_channels, out_channels)

    def forward(self, x, edge_index, edge_weight):
        # propagate calls message(), aggregate(), and update()
        out = self.propagate(edge_index, x=x, edge_weight=edge_weight)
        # Projection after concatenating mean and max
        out = self.aggr_proj(out)
        # Add the self-loop (W_root * h_i)
        out += self.root_weight(x[1])
        return out

    def message(self, x_j, edge_weight):
        # Concatenate neighbor features with the link's path gain(s)
        if edge_weight.dim() == 1:
            edge_weight = edge_weight.view(-1, 1)
        return self.msg_mlp(torch.cat([x_j, edge_weight], dim=-1))


class RISAllocatorGNN(nn.Module):
    def __init__(self, hidden_dim=64, use_attention=True):
        super().__init__()
        self.use_attention = use_attention
        self.hidden_dim = hidden_dim

        # Initial Embedders
        self.embed_bs = nn.Linear(3, hidden_dim)
        # [x, y, remaining budget, UE degree, BS degree]
        # Assignment-state features were only useful in the former sequential MDP.
        self.embed_ris = nn.Linear(6, hidden_dim)
        self.embed_ue = nn.Linear(9, hidden_dim)

        # R-GCN Layer 1 (all 6 edge types)
        self.conv1 = HeteroConv({
            ('ue', 'links_to', 'ris'): WeightedEdgeConv(hidden_dim, hidden_dim),
            ('bs', 'links_to', 'ris'): WeightedEdgeConv(hidden_dim, hidden_dim),
            ('ue', 'links_to', 'bs'):  WeightedEdgeConv(hidden_dim, hidden_dim),
            ('ris', 'links_to', 'bs'): WeightedEdgeConv(hidden_dim, hidden_dim),
            ('ris', 'links_to', 'ue'): WeightedEdgeConv(hidden_dim, hidden_dim),
            ('bs', 'links_to', 'ue'):  WeightedEdgeConv(hidden_dim, hidden_dim),
        }, aggr='sum')

        # Layer Normalization for all node types (Ensures same scale before heads)
        self.ln_bs1 = nn.LayerNorm(hidden_dim)
        self.ln_ris1 = nn.LayerNorm(hidden_dim)
        self.ln_ue1 = nn.LayerNorm(hidden_dim)

        # Users are not updated here, because they are not directly involved in the current action heads.
        self.conv2 = HeteroConv({
            ('ue', 'links_to', 'ris'): WeightedEdgeConv(hidden_dim, hidden_dim),
            ('bs', 'links_to', 'ris'): WeightedEdgeConv(hidden_dim, hidden_dim),
            ('ue', 'links_to', 'bs'):  WeightedEdgeConv(hidden_dim, hidden_dim),
            ('ris', 'links_to', 'bs'): WeightedEdgeConv(hidden_dim, hidden_dim),
        }, aggr='sum')

        self.ln_bs2 = nn.LayerNorm(hidden_dim)
        self.ln_ris2 = nn.LayerNorm(hidden_dim)

        # Optional Coordination Attention (RIS only)
        if self.use_attention:
            self.attention = nn.MultiheadAttention(hidden_dim, num_heads=4, batch_first=True)
            self.attn_ln = nn.LayerNorm(hidden_dim)

        # RIS activation score head (Plackett-Luce selection)
        self.score_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

        # BS assignment head (bilinear interaction: phi_ris @ W @ phi_bs^T)
        self.assign_ris_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.assign_bs_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.bilinear_W = nn.Parameter(torch.empty(hidden_dim, hidden_dim))
        nn.init.xavier_uniform_(self.bilinear_W)

        # Value Head (budget-conditioned)
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim + 1, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, hetero_data):
        # --- Pre-processing ---
        x_dict = {
            'bs': F.relu(self.embed_bs(hetero_data['bs'].x)),
            'ris': F.relu(self.embed_ris(hetero_data['ris'].x)),
            'ue': F.relu(self.embed_ue(hetero_data['ue'].x))
        }

        # --- Message Passing ---
        x_dict = self.conv1(x_dict, hetero_data.edge_index_dict, hetero_data.edge_weight_dict)

        # Apply LayerNorm to everyone to synchronize scales
        x_dict = {
            'bs': self.ln_bs1(F.relu(x_dict['bs'])),
            'ris': self.ln_ris1(F.relu(x_dict['ris'])),
            'ue': self.ln_ue1(F.relu(x_dict['ue']))
        }

        x_dict = self.conv2(x_dict, hetero_data.edge_index_dict, hetero_data.edge_weight_dict)

        h_bs = self.ln_bs2(F.relu(x_dict['bs']))
        h_ris = self.ln_ris2(F.relu(x_dict['ris']))

        # Determine if input is a multi-graph batch
        is_batched = isinstance(hetero_data, Batch) or (
            hasattr(hetero_data, 'num_graphs') and hetero_data.num_graphs > 1
        )

        # --- Coordination Attention (RIS only) ---
        if self.use_attention:
            if is_batched and hasattr(hetero_data['ris'], 'batch'):
                h_ris_dense, mask = to_dense_batch(h_ris, hetero_data['ris'].batch)
                attn_out_dense, _ = self.attention(
                    h_ris_dense, h_ris_dense, h_ris_dense, key_padding_mask=~mask
                )
                attn_out = attn_out_dense[mask]
                h_ris_final = self.attn_ln(h_ris + attn_out)
            else:
                h_ris_seq = h_ris.unsqueeze(0)
                attn_out, _ = self.attention(h_ris_seq, h_ris_seq, h_ris_seq)
                h_ris_final = self.attn_ln(h_ris + attn_out.squeeze(0))
        else:
            h_ris_final = h_ris

        # --- Action Heads ---
        phi_ris = self.assign_ris_mlp(h_ris_final)
        phi_bs = self.assign_bs_mlp(h_bs)
        budget_norm = hetero_data.budget.to(h_bs.device)

        if not is_batched:
            # RIS scores for Plackett-Luce selection
            ris_scores = self.score_head(h_ris_final).squeeze(-1)  # (N_ris,)
            # Candidate-wise score standardization to prevent score drift / divergence (matches batched variance)
            ris_scores = (ris_scores - ris_scores.mean()) / torch.sqrt(((ris_scores - ris_scores.mean()) ** 2).mean() + 1e-5)

            # BS assignment logits (bilinear)
            assignment_logits = torch.matmul(
                torch.matmul(phi_ris, self.bilinear_W), phi_bs.T
            )  # (N_ris, N_bs)

            # Critic (budget-conditioned)
            global_context = torch.mean(h_ris_final.detach(), dim=0) + torch.mean(h_bs.detach(), dim=0)
            global_context = torch.cat([global_context, budget_norm.view(1)])
            state_value = self.value_head(global_context)

            return ris_scores, assignment_logits, state_value
        else:
            # RIS scores (padded, -inf for invalid)
            ris_scores_flat = self.score_head(h_ris_final).squeeze(-1)
            ris_scores, ris_mask = to_dense_batch(ris_scores_flat, hetero_data['ris'].batch)

            # Candidate-wise score standardization per graph in batch
            counts = ris_mask.sum(dim=-1, keepdim=True).clamp(min=1)
            means = (ris_scores * ris_mask).sum(dim=-1, keepdim=True) / counts
            var = (((ris_scores - means) * ris_mask) ** 2).sum(dim=-1, keepdim=True) / counts
            stds = torch.sqrt(var + 1e-5)
            ris_scores = (ris_scores - means) / stds
            ris_scores[~ris_mask] = -float('inf')

            # BS assignment logits (bilinear, batched)
            dense_ris, _ = to_dense_batch(phi_ris, hetero_data['ris'].batch)
            dense_bs, _ = to_dense_batch(phi_bs, hetero_data['bs'].batch)
            transformed = torch.matmul(dense_ris, self.bilinear_W)
            assignment_logits = torch.bmm(transformed, dense_bs.transpose(1, 2))
            assignment_logits[~ris_mask] = -float('inf')

            # Critic (budget-conditioned)
            ris_pooled = global_mean_pool(h_ris_final.detach(), hetero_data['ris'].batch)
            bs_pooled = global_mean_pool(h_bs.detach(), hetero_data['bs'].batch)
            global_context = ris_pooled + bs_pooled
            global_context = torch.cat([global_context, budget_norm.view(-1, 1)], dim=-1)
            state_values = self.value_head(global_context)

            return ris_scores, assignment_logits, state_values


    def sample_action(
        self,
        ris_scores,
        assignment_logits,
        valid_bs_mask,
        K,
        deterministic=False,
        beta=1.0,
        reach_context=None,
    ):
        """
        Two-stage action selection:
          Stage 1: Select K RISs via dynamic beta-weighted Plackett-Luce sampling on ris_scores
          Stage 2: Assign each selected RIS to a valid BS. This is sampled during
                   training, so the bilinear head receives a policy-gradient signal;
                   it is an argmax during deterministic evaluation.

        Args:
            ris_scores: (N_ris,) activation scores from score_head
            assignment_logits: (N_ris, N_bs) BS matching scores from bilinear head
            valid_bs_mask: (N_ris, N_bs) connectivity (tensor, numpy, or sparse)
            K: number of RISs to select
            deterministic: if True, take top-K instead of sampling
            beta: weighting factor for marginal unserved user reach
            reach_context: optional dict with 'initial_p_u', 'delta_p_u', 'p_threshold'

        Returns:
            selected_ris: (K_eff,) tensor of selected RIS indices (in selection order)
            actions: list of (ris_idx, bs_idx) tuples for environment
            log_prob: scalar joint log-probability (None if deterministic)
            entropy: scalar entropy approximation (None if deterministic)
            selection_log_prob: scalar PL selection log-probability
            assignment_log_prob: scalar matching log-probability
            reach_vectors: list of (N_ris,) reach boost tensors per step
            diagnostics: dict with beta and score statistics
        """
        import numpy as np
        device = ris_scores.device
        valid_bs = _to_mask_2d(valid_bs_mask, device)  # (N_ris, N_bs)

        # Only RISs with at least one connected BS can be selected
        has_any_bs = valid_bs.any(dim=1)  # (N_ris,)
        base_scores = ris_scores.clone()
        base_scores[~has_any_bs] = -float('inf')
        K_eff = min(K, has_any_bs.sum().item())

        empty_diag = {
            'mean_gnn_score': 0.0,
            'mean_reach_boost': 0.0,
            'redundant_selections_pct': 0.0,
            'beta': beta,
        }

        if K_eff == 0:
            empty = torch.tensor([], dtype=torch.long, device=device)
            if deterministic:
                return empty, [], None, None, None, None, [], empty_diag
            zero = torch.zeros((), dtype=ris_scores.dtype, device=device)
            return empty, [], zero, zero, zero, zero, [], empty_diag

        # Prepare reach tracking if reach_context is available
        user_snr = None
        delta_snr_u = None
        delta_snr_u_bs = None
        snr_thresh = None
        if reach_context is not None and beta > 0.0:
            user_snr = reach_context.get('initial_snr_u', reach_context.get('initial_p_u')).clone()
            delta_snr_u = reach_context.get('delta_snr_u', reach_context.get('delta_p_u'))
            delta_snr_u_bs = reach_context.get('delta_snr_u_bs')
            snr_thresh = reach_context.get('snr_threshold', reach_context.get('p_threshold'))

        if K_eff == 0:
            empty = torch.tensor([], dtype=torch.long, device=device)
            if deterministic:
                return empty, [], None, None, None, None, [], [], empty_diag
            zero = torch.zeros((), dtype=ris_scores.dtype, device=device)
            return empty, [], zero, zero, zero, zero, [], [], empty_diag

        selected_ris = []
        selection_log_prob = torch.zeros((), dtype=ris_scores.dtype, device=device)
        remaining = has_any_bs.clone()
        reach_vectors = []
        chosen_mu = []

        # Stage 1: Plackett-Luce RIS selection with dynamic marginal reach
        for _ in range(K_eff):
            masked_scores = base_scores.clone()
            masked_scores[~remaining] = -float('inf')

            if user_snr is not None:
                # Continuous smooth marginal coverage gain across all users in terms of SNR.
                kappa = 2.0
                snr_diff_before = (user_snr - snr_thresh) / snr_thresh
                sig_before = torch.sigmoid(kappa * snr_diff_before).unsqueeze(1)
                snr_diff_after = (user_snr.unsqueeze(1) + delta_snr_u - snr_thresh) / snr_thresh
                sig_after = torch.sigmoid(kappa * snr_diff_after)
                marginal_gain = (sig_after - sig_before).clamp(min=0.0).sum(dim=0)  # (N_ris,)
                reach_boost = torch.log1p(marginal_gain)
                masked_scores = masked_scores + beta * reach_boost
                reach_vectors.append(reach_boost.detach().clone())
            else:
                zero_reach = torch.zeros_like(base_scores)
                reach_vectors.append(zero_reach)

            log_softmax = F.log_softmax(masked_scores, dim=-1)

            if deterministic:
                idx = masked_scores.argmax()
            else:
                dist = torch.distributions.Categorical(logits=masked_scores)
                idx = dist.sample()
                selection_log_prob = selection_log_prob + log_softmax[idx]

            selected_ris.append(idx)
            remaining[idx] = False

            if user_snr is not None:
                user_snr = user_snr + delta_snr_u[:, idx]
                chosen_mu.append(marginal_gain[idx].item())

        selected_ris = torch.stack(selected_ris)

        # Entropy approximation: valid initial distribution
        if deterministic:
            entropy = None
        else:
            valid_scores = base_scores[has_any_bs]
            entropy = torch.distributions.Categorical(logits=valid_scores).entropy()

        # Stage 2: Dynamic Marginal BS assignment (preventing cluster saturation on single BS)
        actions = []
        assignment_log_prob = torch.zeros((), dtype=ris_scores.dtype, device=device)
        bs_reach_vectors = []
        user_snr_bs = user_snr.clone() if user_snr is not None else None

        for r_idx in selected_ris:
            r = r_idx.item()
            bs_logits = assignment_logits[r].clone()
            bs_logits[~valid_bs[r]] = -float('inf')

            if delta_snr_u_bs is not None and beta > 0.0:
                kappa = 2.0
                candidate_delta = delta_snr_u_bs[:, r, :]  # (Nue, Nbs)
                snr_diff_before_bs = (user_snr_bs - snr_thresh) / snr_thresh
                sig_before_bs = torch.sigmoid(kappa * snr_diff_before_bs).unsqueeze(1)
                snr_diff_after_bs = (user_snr_bs.unsqueeze(1) + candidate_delta - snr_thresh) / snr_thresh
                sig_after_bs = torch.sigmoid(kappa * snr_diff_after_bs)
                marginal_gain_bs = (sig_after_bs - sig_before_bs).clamp(min=0.0).sum(dim=0)  # (Nbs,)
                bs_boost = torch.log1p(marginal_gain_bs)
                bs_logits = bs_logits + beta * bs_boost
                bs_reach_vectors.append(bs_boost.detach().clone())
            else:
                bs_reach_vectors.append(torch.zeros_like(bs_logits))

            if deterministic:
                bs_idx = bs_logits.argmax().item()
            else:
                bs_dist = torch.distributions.Categorical(logits=bs_logits)
                sampled_bs = bs_dist.sample()
                assignment_log_prob = assignment_log_prob + bs_dist.log_prob(sampled_bs)
                bs_idx = sampled_bs.item()
            actions.append((r, bs_idx))

            if delta_snr_u_bs is not None and beta > 0.0:
                user_snr_bs = user_snr_bs + candidate_delta[:, bs_idx]

        # Diagnostics for beta and score balancing
        mean_gnn = float(base_scores[has_any_bs].abs().mean().item()) if has_any_bs.any() else 0.0
        if chosen_mu:
            # Redundant if marginal smooth gain is negligible (< 0.05 user-equivalent)
            redundant_pct = float(sum(1 for m in chosen_mu if m < 0.05) / len(chosen_mu) * 100.0)
            mean_boost = float(np.mean([beta * np.log1p(m) for m in chosen_mu]))
        else:
            redundant_pct = 0.0
            mean_boost = 0.0

        diagnostics = {
            'mean_gnn_score': mean_gnn,
            'mean_reach_boost': mean_boost,
            'redundant_selections_pct': redundant_pct,
            'beta': beta,
        }

        if deterministic:
            return selected_ris, actions, None, None, None, None, reach_vectors, bs_reach_vectors, diagnostics

        log_prob = selection_log_prob + assignment_log_prob
        return (
            selected_ris, actions, log_prob, entropy,
            selection_log_prob, assignment_log_prob,
            reach_vectors, bs_reach_vectors, diagnostics
        )


    def evaluate_actions_batch(
        self,
        ris_scores,
        assignment_logits,
        selected_ris_list,
        actions_list,
        selectable_ris_masks,
        valid_bs_masks,
        reach_vectors_list=None,
        bs_reach_vectors_list=None,
        beta=1.0,
    ):
        """
        Compute Plackett-Luce log-probabilities and entropy for a batch of stored selections.
        Used during PPO mini-batch updates.

        Args:
            ris_scores: (B, max_N_ris) padded scores (-inf for padding nodes)
            assignment_logits: (B, max_N_ris, max_N_bs) bilinear BS scores
            selected_ris_list: list of B tensors, each (K_i,) with selected RIS indices
            actions_list: list of B ordered ``(ris_idx, bs_idx)`` action lists
            selectable_ris_masks: list of B masks for RISs with a valid BS link
            valid_bs_masks: list of B ``(N_ris, N_bs)`` connectivity masks
            reach_vectors_list: list of B lists of reach boost vectors (each shape (max_N_ris,))
            bs_reach_vectors_list: list of B lists of BS reach boost vectors (each shape (max_N_bs,))
            beta: reach weighting factor

        Returns:
            log_probs: (B,) joint action log-probabilities under current policy
            selection_log_probs: (B,) PL-only log-probabilities
            assignment_log_probs: (B,) BS-assignment-only log-probabilities
            entropies: (B,) entropy approximations
        """
        B = ris_scores.shape[0]
        device = ris_scores.device
        log_probs = []
        selection_log_probs = []
        assignment_log_probs = []
        entropies = []

        for i in range(B):
            scores_i = ris_scores[i]
            padding_mask = torch.isfinite(scores_i)
            selectable_mask = _to_mask_2d(selectable_ris_masks[i], device).reshape(-1)
            valid_mask = padding_mask.clone()
            valid_mask[:selectable_mask.numel()] &= selectable_mask
            selected_i = selected_ris_list[i]
            K_i = len(selected_i)

            if K_i == 0:
                log_probs.append(torch.tensor(0.0, device=device))
                selection_log_probs.append(torch.tensor(0.0, device=device))
                assignment_log_probs.append(torch.tensor(0.0, device=device))
                entropies.append(torch.tensor(0.0, device=device))
                continue

            # Compute PL log-prob by replaying the selection order with matching reach boosts
            remaining = valid_mask.clone()
            selection_lp = torch.zeros((), dtype=ris_scores.dtype, device=device)

            reaches_i = reach_vectors_list[i] if reach_vectors_list is not None else None

            for k in range(K_i):
                masked = scores_i.clone()
                masked[~remaining] = -float('inf')
                if reaches_i is not None and k < len(reaches_i) and beta > 0.0:
                    r_k = reaches_i[k].to(device)
                    if r_k.numel() <= masked.numel():
                        masked[:r_k.numel()] = masked[:r_k.numel()] + beta * r_k
                    else:
                        masked = masked + beta * r_k[:masked.numel()]
                log_softmax = F.log_softmax(masked, dim=-1)
                selection_lp = selection_lp + log_softmax[selected_i[k]]
                remaining[selected_i[k]] = False

            # Entropy approximation and Stage 2 matching log-probs with dynamic BS boost replay
            valid_scores = scores_i[valid_mask]
            entropy_terms = [torch.distributions.Categorical(logits=valid_scores).entropy()]
            valid_bs_i = _to_mask_2d(valid_bs_masks[i], device)
            assignment_lp = torch.zeros((), dtype=ris_scores.dtype, device=device)
            bs_reaches_i = bs_reach_vectors_list[i] if bs_reach_vectors_list is not None else None

            for step_k, (r, b) in enumerate(actions_list[i]):
                bs_logits = assignment_logits[i, r].clone()
                bs_logits[~valid_bs_i[r]] = -float('inf')
                if bs_reaches_i is not None and step_k < len(bs_reaches_i) and beta > 0.0:
                    bs_logits = bs_logits + beta * bs_reaches_i[step_k].to(device)
                bs_dist = torch.distributions.Categorical(logits=bs_logits)
                assignment_lp = assignment_lp + bs_dist.log_prob(torch.as_tensor(b, device=device))
                entropy_terms.append(bs_dist.entropy())
            ent = torch.stack(entropy_terms).mean()
            selection_log_probs.append(selection_lp)
            assignment_log_probs.append(assignment_lp)
            log_probs.append(selection_lp + assignment_lp)
            entropies.append(ent)

        return (
            torch.stack(log_probs),
            torch.stack(selection_log_probs),
            torch.stack(assignment_log_probs),
            torch.stack(entropies),
        )
