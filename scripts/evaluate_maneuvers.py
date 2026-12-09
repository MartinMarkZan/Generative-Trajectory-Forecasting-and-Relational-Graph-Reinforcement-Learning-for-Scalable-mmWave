import os
import torch
import numpy as np
from src.environment import RISEnvironment
from src.forecaster import load_forecaster
from src.utils import load_config

def evaluate_maneuver_errors():
    config = load_config('scripts/config.yaml')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    H = config.get('H', 10)
    
    # Load RNN
    config['forecast_mode'] = 'rnn'
    rnn_model = load_forecaster(config, device=device)
    
    # Load CVAE
    config['forecast_mode'] = 'cvae'
    cvae_model = load_forecaster(config, device=device)

    env = RISEnvironment(config)
    scale_m = torch.tensor([env.dx * env.Nx, env.dy * env.Ny], dtype=torch.float32, device=device)
    steps = torch.arange(1, H + 1, dtype=torch.float32, device=device).unsqueeze(0).unsqueeze(-1)

    errors = {
        'straight': {'cv': [], 'rnn': [], 'cvae': []},
        'turn':     {'cv': [], 'rnn': [], 'cvae': []},
        'uturn':    {'cv': [], 'rnn': [], 'cvae': []},
        'all':      {'cv': [], 'rnn': [], 'cvae': []},
    }

    test_seeds = [10_000_000 + i for i in range(3)]
    
    with torch.no_grad():
        for seed in test_seeds:
            env.reset(seed=seed, max_active_ris=config['max_active_ris'], device=device)
            # The history buffer already has W frames!
            # Shape of ue_history_buffer: list of W arrays of shape (Nue, 4)
            obs = np.stack(env.ue_history_buffer, axis=1) # (Nue, W, 4)
            obs_t = torch.tensor(obs, dtype=torch.float32, device=device)
            turn_types = env.ue_turn_types[0]

            # Collect ground truth future for H frames
            future_pos = []
            for _ in range(H):
                env.advance_time_frame(return_graph=False, device=device)
                future_pos.append(env.ue_coords[0].copy())
                
            # (H, Nue, 2) -> (Nue, H, 2)
            gt_m = torch.tensor(np.array(future_pos), dtype=torch.float32, device=device).permute(1, 0, 2)
            
            # CV Prediction in meters
            p0 = obs_t[:, -1, :2] * scale_m
            v0 = obs_t[:, -1, 2:] * scale_m
            cv_pred_m = p0.unsqueeze(1) + steps * v0.unsqueeze(1)
            cv_err = torch.norm(cv_pred_m - gt_m, dim=-1).mean(dim=-1).cpu().numpy()
            
            # RNN Prediction
            rnn_pred_norm = rnn_model(obs_t)
            rnn_pred_m = rnn_pred_norm * scale_m
            rnn_err = torch.norm(rnn_pred_m - gt_m, dim=-1).mean(dim=-1).cpu().numpy()
            
            # CVAE Prediction (Mean of samples)
            cvae_pred_norm, _ = cvae_model(obs_t)
            cvae_pred_m = cvae_pred_norm * scale_m
            cvae_err = torch.norm(cvae_pred_m - gt_m, dim=-1).mean(dim=-1).cpu().numpy()
            
            for u in range(len(turn_types)):
                m_type = turn_types[u] if turn_types[u] in ['straight', 'turn', 'uturn'] else 'turn'
                errors[m_type]['cv'].append(cv_err[u])
                errors[m_type]['rnn'].append(rnn_err[u])
                errors[m_type]['cvae'].append(cvae_err[u])
                
                errors['all']['cv'].append(cv_err[u])
                errors['all']['rnn'].append(rnn_err[u])
                errors['all']['cvae'].append(cvae_err[u])

    print("\n=== AVERAGE DISPLACEMENT ERROR (ADE) IN METERS ACROSS MANEUVERS (H=10s) ===")
    print(f"{'Maneuver Type':<24} | {'CV':<10} | {'RNN':<10} | {'CVAE':<10}")
    print("-" * 62)
    for m in ['straight', 'turn', 'uturn', 'all']:
        cv_m = np.mean(errors[m]['cv'])
        rnn_m = np.mean(errors[m]['rnn'])
        cvae_m = np.mean(errors[m]['cvae'])
        name = "Straight Cruising" if m == 'straight' else ("90° Intersection Turn" if m == 'turn' else ("U-Turn Maneuver" if m == 'uturn' else "Full Fleet Average"))
        print(f"{name:<24} | {cv_m:<10.1f} | {rnn_m:<10.1f} | {cvae_m:<10.1f}")

if __name__ == '__main__':
    evaluate_maneuver_errors()
