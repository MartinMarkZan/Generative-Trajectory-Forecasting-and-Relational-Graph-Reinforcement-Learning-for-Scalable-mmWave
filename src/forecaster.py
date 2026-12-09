import os

import torch
import torch.nn as nn
import torch.nn.functional as F


def load_forecaster(config: dict, device: torch.device = None):
    """Instantiates and loads trained weights for trajectory forecaster."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    H = config["H"]
    forecast_mode = config["forecast_mode"].lower()

    if forecast_mode == "rnn":
        model = RNNForecaster(
            in_features=4,
            hidden_dim=config["hidden_dim"],
            out_horizon=H,
            num_layers=1,
            rnn_type="GRU"
        ).to(device)
    elif forecast_mode == "cvae":
        model = CVAEForecaster(
            in_features=4,
            hidden_dim=config["hidden_dim"],
            latent_dim=config["hidden_dim"],
            out_horizon=H,
            num_samples=20
        ).to(device)
    else:
        raise ValueError(f"Unsupported forecast_mode '{forecast_mode}'. Expected 'rnn' or 'cvae'.")

    # Automatically resolve default forecaster path if not provided
    model_path = config.get("forecaster_path") or f"forecaster/{forecast_mode}.pth"
    if os.path.exists(model_path):
        state_dict = torch.load(model_path, map_location=device)
        filtered_sd = {
            k: v for k, v in state_dict.items()
            if k in model.state_dict() and v.shape == model.state_dict()[k].shape
        }
        model.load_state_dict(filtered_sd, strict=False)
        model.eval()
    else:
        raise FileNotFoundError(f"Forecaster checkpoint not found at '{model_path}'.")

    return model


class RNNForecaster(nn.Module):
    """
    Sequence-to-Sequence RNN Trajectory Forecaster (GRU / LSTM).
    Encodes history window W of [x, y, vx, vy] and decodes future horizon H of [x, y].
    """
    def __init__(
        self, 
        in_features: int = 4, 
        hidden_dim: int = 32, 
        out_horizon: int = 5, 
        num_layers: int = 1, 
        rnn_type: str = "GRU"
    ):
        super().__init__()
        self.out_horizon = out_horizon
        self.hidden_dim = hidden_dim
        self.rnn_type = rnn_type.upper()

        # Encoder Sequence Model
        if self.rnn_type == "GRU":
            self.encoder = nn.GRU(in_features, hidden_dim, num_layers=num_layers, batch_first=True)
            self.decoder_cell = nn.GRUCell(2, hidden_dim)
        else:
            self.encoder = nn.LSTM(in_features, hidden_dim, num_layers=num_layers, batch_first=True)
            self.decoder_cell = nn.LSTMCell(2, hidden_dim)

        # Output projection for spatial displacement [delta_x, delta_y]
        self.out_proj = nn.Linear(hidden_dim, 2)

    def forward(self, x_hist: torch.Tensor) -> torch.Tensor:
        """
        Parameters:
            x_hist: Tensor of shape (batch_size, W, in_features)
        Returns:
            x_pred: Tensor of shape (batch_size, H, 2) containing absolute future [x, y] coordinates
        """
        
        # Encode trajectory history into latent context vector
        _, hidden = self.encoder(x_hist)
        
        if self.rnn_type == "LSTM":
            h_t, c_t = hidden[0][-1], hidden[1][-1]
        else:
            h_t = hidden[-1]

        # Autoregressive decoding over horizon H using relative displacement offsets
        preds = []
        curr_pos = x_hist[:, -1, :2]  # Start from last known [x, y] coordinate

        for _ in range(self.out_horizon):
            if self.rnn_type == "LSTM":
                h_t, c_t = self.decoder_cell(curr_pos, (h_t, c_t))
            else:
                h_t = self.decoder_cell(curr_pos, h_t)

            delta_pos = self.out_proj(h_t)
            curr_pos = curr_pos + delta_pos  # Accumulate predicted step
            preds.append(curr_pos.unsqueeze(1))

        return torch.cat(preds, dim=1)


class CVAEForecaster(nn.Module):
    """
    Conditional Variational Autoencoder (CVAE) Trajectory Forecaster.
    Encodes history window W into history context vector c.
    Recognition network predicts Gaussian parameters (mu, log_var) from target Y and context c during training.
    Generative decoder reconstructs multi-modal future trajectories from latent z and context c.
    """
    def __init__(
        self,
        in_features: int = 4,
        hidden_dim: int = 32,
        latent_dim: int = 32,
        out_horizon: int = 5,
        num_samples: int = 20
    ):
        super().__init__()
        self.out_horizon = out_horizon
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.num_samples = num_samples

        self.history_encoder = nn.GRU(in_features, hidden_dim, batch_first=True)

        target_dim = out_horizon * 2
        self.recognition_net = nn.Sequential(
            nn.Linear(hidden_dim + target_dim, hidden_dim),
            nn.ReLU()
        )
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_log_var = nn.Linear(hidden_dim, latent_dim)

        self.decoder_init = nn.Sequential(
            nn.Linear(hidden_dim + latent_dim, hidden_dim),
            nn.Tanh()
        )
        self.decoder_cell = nn.GRUCell(2, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, 2)

    def decode_trajectory(self, context: torch.Tensor, z: torch.Tensor, curr_pos: torch.Tensor) -> torch.Tensor:
        """
        Decodes future relative offsets and accumulates predicted spatial coordinates over horizon H.
        """
        decoder_h = self.decoder_init(torch.cat([context, z], dim=-1))
        preds = []
        pos = curr_pos

        for _ in range(self.out_horizon):
            decoder_h = self.decoder_cell(pos, decoder_h)
            delta_pos = self.out_proj(decoder_h)
            pos = pos + delta_pos
            preds.append(pos.unsqueeze(1))

        return torch.cat(preds, dim=1)

    def forward(self, x_hist: torch.Tensor, y_target: torch.Tensor = None):
        """
        Forward pass handling training and inference modes.
        When y_target is provided, computes training reconstruction and latent Gaussian parameters.
        When y_target is None, samples M latent noise vectors and computes sample mean and standard deviation.
        """
        if y_target is not None:
            _, hidden = self.history_encoder(x_hist)
            context = hidden[-1]
            curr_pos = x_hist[:, -1, :2]

            batch_size = x_hist.size(0)
            y_flat = y_target.reshape(batch_size, -1)
            rec_input = torch.cat([context, y_flat], dim=-1)
            rec_feat = self.recognition_net(rec_input)
            mu = self.fc_mu(rec_feat)
            log_var = self.fc_log_var(rec_feat)

            std = torch.exp(0.5 * log_var)
            eps = torch.randn_like(std)
            z = mu + eps * std

            pred_y = self.decode_trajectory(context, z, curr_pos)
            return pred_y, mu, log_var
        else:
            return self.predict(x_hist)

    def predict(self, x_hist: torch.Tensor, num_samples: int = None):
        """
        Generates candidate trajectory samples from latent noise and computes spatial mean and standard deviation.
        """
        if num_samples is None:
            num_samples = self.num_samples

        batch_size = x_hist.size(0)
        _, hidden = self.history_encoder(x_hist)
        context = hidden[-1]
        curr_pos = x_hist[:, -1, :2]

        context_exp = context.repeat_interleave(num_samples, dim=0)
        curr_pos_exp = curr_pos.repeat_interleave(num_samples, dim=0)

        z = torch.randn((batch_size * num_samples, self.latent_dim), device=x_hist.device)
        sample_preds = self.decode_trajectory(context_exp, z, curr_pos_exp)

        sample_preds = sample_preds.view(batch_size, num_samples, self.out_horizon, 2)
        preds_mean = sample_preds.mean(dim=1)
        preds_std = sample_preds.std(dim=1)

        return preds_mean, preds_std


def cvae_loss_function(pred_y: torch.Tensor, target_y: torch.Tensor, mu: torch.Tensor, log_var: torch.Tensor, beta: float = 1e-3):
    """
    Joint ELBO loss function combining coordinate MSE reconstruction and KL divergence.
    """
    recon_loss = F.mse_loss(pred_y, target_y, reduction="mean")
    kl_loss = -0.5 * torch.mean(1.0 + log_var - mu.pow(2) - log_var.exp())
    total_loss = recon_loss + beta * kl_loss
    return total_loss, recon_loss, kl_loss
