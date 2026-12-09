import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader, random_split
import numpy as np

from src.environment import RISEnvironment
from src.forecaster import CVAEForecaster, RNNForecaster, cvae_loss_function
from src.utils import load_config


def collect_trajectory_dataset(env: RISEnvironment, num_episodes: int, W: int, H: int):
    """Logs vehicle coordinates across T_max frames and extracts sliding windows [W -> H]."""
    inputs, targets = [], []
    dt = env.dt
    max_x, max_y = env.dx * env.Nx, env.dy * env.Ny

    print(f"--- Collecting Trajectory Dataset ({num_episodes} Episodes) ---", flush=True)
    
    for _ in range(num_episodes):
        env.reset()
        no = 0
        
        pos_history = np.zeros((env.T_max, env.Nue[no], 2))
        pos_history[0] = env.ue_coords[no].copy()

        for t in range(1, env.T_max):
            env.advance_time_frame()
            pos_history[t] = env.ue_coords[no].copy()

        vel_history = np.zeros_like(pos_history)
        vel_history[1:] = (pos_history[1:] - pos_history[:-1]) / dt
        vel_history[0] = vel_history[1]

        norm_pos = pos_history / np.array([max_x, max_y])
        norm_vel = vel_history / np.array([max_x, max_y])
        features = np.concatenate([norm_pos, norm_vel], axis=-1)

        for u in range(env.Nue[no]):
            ue_feats = features[:, u, :]      
            ue_coords = norm_pos[:, u, :]    

            for i in range(env.T_max - W - H + 1):
                inputs.append(ue_feats[i : i + W])
                targets.append(ue_coords[i + W : i + W + H])

    X_tensor = torch.tensor(np.array(inputs), dtype=torch.float32)
    Y_tensor = torch.tensor(np.array(targets), dtype=torch.float32)
    
    return TensorDataset(X_tensor, Y_tensor)


def get_dataset(config, W: int, H: int, force_generate: bool = False):
    """Loads dataset through local symlink, or generates it in the shared directory on first run."""
    dataset_name = f"trajectory_dataset_W{W}_H{H}_{config['forecaster_dataset_size']}.pt"
    local_path = os.path.join("forecaster", dataset_name)
    shared_path = os.path.join("..", "shared_forecaster", dataset_name)

    if os.path.exists(local_path) and not force_generate:
        print(f"Loading cached dataset from {local_path}...", flush=True)
        data_dict = torch.load(local_path)
        return TensorDataset(data_dict["X"], data_dict["Y"])

    # If dataset doesn't exist anywhere yet, generate and save it to shared storage
    save_path = shared_path if os.path.exists("..") else local_path
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    print(f"Generating new trajectory dataset (saving to {save_path})...", flush=True)
    gen_config = config.copy()
    gen_config["forecast_mode"] = "none"

    env = RISEnvironment(gen_config)
    dataset = collect_trajectory_dataset(env, num_episodes=config["forecaster_dataset_size"], W=W, H=H)

    torch.save({"X": dataset.tensors[0], "Y": dataset.tensors[1]}, save_path)
    return dataset


def train_forecaster(force_generate_data: bool = False, args=None):
    config = load_config("scripts/config.yaml", args=args)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    forecast_mode = config["forecast_mode"].lower()

    # Skip training gracefully for baseline modes that do not use a neural forecaster
    if forecast_mode in ["none", "cv"]:
        print(f"Forecast mode '{forecast_mode.upper()}' does not require forecaster training. Skipping.")
        return

    print(f"Training '{forecast_mode.upper()}' Forecaster on device: {device}")

    W = config["H"]
    H = config["H"]
    epochs = config["forecaster_epochs"]
    batch_size = 512
    learning_rate = 1e-3

    patience = 31
    patience_counter = 0

    max_x = config["dx"] * config["Nx"]
    max_y = config["dy"] * config["Ny"]
    scale_m = torch.tensor([max_x, max_y], device=device)

    full_dataset = get_dataset(config, W=W, H=H, force_generate=force_generate_data)

    val_size = int(0.2 * len(full_dataset))
    train_size = len(full_dataset) - val_size
    generator = torch.Generator().manual_seed(101)
    train_dataset, val_dataset = random_split(
        full_dataset, [train_size, val_size], generator=generator
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    if forecast_mode == "rnn":
        model = RNNForecaster(
            in_features=4,
            hidden_dim=config["hidden_dim"],
            out_horizon=H,
            num_layers=1,
            rnn_type="GRU"
        ).to(device)
        criterion = nn.MSELoss()
    elif forecast_mode == "cvae":
        model = CVAEForecaster(
            in_features=4,
            hidden_dim=config["hidden_dim"],
            latent_dim=config["hidden_dim"],
            out_horizon=H,
            num_samples=20
        ).to(device)
    else:
        raise ValueError(f"Invalid forecast_mode '{forecast_mode}'. Expected 'rnn' or 'cvae'.")

    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10
    )

    best_val_loss = float("inf")
    best_val_mae_m = float("inf")
    save_path = config["forecaster_path"]
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    print(f"--- Starting Supervised {forecast_mode.upper()} Forecaster Training ---")
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        train_mae_m = 0.0

        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()

            if forecast_mode == "rnn":
                pred_y = model(batch_x)
                loss = criterion(pred_y, batch_y)
            else:
                pred_y, mu, log_var = model(batch_x, batch_y)
                loss, _, _ = cvae_loss_function(pred_y, batch_y, mu, log_var, beta=1e-3)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * batch_x.size(0)

            with torch.no_grad():
                error_m = torch.norm((pred_y - batch_y) * scale_m, dim=-1)
                train_mae_m += error_m.mean().item() * batch_x.size(0)

        avg_train_loss = train_loss / len(train_dataset)
        avg_train_mae_m = train_mae_m / len(train_dataset)

        model.eval()
        val_loss = 0.0
        val_mae_m = 0.0

        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)

                if forecast_mode == "rnn":
                    pred_y = model(batch_x)
                    loss = criterion(pred_y, batch_y)
                else:
                    # 1. Compute validation ELBO loss WITH ground truth batch_y
                    pred_y_train, mu, log_var = model(batch_x, batch_y)
                    loss, _, _ = cvae_loss_function(pred_y_train, batch_y, mu, log_var, beta=1e-3)

                    # 2. Compute TRUE inference MAE WITHOUT batch_y (sampling z ~ N(0, I))
                    pred_y, _ = model(batch_x)  # Calls model.predict(batch_x) internally

                val_loss += loss.item() * batch_x.size(0)
                error_m = torch.norm((pred_y - batch_y) * scale_m, dim=-1)
                val_mae_m += error_m.mean().item() * batch_x.size(0)

        avg_val_loss = val_loss / len(val_dataset)
        avg_val_mae_m = val_mae_m / len(val_dataset)

        scheduler.step(avg_val_loss)

        if epoch % 5 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:02d}/{epochs:02d} | "
                f"Train Loss: {avg_train_loss:.6f} (MAE: {avg_train_mae_m:.2f} m) | "
                f"Val Loss: {avg_val_loss:.6f} (MAE: {avg_val_mae_m:.2f} m)", flush=True
            )

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_val_mae_m = avg_val_mae_m
            patience_counter = 0
            torch.save(model.state_dict(), save_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping triggered after {epoch} epochs.")
                break

    print(f"\nTraining complete. Best Validation Loss: {best_val_loss:.6f} (MAE: {best_val_mae_m:.2f} m)")
    print(f"Saved best model weights to {save_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train Trajectory Forecaster (RNN or CVAE)")
    parser.add_argument("--forecast_mode", type=str, choices=["none", "cv", "rnn", "cvae"], default=None,
                        help="Forecaster mode ('none', 'cv', 'rnn', 'cvae')")
    parser.add_argument("--force_generate_data", action="store_true",
                        help="Force regeneration of trajectory dataset")
    args = parser.parse_args()
    train_forecaster(force_generate_data=args.force_generate_data, args=args)
