import numpy as np
from typing import List, Union
import torch
import yaml


_SPECTRUM_CACHE = {}


def batch_correlated_field_fft(
    Nx: int, Ny: int, dx: float, dy: float, dcorr: float, batch_size: int, device=None
) -> torch.Tensor:
    """Generate correlated Gaussian random fields using FFT method on GPU/CPU in a single batch.
    
    Returns:
        torch.Tensor of shape (Nx, Ny, batch_size) on the specified device.
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    elif isinstance(device, str):
        device = torch.device(device)

    # Cache shaped spectrum per geometry & device
    cache_key = (Nx, Ny, dx, dy, dcorr, str(device))
    if cache_key in _SPECTRUM_CACHE:
        sqrt_S = _SPECTRUM_CACHE[cache_key]
    else:
        kx = (2 * np.pi / (Nx * dx)) * torch.cat([torch.arange(0, Nx // 2), torch.arange(-Nx // 2, 0)]).to(device)
        ky = (2 * np.pi / (Ny * dy)) * torch.cat([torch.arange(0, Ny // 2), torch.arange(-Ny // 2, 0)]).to(device)
        KY, KX = torch.meshgrid(ky, kx, indexing='ij')
        K_grid = torch.sqrt(KX**2 + KY**2)
        S = 1.0 / (1.0 + (dcorr * K_grid)**2)**(1.5)
        S[0, 0] = 0.0   # Remove DC (mean)
        sqrt_S = torch.sqrt(S)
        _SPECTRUM_CACHE[cache_key] = sqrt_S

    # Generate all noise fields at once: shape (batch_size, Ny, Nx)
    W = (torch.randn(batch_size, Ny, Nx, device=device) + 1j * torch.randn(batch_size, Ny, Nx, device=device)) / np.sqrt(2)
    # Spectral shaping & 2D inverse FFT
    Z = torch.real(torch.fft.ifft2(sqrt_S * W))
    
    # Normalize per slice
    Z = Z - Z.mean(dim=(-2, -1), keepdim=True)
    Z = Z / (Z.std(dim=(-2, -1), keepdim=True) + 1e-8)
    
    # Return shape (Nx, Ny, batch_size) directly as a PyTorch Tensor
    return Z.permute(2, 1, 0).contiguous()



def umi_pathloss(fc: float, d_m: np.ndarray, isLOS: np.ndarray, los_only: bool) -> np.ndarray:
    """
    UMi pathloss model (3GPP TR 38.901).
    
    Parameters:
        fc : Carrier frequency in GHz.
        d_m : Distance in meters (can be array).
        isLOS : Boolean array indicating LOS/NLOS state.
        los_only : If True, set NLOS pathloss to NaN; if False, use max(LOS, NLOS).

    Returns:
        PL : Pathloss in dB (same shape as d_m).
    """
    assert fc > 0, "Carrier frequency must be positive."
    assert np.all(d_m > 0), "Distances must be positive."

    PL_LOS = 32.4 + 21 * np.log10(d_m) + 20 * np.log10(fc)
    PL_NLOS = 22.4 + 35.3 * np.log10(d_m) + 21.3 * np.log10(fc)

    PL = PL_LOS.copy()

    if los_only:
        PL[~isLOS] = np.nan # Deactivate NLOS-links entirely
    else:
        PL[~isLOS] = np.maximum(PL_LOS[~isLOS], PL_NLOS[~isLOS])

    return PL


def poisson_disk_bs(Lx: float, Ly: float, r: float, Nmax: Union[int, float] = np.inf) -> np.ndarray:
    """
    Simple Poisson disk sampling in 2D rectangle. Spatial distribution of 
    points with minimum distance between them.

    Parameters:
        Lx : Region size, X-axis (meters).
        Ly : Region size, Y-axis (meters).
        r : Minimum distance between points (meters).
        Nmax : Maximum number of points to generate (optional).

    Returns:
        pts : Array of shape (N, 2) with point coordinates.
    """
    pts: List[np.ndarray] = []
    max_trials = int(1e6)
    trials = 0

    while len(pts) < Nmax and trials < max_trials:
        cand = np.array([Lx * np.random.rand(), Ly * np.random.rand()])

        if len(pts) == 0:
            pts.append(cand)
        else:
            d = np.linalg.norm(np.array(pts) - cand, axis=1)
            if np.all(d >= r):
                pts.append(cand)

        trials += 1

    if trials >= max_trials:
        print("Warning: Stopped early; density may be too high.")

    return np.array(pts)


def load_config(config_path="scripts/config.yaml", args=None):
    """Loads YAML configuration with optional CLI overrides and automatic parameter inference."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    
    if config.get("quick_test"):
        quick_params = config.pop('quick_test_params', {})
        config.update(quick_params)
    
    # CLI Overrides (if passed via argparse or sys.argv)
    if args is not None:
        if getattr(args, 'quick_test', False):
            config['quick_test'] = True
            quick_params = config.pop('quick_test_params', {})
            config.update(quick_params)
        if hasattr(args, 'forecast_mode') and args.forecast_mode is not None:
            config['forecast_mode'] = args.forecast_mode
        if hasattr(args, 'exp_name') and args.exp_name is not None:
            config['log_dir'] = f"runs/{args.exp_name}"
        elif hasattr(args, 'log_dir') and args.log_dir is not None:
            config['log_dir'] = args.log_dir

    # Fallback default if log_dir is not provided in config.yaml or CLI
    if not config.get('log_dir'):
        config['log_dir'] = f"runs/{config.get('forecast_mode', 'default')}"

    # Automatically resolve forecaster_path based on forecast_mode
    mode = config.get("forecast_mode", "none").lower()
    cli_mode_passed = args is not None and getattr(args, 'forecast_mode', None) is not None
    cli_path_passed = args is not None and getattr(args, 'forecaster_path', None) is not None

    if mode in ["rnn", "cvae"]:
        if cli_path_passed:
            config["forecaster_path"] = args.forecaster_path
        elif not config.get("forecaster_path") or cli_mode_passed:
            config["forecaster_path"] = f"forecaster/{mode}.pth"
    else:
        config["forecaster_path"] = None

    return config


def _to_mask_1d(mask, device):
    """Converts a 1D boolean mask (tensor, ndarray, or list) into a torch.Tensor on device."""
    if isinstance(mask, torch.Tensor):
        return mask.to(device=device, dtype=torch.bool)
    return torch.tensor(mask, dtype=torch.bool, device=device)


def _to_mask_2d(mask, device):
    """Converts a 2D connectivity mask (tensor, csr_matrix, list of csr_matrices, or ndarray)
    into a (N_ris, N_bs) torch.Tensor on device."""
    if isinstance(mask, torch.Tensor):
        return mask.to(device=device, dtype=torch.bool)
    if hasattr(mask, 'toarray'):
        return torch.tensor(mask.toarray() == 1, dtype=torch.bool, device=device)
    if isinstance(mask, (list, tuple)) and hasattr(mask[0], 'toarray'):
        return torch.tensor(mask[0].toarray() == 1, dtype=torch.bool, device=device)
    return torch.tensor(np.asarray(mask) == 1, dtype=torch.bool, device=device)

