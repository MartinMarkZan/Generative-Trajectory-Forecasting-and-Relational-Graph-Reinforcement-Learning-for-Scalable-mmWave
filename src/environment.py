import warnings
import numpy as np
from scipy.special import erfcinv
from scipy.sparse import csr_matrix
import torch
from torch_geometric.data import HeteroData
from typing import Dict, Any, List
from src.forecaster import load_forecaster
from src.metrics import calculate_smooth_coverage
from src.utils import batch_correlated_field_fft, umi_pathloss, poisson_disk_bs


class RISEnvironment:
    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        self.dx: float = config['dx']
        self.dy: float = config['dy']
        self.Nx: int = config['Nx']
        self.Ny: int = config['Ny']

        self.Nop: int = config['Nop']
        self.Nbs: np.ndarray = np.zeros(self.Nop, dtype=int)

        self.Nris: int = 0
        self.Mris: int = config['Mris']
        self.cluster_gain: float = config['cluster_gain']

        self.Nue: np.ndarray = np.zeros(self.Nop, dtype=int)
        self.uniform_cluster_share: float = config['uniform_cluster_share']
        self.cluster_var: float = config['cluster_var']

        self.sigmaLOS: float = config['sigmaLOS']
        self.sigmaNLOS: float = config['sigmaNLOS']
        self.dcorr: float = config['dcorr']
        self.d_tx: float = config['d_tx']

        self.los_dist_ue: float = config['los_dist_ue']
        self.los_dist_ris: float = config['los_dist_ris']
        self.los_dist_ris_ue: float = config['los_dist_ris_ue']

        self.Kx: int = config['Kx']
        self.Ky: int = config['Ky']

        self.PL_threshold_BU: float = config['PL_threshold_BU']
        self.PL_threshold_RU: float = config['PL_threshold_RU']

        self.fc: float = config['fc']

        self.kappa: float = config['kappa']

        # State variables
        self.bs_coords: List[np.ndarray] = []
        self.ris_coords: np.ndarray = np.array([])
        self.ue_coords: List[np.ndarray] = []

        # LOS state variables (boolean matrices)
        self.isLOS_bs_ue: List[np.ndarray] = []
        self.isLOS_bs_ris: List[np.ndarray] = []
        self.isLOS_ue_ris: List[np.ndarray] = []

        # Pathloss variables
        self.PL_bs_ue: List[np.ndarray] = []
        self.PL_bs_ris: List[np.ndarray] = []
        self.PL_ue_ris: List[np.ndarray] = []
        
        # Graph matrices
        self.A_BU: List[csr_matrix] = []
        self.A_BR: List[csr_matrix] = []
        self.A_RU: List[csr_matrix] = []
        
        # Mobility parameters
        self.T_max: int = config['T_max']
        self.dt: float = config['dt']
        self.H: int = config['H']
        self.v_ue_min: float = config['v_ue_min']
        self.v_ue_max: float = config['v_ue_max']
        self.street_grid_spacing: float = config['street_grid_spacing']

        # Advanced Speed & Turn Parameters
        self.decel_dist: float = 20.0     # Deceleration distance before intersection (meters)
        self.v_turn_min: float = 4.0      # Min turn speed for left/right turns (m/s)
        self.v_turn_max: float = 5.0      # Max turn speed for left/right turns (m/s)
        self.v_uturn: float = 2.0         # Speed for U-turns (m/s)

        # Dynamic mobility state tracking
        self.current_time_frame = 0
        self.ue_waypoints = []
        self.ue_speeds = []               # Current dynamic speed v(t)
        self.ue_cruise_speeds = []        # Target cruising speed v_cruise
        self.ue_target_wp_speeds = []     # Target speed at waypoint (v_cruise, v_turn, or v_uturn)
        self.ue_prev_directions = []      # Direction vector of current movement segment
        self.ue_turn_types = []           # Planned turn type ('straight', 'turn', 'uturn')

        # Forecast Mode & Model Initialization
        self.ue_history_buffer = []       # Internal History Buffer (stores past W normalized UE features)
        self.forecast_mode = config["forecast_mode"].lower()
        self.forecaster = None

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.forecast_mode in ["rnn", "cvae"]:
            self.forecaster = load_forecaster(config, device=self.device)

        # Derived parameters
        self.area: float = (self.dx * self.Nx) * (self.dy * self.Ny)
        self.P_linear = 10**((config["Ps"] - 30) / 10)  # Linear power
        self.sigma_n2 = 10**((config["N0"] + 10 * np.log10(config["Bs"]) + config["F"] - 30)/10)  # Linear noise power
        self.SNR_threshold_linear = 10**(config["SNR_threshold_db"] / 10)  # Linear SNR threshold


    def _generate_geometry(self) -> None:
        """Place BSs, RISs, and UEs according to Poisson densities and cluster models."""
        # Base Stations
        for no in range(self.Nop):
            # Nbs[no] = np.random.poisson(lambdaBS * area) # Use this to generate random BS numbers
            self.Nbs[no] = self.config['Nbs_per_op']
            rmin = min(self.Nx * self.dx, self.Ny * self.dy) / np.sqrt(1.5 * self.Nbs[no])
            pts = poisson_disk_bs(self.Nx * self.dx, self.Ny * self.dy, rmin, self.Nbs[no])
            self.bs_coords.append(pts)

        # RIS
        self.Nris = np.random.poisson(self.config['lambdaRIS'] * self.area) # Number of RISs in the area
        self.ris_coords = np.column_stack([
            np.random.rand(self.Nris) * self.dx * self.Nx, 
            np.random.rand(self.Nris) * self.dy * self.Ny
        ])

        # UEs
        # Available grid intersection coordinates inside ROI
        grid_s = self.street_grid_spacing
        valid_x = np.arange(0, self.dx * self.Nx + 1e-5, grid_s)
        valid_y = np.arange(0, self.dy * self.Ny + 1e-5, grid_s)

        # Re-initialize state lists
        self.ue_coords, self.ue_waypoints, self.ue_speeds = [], [], []
        self.ue_cruise_speeds, self.ue_target_wp_speeds = [], []
        self.ue_prev_directions, self.ue_turn_types = [], []
        
        for no in range(self.Nop):
            self.Nue[no] = np.random.poisson(self.config['lambdaUE'] * self.area)
            
            rand_x_idx = np.random.randint(0, len(valid_x), size=self.Nue[no])
            rand_y_idx = np.random.randint(0, len(valid_y), size=self.Nue[no])
            intersection_coords = np.column_stack([valid_x[rand_x_idx], valid_y[rand_y_idx]])
            self.ue_coords.append(intersection_coords)

            cruise_speeds = np.random.uniform(self.v_ue_min, self.v_ue_max, size=self.Nue[no])
            self.ue_cruise_speeds.append(cruise_speeds)
            self.ue_speeds.append(cruise_speeds.copy())  # Initial speed starts at cruise

            waypoints = np.zeros_like(intersection_coords)
            target_wp_speeds = np.zeros(self.Nue[no])
            prev_dirs = np.zeros_like(intersection_coords)
            turn_types = []

            for u in range(self.Nue[no]):
                wp, p_dir, t_type = self._sample_next_grid_waypoint(intersection_coords[u])
                waypoints[u] = wp
                prev_dirs[u] = p_dir
                turn_types.append(t_type)
                target_wp_speeds[u] = self._sample_target_speed(cruise_speeds[u], t_type)

            self.ue_waypoints.append(waypoints)
            self.ue_target_wp_speeds.append(target_wp_speeds)
            self.ue_prev_directions.append(prev_dirs)
            self.ue_turn_types.append(turn_types)


    def _sample_next_grid_waypoint(self, current_pos: np.ndarray, prev_dir: np.ndarray = None):
        """
        Samples a target waypoint strictly 1 grid block ahead along orthogonal street corridors.
        Turn Probabilities: Straight 50%, Right 25%, Left 20%, U-Turn 5%.
        """
        grid_s = self.street_grid_spacing
        max_x = self.dx * self.Nx
        max_y = self.dy * self.Ny

        # Initial spawn case (random cardinal direction, 1 grid step)
        if prev_dir is None:
            cardinals = [np.array([1.0, 0.0]), np.array([-1.0, 0.0]), np.array([0.0, 1.0]), np.array([0.0, -1.0])]
            np.random.shuffle(cardinals)
            for chosen_dir in cardinals:
                target = current_pos + chosen_dir * grid_s
                if 0.0 <= target[0] <= max_x and 0.0 <= target[1] <= max_y:
                    return target, chosen_dir, 'straight'
            return current_pos, cardinals[0], 'straight'

        # Relative directions (1-block grid steps)
        d_straight = prev_dir
        d_right = np.array([prev_dir[1], -prev_dir[0]])
        d_left = np.array([-prev_dir[1], prev_dir[0]])
        d_uturn = -prev_dir

        options = [
            (d_straight, 0.50, 'straight'),
            (d_right,    0.25, 'turn'),
            (d_left,     0.20, 'turn'),
            (d_uturn,    0.05, 'uturn')
        ]

        valid_options = []
        valid_probs = []

        for d_vec, prob, turn_type in options:
            target = current_pos + d_vec * grid_s  # Fixed 1-block move
            if 0.0 <= target[0] <= max_x and 0.0 <= target[1] <= max_y:
                valid_options.append((target, d_vec, turn_type))
                valid_probs.append(prob)

        # Safety boundary fallback (forced U-turn if trapped at edge)
        if len(valid_options) == 0:
            target = current_pos + d_uturn * grid_s
            return target, d_uturn, 'uturn'

        valid_probs = np.array(valid_probs) / np.sum(valid_probs)
        chosen_idx = np.random.choice(len(valid_options), p=valid_probs)
        return valid_options[chosen_idx]


    def _sample_target_speed(self, cruise_speed: float, turn_type: str) -> float:
        """
        Computes target speed for a street segment relative to the driver's base cruise speed.
        Sampled ONCE whenever a new waypoint is selected at an intersection.
        """
        if turn_type == 'straight':
            # Block-to-block cruising fluctuation around base cruise speed
            noise = np.random.normal(0, 0.5)
            return float(np.maximum(2.0, cruise_speed + noise))
        elif turn_type == 'turn':
            # 90-degree turn deceleration (35% cruise speed + turn variation)
            noise = np.random.normal(0, 0.3)
            return float(np.maximum(1.0, 0.35 * cruise_speed + noise))
        else:  # 'uturn'
            # 180-degree U-turn deceleration (15% cruise speed + tight maneuver variation)
            noise = np.random.normal(0, 0.2)
            return float(np.maximum(0.5, 0.15 * cruise_speed + noise))
        

    def update_user_mobility(self, no: int = 0) -> None:
        """Updates user positions along street corridors with turn deceleration profiles."""
        positions = self.ue_coords[no].copy()
        waypoints = self.ue_waypoints[no].copy()
        curr_speeds = self.ue_speeds[no].copy()
        cruise_speeds = self.ue_cruise_speeds[no]
        target_wp_speeds = self.ue_target_wp_speeds[no]
        prev_dirs = self.ue_prev_directions[no].copy()
        turn_types = self.ue_turn_types[no]

        for u in range(self.Nue[no]):
            direction = waypoints[u] - positions[u]
            dist_to_wp = np.linalg.norm(direction)

            # Dynamically update speed based on deceleration profile
            if dist_to_wp <= self.decel_dist and turn_types[u] != 'straight':
                # Linear deceleration over the last decel_dist meters down to target_wp_speed
                alpha = dist_to_wp / self.decel_dist
                curr_speeds[u] = target_wp_speeds[u] + alpha * (cruise_speeds[u] - target_wp_speeds[u])
            else:
                # Accelerate / maintain cruise speed
                curr_speeds[u] = cruise_speeds[u]

            step_dist = curr_speeds[u] * self.dt

            # Advance user or sample next intersection waypoint
            if dist_to_wp <= step_dist or dist_to_wp == 0:
                positions[u] = waypoints[u]
                
                # Sample next waypoint using updated unit direction
                unit_dir = direction / dist_to_wp if dist_to_wp > 0 else prev_dirs[u]
                next_wp, next_dir, next_t_type = self._sample_next_grid_waypoint(positions[u], prev_dir=unit_dir)
                
                waypoints[u] = next_wp
                prev_dirs[u] = next_dir
                turn_types[u] = next_t_type
                target_wp_speeds[u] = self._sample_target_speed(cruise_speeds[u], next_t_type)
            else:
                positions[u] += (direction / dist_to_wp) * step_dist

        self.ue_coords[no] = positions
        self.ue_waypoints[no] = waypoints
        self.ue_speeds[no] = curr_speeds
        self.ue_target_wp_speeds[no] = target_wp_speeds
        self.ue_prev_directions[no] = prev_dirs
        self.ue_turn_types[no] = turn_types


    def _get_current_ue_norm_features(self, no: int = 0) -> np.ndarray:
        """Extracts normalized [x, y, vx, vy] features for all UEs at current frame."""
        max_x = self.dx * self.Nx
        max_y = self.dy * self.Ny
        scale_map = np.array([max_x, max_y], dtype=np.float32)

        norm_pos = self.ue_coords[no] / scale_map
        curr_speeds = self.ue_speeds[no]
        curr_dirs = self.ue_prev_directions[no]
        vel_2d = curr_dirs * curr_speeds[:, None]
        norm_vel = vel_2d / scale_map

        return np.concatenate([norm_pos, norm_vel], axis=-1).astype(np.float32)


    def _generate_shadowing_and_pathloss(self) -> None:
        """Generates anchor maps, applies TX-TX correlation, and computes final pathloss."""
        # Anchor Maps Setup
        Kx, Ky = self.Kx, self.Ky
        cx, cy = np.meshgrid(np.linspace(0, self.dx * self.Nx, Kx), np.linspace(0, self.dy * self.Ny, Ky))
        C = np.column_stack([cx.ravel(), cy.ravel()])
        C_torch = torch.tensor(C, dtype=torch.float32, device=self.device)
        K = Kx * Ky
        dcorr = self.dcorr
        d_tx = self.d_tx

        total_fields = 5 * K
        all_fields = batch_correlated_field_fft(
            self.Nx, self.Ny, self.dx, self.dy, dcorr, 
            batch_size=total_fields, device=self.device
        )
        G_LOS_UE  = all_fields[:, :, 0*K : 1*K]
        G_NLOS_UE = all_fields[:, :, 1*K : 2*K]
        G_LOS_RIS = all_fields[:, :, 2*K : 3*K]
        LN_UE     = all_fields[:, :, 3*K : 4*K]
        LN_RIS    = all_fields[:, :, 4*K : 5*K]

        # ============================================================
        # Shadowing Maps from Anchor Mixture (Vectorized on GPU)
        # ============================================================
        # Calculate shadowing maps with respect to UEs from mixture of anchors. 
        # We assume shadow fading of UEs and RISs is statistically independent. 
        # Justification: different heights (above/below roof-top).
        
        Z_LOS_UE, Z_NLOS_UE, Z_LOS_RIS, Z_LN_UE, Z_LN_RIS = [], [], [], [], []

        for no in range(self.Nop):
            bs_pos = torch.tensor(self.bs_coords[no], dtype=torch.float32, device=self.device)
            dists_bs = torch.norm(C_torch.unsqueeze(0) - bs_pos.unsqueeze(1), dim=2)
            weights_bs = torch.exp(-dists_bs / d_tx)
            weights_bs = weights_bs / torch.norm(weights_bs, dim=1, keepdim=True)

            Z_L_UE_op = (self.sigmaLOS * torch.tensordot(G_LOS_UE, weights_bs, dims=([2], [1]))).cpu().numpy()
            Z_N_UE_op = (self.sigmaNLOS * torch.tensordot(G_NLOS_UE, weights_bs, dims=([2], [1]))).cpu().numpy()
            Z_L_RIS_op = (self.sigmaLOS * torch.tensordot(G_LOS_RIS, weights_bs, dims=([2], [1]))).cpu().numpy()
            Z_LN_U_op = torch.tensordot(LN_UE, weights_bs, dims=([2], [1])).cpu().numpy()
            Z_LN_R_op = torch.tensordot(LN_RIS, weights_bs, dims=([2], [1])).cpu().numpy()

            Z_LOS_UE.append(Z_L_UE_op)
            Z_NLOS_UE.append(Z_N_UE_op)
            Z_LOS_RIS.append(Z_L_RIS_op)
            Z_LN_UE.append(Z_LN_U_op)
            Z_LN_RIS.append(Z_LN_R_op)

        # Shadowing Maps for RIS-UE (Vectorized on GPU)
        ris_pos = torch.tensor(self.ris_coords, dtype=torch.float32, device=self.device)
        dists_ris = torch.norm(C_torch.unsqueeze(0) - ris_pos.unsqueeze(1), dim=2)
        weights_ris = torch.exp(-dists_ris / d_tx)
        weights_ris = weights_ris / torch.norm(weights_ris, dim=1, keepdim=True)

        Z_LOS_UE_RIS = (self.sigmaLOS * torch.tensordot(G_LOS_UE, weights_ris, dims=([2], [1]))).cpu().numpy()
        Z_LN_UE_RIS = torch.tensordot(LN_UE, weights_ris, dims=([2], [1])).cpu().numpy()

        # Store as instance variables so they persist across mobility updates
        self.Z_LOS_UE = Z_LOS_UE
        self.Z_NLOS_UE = Z_NLOS_UE
        self.Z_LOS_RIS = Z_LOS_RIS
        self.Z_LN_UE = Z_LN_UE
        self.Z_LN_RIS = Z_LN_RIS
        self.Z_LOS_UE_RIS = Z_LOS_UE_RIS
        self.Z_LN_UE_RIS = Z_LN_UE_RIS

        self._compute_pathloss(Z_LOS_UE, Z_NLOS_UE, Z_LOS_RIS, Z_LN_UE, Z_LN_RIS, Z_LOS_UE_RIS, Z_LN_UE_RIS)
        self._compute_linear_gains()
        self._build_connectivity_graph()
        self._cache_static_tensors()


    def _cache_static_tensors(self) -> None:
        """Caches static BS and BS-RIS graph attributes that never change across time frames."""
        no = 0
        ris_bs_coo = self.A_BR[no].tocoo()
        self.static_bs_ris_edge_index = torch.tensor(
            np.array([ris_bs_coo.col, ris_bs_coo.row]), dtype=torch.long, device=self.device
        )
        ris_bs_pl = self.PL_bs_ris[no][ris_bs_coo.row, ris_bs_coo.col]
        static_w = np.stack([-ris_bs_pl / 100.0, -ris_bs_pl / 100.0], axis=-1)
        self.static_bs_ris_edge_weight = torch.tensor(
            static_w, dtype=torch.float32, device=self.device
        )
        self.static_ris_bs_edge_index = torch.tensor(
            np.array([ris_bs_coo.row, ris_bs_coo.col]), dtype=torch.long, device=self.device
        )
        self.static_ris_bs_edge_weight = self.static_bs_ris_edge_weight

        scale_map = np.array([self.dx * self.Nx, self.dy * self.Ny], dtype=np.float32)
        bs_feats = np.zeros((self.Nbs[no], 3), dtype=np.float32)
        bs_feats[:, 0:2] = self.bs_coords[no] / scale_map
        bs_feats[:, 2] = self.config['Ps']
        self.static_bs_x = torch.tensor(bs_feats, dtype=torch.float32, device=self.device)
        self.valid_bs_mask = torch.tensor(self.A_BR[0].toarray() == 1, dtype=torch.bool, device=self.device)


    def _compute_pathloss(self, Z_LOS_UE: List[np.ndarray], Z_NLOS_UE: List[np.ndarray], 
                          Z_LOS_RIS: List[np.ndarray], Z_LN_UE: List[np.ndarray], 
                          Z_LN_RIS: List[np.ndarray], Z_LOS_UE_RIS: np.ndarray, 
                          Z_LN_UE_RIS: np.ndarray) -> None:
        """Calculates probabilistic LOS/NLOS boundaries and maps pathloss."""
        # Quantize RIS coordinates to grid
        ris_q = np.clip(np.ceil(self.ris_coords / np.array([self.dx, self.dy])).astype(int) - 1, 0, [self.Nx-1, self.Ny-1])

        for no in range(self.Nop):
            tx_pos = self.bs_coords[no]
            ue_pos = self.ue_coords[no]
            
            # Necessary because positions can be outside ROI due to the clustering around RISs
            ue_q = np.clip(np.ceil(ue_pos / np.array([self.dx, self.dy])).astype(int) - 1, 0, [self.Nx-1, self.Ny-1])

            # Distance matrices
            bs_ue_dists = np.linalg.norm(ue_pos[:, None, :] - tx_pos[None, :, :], axis=2)
            bs_ris_dists = np.linalg.norm(self.ris_coords[:, None, :] - tx_pos[None, :, :], axis=2)
            ue_ris_dists = np.linalg.norm(ue_pos[:, None, :] - self.ris_coords[None, :, :], axis=2)

            bs_ue_los = np.abs(Z_LN_UE[no][ue_q[:, 0], ue_q[:, 1], :]) > (np.sqrt(2) * erfcinv(np.exp(-bs_ue_dists / self.los_dist_ue)))
            bs_ris_los = np.abs(Z_LN_RIS[no][ris_q[:, 0], ris_q[:, 1], :]) > (np.sqrt(2) * erfcinv(np.exp(-bs_ris_dists / self.los_dist_ris)))
            ue_ris_los = np.abs(Z_LN_UE_RIS[ue_q[:, 0], ue_q[:, 1], :]) > (np.sqrt(2) * erfcinv(np.exp(-ue_ris_dists / self.los_dist_ris_ue)))

            # BS–UE Pathloss
            PL_BS_UE_temp = umi_pathloss(self.fc, bs_ue_dists, bs_ue_los, False)
            shadow_PL_UE = (Z_LOS_UE[no][ue_q[:, 0], ue_q[:, 1], :] * bs_ue_los + 
                Z_NLOS_UE[no][ue_q[:, 0], ue_q[:, 1], :] * (~bs_ue_los))
            
            self.PL_bs_ue.append(PL_BS_UE_temp + shadow_PL_UE)
            self.isLOS_bs_ue.append(bs_ue_los)

            # BS–RIS Pathloss (Static across frames)
            PL_BS_RIS_temp = umi_pathloss(self.fc, bs_ris_dists, bs_ris_los, True)
            shadow_PL_RIS = Z_LOS_RIS[no][ris_q[:, 0], ris_q[:, 1], :] * bs_ris_los
            shadow_PL_RIS[~bs_ris_los] = np.nan
            self.PL_bs_ris.append(PL_BS_RIS_temp + shadow_PL_RIS)
            self.isLOS_bs_ris.append(bs_ris_los)

            # UE–RIS Pathloss
            PL_UE_RIS_temp = umi_pathloss(self.fc, ue_ris_dists, ue_ris_los, True)
            shadow_PL_UR = Z_LOS_UE_RIS[ue_q[:, 0], ue_q[:, 1], :] * ue_ris_los
            shadow_PL_UR[~ue_ris_los] = np.nan
            RIS_gain = 10 * np.log10(self.Mris**2 * self.cluster_gain) * ue_ris_los
            self.PL_ue_ris.append(PL_UE_RIS_temp + shadow_PL_UR - RIS_gain)
            self.isLOS_ue_ris.append(ue_ris_los)


    def _compute_linear_gains(self) -> None:
        """
        Converts dB pathloss to linear path gains (gamma).
        gamma = 10**(-PL / 10)
        """
        self.gamma_ub = [10**(-pl / 10) for pl in self.PL_bs_ue]
        self.gamma_rb = [10**(-pl / 10) for pl in self.PL_bs_ris]
        self.gamma_ur = [10**(-pl / 10) for pl in self.PL_ue_ris]
        
        # Replace NaNs with 0 for the summation logic
        for i in range(self.Nop):
            self.gamma_rb[i] = np.nan_to_num(self.gamma_rb[i], nan=0.0)
            self.gamma_ur[i] = np.nan_to_num(self.gamma_ur[i], nan=0.0)


    def recompute_dynamic_channels(self) -> None:
        """Re-evaluates path loss, shadow fading, linear gains, and sparse graphs for mobile UEs only."""
        self.PL_bs_ue, self.PL_ue_ris = [], []
        self.isLOS_bs_ue, self.isLOS_ue_ris = [], []
        self.A_BU, self.A_RU = [], []

        for no in range(self.Nop):
            tx_pos = self.bs_coords[no]
            ue_pos = self.ue_coords[no]
            ue_q = np.clip(np.ceil(ue_pos / np.array([self.dx, self.dy])).astype(int) - 1, 0, [self.Nx-1, self.Ny-1])

            bs_ue_dists = np.linalg.norm(ue_pos[:, None, :] - tx_pos[None, :, :], axis=2)
            ue_ris_dists = np.linalg.norm(ue_pos[:, None, :] - self.ris_coords[None, :, :], axis=2)

            bs_ue_los = np.abs(self.Z_LN_UE[no][ue_q[:, 0], ue_q[:, 1], :]) > (np.sqrt(2) * erfcinv(np.exp(-bs_ue_dists / self.los_dist_ue)))
            ue_ris_los = np.abs(self.Z_LN_UE_RIS[ue_q[:, 0], ue_q[:, 1], :]) > (np.sqrt(2) * erfcinv(np.exp(-ue_ris_dists / self.los_dist_ris_ue)))

            # BS–UE Pathloss
            PL_BS_UE_temp = umi_pathloss(self.fc, bs_ue_dists, bs_ue_los, False)
            shadow_PL_UE = (self.Z_LOS_UE[no][ue_q[:, 0], ue_q[:, 1], :] * bs_ue_los + 
                self.Z_NLOS_UE[no][ue_q[:, 0], ue_q[:, 1], :] * (~bs_ue_los))
            self.PL_bs_ue.append(PL_BS_UE_temp + shadow_PL_UE)
            self.isLOS_bs_ue.append(bs_ue_los)

            # UE–RIS Pathloss
            PL_UE_RIS_temp = umi_pathloss(self.fc, ue_ris_dists, ue_ris_los, True)
            shadow_PL_UR = self.Z_LOS_UE_RIS[ue_q[:, 0], ue_q[:, 1], :] * ue_ris_los
            shadow_PL_UR[~ue_ris_los] = np.nan
            RIS_gain = 10 * np.log10(self.Mris**2 * self.cluster_gain) * ue_ris_los
            self.PL_ue_ris.append(PL_UE_RIS_temp + shadow_PL_UR - RIS_gain)
            self.isLOS_ue_ris.append(ue_ris_los)

            # Linear gains for UEs
            self.gamma_ub[no] = 10**(-self.PL_bs_ue[no] / 10)
            self.gamma_ur[no] = np.nan_to_num(10**(-self.PL_ue_ris[no] / 10), nan=0.0)

            # Dynamic graphs (safely compute row minimums ignoring all-NaN rows)
            pl_bu = np.where(np.isnan(self.PL_bs_ue[no]), np.inf, self.PL_bs_ue[no])
            min_BU_PL = np.min(pl_bu, axis=1)
            mask_BU = (self.PL_bs_ue[no] - min_BU_PL[:, None]) < self.PL_threshold_BU
            self.A_BU.append(csr_matrix(mask_BU))

            pl_ru = np.where(np.isnan(self.PL_ue_ris[no]), np.inf, self.PL_ue_ris[no])
            min_RU_PL = np.min(pl_ru, axis=1)
            mask_RU = (self.PL_ue_ris[no] - min_RU_PL[:, None]) < self.PL_threshold_RU
            self.A_RU.append(csr_matrix(mask_RU))


    def _build_connectivity_graph(self) -> None:
        """Determines valid links based on pathloss thresholds and creates sparse connection matrices."""
        for no in range(self.Nop):
            pl_bu = np.where(np.isnan(self.PL_bs_ue[no]), np.inf, self.PL_bs_ue[no])
            min_BU_PL = np.min(pl_bu, axis=1)
            mask_BU = (self.PL_bs_ue[no] - min_BU_PL[:, None]) < self.PL_threshold_BU
            self.A_BU.append(csr_matrix(mask_BU))

            self.A_BR.append(csr_matrix(~np.isnan(self.PL_bs_ris[no])))

            pl_ru = np.where(np.isnan(self.PL_ue_ris[no]), np.inf, self.PL_ue_ris[no])
            min_RU_PL = np.min(pl_ru, axis=1)
            mask_RU = (self.PL_ue_ris[no] - min_RU_PL[:, None]) < self.PL_threshold_RU
            self.A_RU.append(csr_matrix(mask_RU))


    def _get_pyg_graph_state(self, no: int = 0, ue_history=None, device=None) -> HeteroData:
        """
        Converts the current environment state into a PyTorch Geometric HeteroData object.
        
        Supported forecast_mode options:
            - 'none': Zero position prediction and zero std.
            - 'cv': Kinematic Constant Velocity position extrapolation and zero std.
            - 'rnn': Deterministic RNN model prediction and zero std.
            - 'cvae': Probabilistic CVAE model prediction (mean position and std).
        """
        if device is None:
            device = self.device

        data = HeteroData()
        
        # Normalization constants
        max_x = self.dx * self.Nx
        max_y = self.dy * self.Ny
        scale_map = np.array([max_x, max_y], dtype=np.float32)

        # --- Node Features ---
        # BS: Cached static node features
        data['bs'].x = self.static_bs_x.to(device)

        # UE: [norm_x, norm_y, norm_vx, norm_vy, pred_norm_x_H, pred_norm_y_H, pred_sigma_x_H, pred_sigma_y_H, smooth_coverage]
        norm_pos = self.ue_coords[no] / scale_map
        curr_speeds = self.ue_speeds[no]
        curr_dirs = self.ue_prev_directions[no]
        vel_2d = curr_dirs * curr_speeds[:, None]
        norm_vel = vel_2d / scale_map

        # Option 1: Zero prediction & zero uncertainty (No Forecaster Baseline)
        if self.forecast_mode == "none":
            pred_pos_H = norm_pos.copy()  # Zero forecast displacement: pred_pos_H - norm_pos == (0, 0)
            pred_std_H = np.zeros((self.Nue[no], 2), dtype=np.float32)

        # Option 2: Kinematic Constant Velocity (CV) Extrapolation
        elif self.forecast_mode == "cv":
            H_sec = self.H * self.dt
            pred_pos_H = norm_pos + norm_vel * H_sec
            pred_std_H = np.zeros((self.Nue[no], 2), dtype=np.float32)

        # Option 3: Deterministic RNN Forecaster
        elif self.forecast_mode == "rnn":
            # Construct history tensor from buffer: shape (Nue, W, 4)
            hist_array = np.array(self.ue_history_buffer)  # (W, Nue, 4)
            hist_array = np.transpose(hist_array, (1, 0, 2))  # (Nue, W, 4)
            hist_tensor = torch.tensor(hist_array, dtype=torch.float32, device=device)

            with torch.inference_mode():
                preds = self.forecaster(hist_tensor)  # (Nue, H, 2)
                pred_pos_H = preds[:, -1, :].cpu().numpy()  # Take terminal horizon point H
                pred_std_H = np.zeros((self.Nue[no], 2), dtype=np.float32)

        # Option 4: Probabilistic CVAE Forecaster
        elif self.forecast_mode == "cvae":
            hist_array = np.array(self.ue_history_buffer)
            hist_array = np.transpose(hist_array, (1, 0, 2))
            hist_tensor = torch.tensor(hist_array, dtype=torch.float32, device=device)

            with torch.inference_mode():
                preds_mean, preds_std = self.forecaster(hist_tensor)
                pred_pos_H = preds_mean[:, -1, :].cpu().numpy()
                pred_std_H = preds_std[:, -1, :].cpu().numpy()
        else:
            raise ValueError(f"Invalid forecast_mode '{self.forecast_mode}'.")

        # Smooth Coverage Feature
        P_ub_direct = self.P_linear * self.gamma_ub[no]
        P_u_direct = np.max(P_ub_direct, axis=1)
        SNR_u_direct = torch.tensor(P_u_direct / self.sigma_n2, dtype=torch.float32)
        diff = (SNR_u_direct - self.SNR_threshold_linear) / self.SNR_threshold_linear
        smooth_user_coverage = torch.sigmoid(self.kappa * diff).numpy()

        # Assemble 9-Feature UE Representation
        ue_features = np.zeros((self.Nue[no], 9), dtype=np.float32)
        ue_features[:, 0:2] = norm_pos             # Current position [x, y]
        ue_features[:, 2:4] = norm_vel             # Current velocity [vx, vy]
        ue_features[:, 4:6] = pred_pos_H - norm_pos  # Forecast displacement [dx_H, dy_H]
        ue_features[:, 6:8] = pred_std_H           # Spatial uncertainty [sigma_x_H, sigma_y_H]
        ue_features[:, 8]   = smooth_user_coverage # Smooth coverage indicator
        data['ue'].x = torch.tensor(ue_features, dtype=torch.float32, device=device)

        # --- Future-Aware Dynamic Graph Connectivity & Temporal Edge Decomposition ---
        if self.forecast_mode in ["cv", "rnn", "cvae"]:
            pred_pos_m = pred_pos_H * scale_map
            pred_q = np.clip(np.ceil(pred_pos_m / np.array([self.dx, self.dy])).astype(int) - 1, 0, [self.Nx - 1, self.Ny - 1])

            # 1. RIS-UE links
            pred_ris_dists = np.linalg.norm(pred_pos_m[:, None, :] - self.ris_coords[None, :, :], axis=2)
            pred_ris_los = np.abs(self.Z_LN_UE_RIS[pred_q[:, 0], pred_q[:, 1], :]) > (np.sqrt(2) * erfcinv(np.exp(-pred_ris_dists / self.los_dist_ris_ue)))
            pred_PL_ris_temp = umi_pathloss(self.fc, pred_ris_dists, pred_ris_los, True)
            pred_shadow_ris = self.Z_LOS_UE_RIS[pred_q[:, 0], pred_q[:, 1], :] * pred_ris_los
            pred_shadow_ris[~pred_ris_los] = np.nan
            pred_ris_gain = 10 * np.log10(self.Mris**2 * self.cluster_gain) * pred_ris_los
            PL_ru_future = pred_PL_ris_temp + pred_shadow_ris - pred_ris_gain

            PL_ru_0 = self.PL_ue_ris[no]
            PL_ru_H = PL_ru_future

            # Mean path loss in dB across holding window for connectivity thresholding
            stack_ru = np.stack([PL_ru_0, PL_ru_H], axis=0)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', category=RuntimeWarning)
                PL_ru_effective = np.nanmean(stack_ru, axis=0)

            pl_ru = np.where(np.isnan(PL_ru_effective), np.inf, PL_ru_effective)
            min_RU_PL = np.min(pl_ru, axis=1)
            mask_RU = (PL_ru_effective - min_RU_PL[:, None]) < self.PL_threshold_RU
            A_RU_effective = csr_matrix(mask_RU)

            # 2. BS-UE links
            tx_pos = self.bs_coords[no]
            pred_bs_dists = np.linalg.norm(pred_pos_m[:, None, :] - tx_pos[None, :, :], axis=2)
            pred_bs_los = np.abs(self.Z_LN_UE[no][pred_q[:, 0], pred_q[:, 1], :]) > (np.sqrt(2) * erfcinv(np.exp(-pred_bs_dists / self.los_dist_ue)))
            pred_PL_bs_temp = umi_pathloss(self.fc, pred_bs_dists, pred_bs_los, False)
            pred_shadow_bs = (self.Z_LOS_UE[no][pred_q[:, 0], pred_q[:, 1], :] * pred_bs_los + 
                self.Z_NLOS_UE[no][pred_q[:, 0], pred_q[:, 1], :] * (~pred_bs_los))
            PL_bu_future = pred_PL_bs_temp + pred_shadow_bs

            PL_bu_0 = self.PL_bs_ue[no]
            PL_bu_H = PL_bu_future

            PL_bu_effective = (PL_bu_0 + PL_bu_H) / 2.0
            min_BU_PL = np.min(PL_bu_effective, axis=1)
            mask_BU = (PL_bu_effective - min_BU_PL[:, None]) < self.PL_threshold_BU
            A_BU_effective = csr_matrix(mask_BU)
        else:
            PL_ru_0 = self.PL_ue_ris[no]
            PL_ru_H = self.PL_ue_ris[no]
            PL_ru_effective = self.PL_ue_ris[no]
            A_RU_effective = self.A_RU[no]

            PL_bu_0 = self.PL_bs_ue[no]
            PL_bu_H = self.PL_bs_ue[no]
            PL_bu_effective = self.PL_bs_ue[no]
            A_BU_effective = self.A_BU[no]

        # Linear effective channel gains across the holding window [0, H]
        self.gamma_ur_effective = np.nan_to_num(10.0 ** (-PL_ru_effective / 10.0), nan=0.0)
        self.gamma_ub_effective = np.nan_to_num(10.0 ** (-PL_bu_effective / 10.0), nan=0.0)

        # RIS: [norm_x, norm_y, remaining_budget, ue_degree, bs_degree]
        # There is no allocation-state feature because PL makes one complete
        # decision per holding window, with no intermediate decision to condition on.
        # The complete budget is chosen in one action, so this is a static
        # graph-level condition rather than a sequentially depleted counter.
        remaining_budget = self.max_active_ris
        # Sum over axis 0 gives reachable UEs per RIS over the holding window
        ue_degree = np.array(A_RU_effective.sum(axis=0)).flatten()
        # A_BR is shape (Nris, Nbs). To get BSs connected per RIS, sum over axis 1.
        bs_degree = np.array(self.A_BR[no].sum(axis=1)).flatten()

        # Idea 2B: Potential cascaded channel gain feature (unclipped dB scaling matching -PL/100)
        sum_gamma_ur = np.sum(self.gamma_ur[no], axis=0)
        max_gamma_rb = np.max(self.gamma_rb[no], axis=1)
        potential_gain = sum_gamma_ur * max_gamma_rb
        potential_gain_db = 10.0 * np.log10(np.maximum(potential_gain, 1e-30))
        norm_potential_gain = potential_gain_db / 100.0

        ris_feats = np.zeros((self.Nris, 6), dtype=np.float32)
        ris_feats[:, 0:2] = self.ris_coords / scale_map
        ris_feats[:, 2] = remaining_budget
        ris_feats[:, 3] = ue_degree
        ris_feats[:, 4] = bs_degree
        ris_feats[:, 5] = norm_potential_gain
        data['ris'].x = torch.tensor(ris_feats, dtype=torch.float32, device=device)

        # Graph-level normalized budget attribute (automatically collated across batches by PyG)
        data.budget = torch.tensor([self.max_active_ris / 100.0], dtype=torch.float32, device=device)

        # --- Edge Indices and Weights ---
        # Note: PyG expects edge_index to be of shape (2, num_edges)

        # UE to RIS (2D temporal edge features: [PL_0, PL_H])
        ue_ris_coo = A_RU_effective.tocoo()
        data['ue', 'links_to', 'ris'].edge_index = torch.tensor(np.array([ue_ris_coo.row, ue_ris_coo.col]), dtype=torch.long, device=device)
        pl_0 = np.nan_to_num(PL_ru_0[ue_ris_coo.row, ue_ris_coo.col], nan=150.0)
        pl_H = np.nan_to_num(PL_ru_H[ue_ris_coo.row, ue_ris_coo.col], nan=150.0)
        data['ue', 'links_to', 'ris'].edge_weight = torch.tensor(
            np.stack([-pl_0 / 100.0, -pl_H / 100.0], axis=-1), dtype=torch.float32, device=device
        )

        # BS to RIS (Cached static 2D tensors)
        data['bs', 'links_to', 'ris'].edge_index = self.static_bs_ris_edge_index.to(device)
        data['bs', 'links_to', 'ris'].edge_weight = self.static_bs_ris_edge_weight.to(device)

        # UE to BS (2D temporal edge features: [PL_0, PL_H])
        ue_bs_coo = A_BU_effective.tocoo()
        data['ue', 'links_to', 'bs'].edge_index = torch.tensor(np.array([ue_bs_coo.row, ue_bs_coo.col]), dtype=torch.long, device=device)
        bu_pl_0 = np.nan_to_num(PL_bu_0[ue_bs_coo.row, ue_bs_coo.col], nan=150.0)
        bu_pl_H = np.nan_to_num(PL_bu_H[ue_bs_coo.row, ue_bs_coo.col], nan=150.0)
        data['ue', 'links_to', 'bs'].edge_weight = torch.tensor(
            np.stack([-bu_pl_0 / 100.0, -bu_pl_H / 100.0], axis=-1), dtype=torch.float32, device=device
        )

        # RIS to BS (Reverse of BS to RIS, Cached static 2D tensors)
        data['ris', 'links_to', 'bs'].edge_index = self.static_ris_bs_edge_index.to(device)
        data['ris', 'links_to', 'bs'].edge_weight = self.static_ris_bs_edge_weight.to(device)

        # RIS to UE (Reverse of UE to RIS)
        data['ris', 'links_to', 'ue'].edge_index = torch.tensor(np.array([ue_ris_coo.col, ue_ris_coo.row]), dtype=torch.long, device=device)
        data['ris', 'links_to', 'ue'].edge_weight = data['ue', 'links_to', 'ris'].edge_weight

        # BS to UE (Reverse of UE to BS)
        data['bs', 'links_to', 'ue'].edge_index = torch.tensor(np.array([ue_bs_coo.col, ue_bs_coo.row]), dtype=torch.long, device=device)
        data['bs', 'links_to', 'ue'].edge_weight = data['ue', 'links_to', 'bs'].edge_weight

        return data


    def reset(self, seed: int = None, max_active_ris: int = None, device=None) -> HeteroData:
        """Regenerates the environment for a new RL episode.
        If seed is provided, generates a deterministic geometry."""
        if seed is not None:
            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        
        if device is not None:
            self.device = torch.device(device)
        device = self.device
        
        # Clear old state
        self.bs_coords = []
        self.ris_coords = np.array([])
        self.ue_coords = []
        self.ue_waypoints = []
        self.ue_speeds = []
        self.A_BU, self.A_BR, self.A_RU = [], [], []
        self.PL_bs_ue, self.PL_bs_ris, self.PL_ue_ris = [], [], []
        
        # Generate new
        if max_active_ris is not None:
            self.max_active_ris = max_active_ris
        else:
            self.max_active_ris = np.random.randint(1, 101)
        
        self._generate_geometry()

        # Mobility warm-up: simulate W frames of motion so the history buffer contains
        # a genuine, in-distribution past trajectory leading up to t=0
        W = self.config["H"]
        no = 0
        self.ue_history_buffer = []
        for _ in range(W - 1):
            self.ue_history_buffer.append(self._get_current_ue_norm_features(no=no))
            self.update_user_mobility(no=no)
        # Record final warm-up state, which defines the initial t=0 UE coordinates
        self.ue_history_buffer.append(self._get_current_ue_norm_features(no=no))

        self._generate_shadowing_and_pathloss()

        self.current_time_frame = 0
        self.assignments = np.full(self.Nris, -1, dtype=int)

        # Active RIS--BS pairs, reused when propagation is recomputed after UE motion.
        self.action_history = []

        # Initialize running total gamma matrix (Nue, Nbs)
        no = 0
        self.current_gamma_total = self.gamma_ub[no].copy()

        # Compute initial metrics
        P_ub = self.P_linear * self.current_gamma_total
        P_u = np.max(P_ub, axis=1)
        metrics_dict = {'P_u': P_u}
        self.current_coverage = calculate_smooth_coverage(self, metrics_dict, kappa=self.kappa).item()

        return self._get_pyg_graph_state(device=device)

    def get_marginal_reach_context(self, assignment_logits, device=None):
        """
        Builds the tensors needed for dynamic marginal reach calculation during action sampling.

        Args:
            assignment_logits: (N_ris, N_bs) tensor of BS preferences from bilinear head
            device: target torch device
        """
        if device is None:
            device = self.device

        no = 0
        valid_bs = self.valid_bs_mask.to(device)
        masked_bs_logits = assignment_logits.clone()
        masked_bs_logits[~valid_bs] = -float('inf')
        pref_bs = masked_bs_logits.argmax(dim=-1)

        # Forecast-aware effective channel gains over the holding window [0, H]
        gamma_ur_eff = getattr(self, 'gamma_ur_effective', self.gamma_ur[no])
        gamma_ub_eff = getattr(self, 'gamma_ub_effective', self.gamma_ub[no])

        p_direct_ub = self.P_linear * torch.tensor(gamma_ub_eff, dtype=torch.float32, device=device)
        initial_snr_u = torch.max(p_direct_ub, dim=1).values / self.sigma_n2
        snr_threshold = float(self.SNR_threshold_linear)

        gamma_ur_t = torch.tensor(gamma_ur_eff, dtype=torch.float32, device=device)
        gamma_rb_t = torch.tensor(self.gamma_rb[no], dtype=torch.float32, device=device)

        r_indices = torch.arange(self.Nris, device=device)
        pref_gamma_rb = gamma_rb_t[r_indices, pref_bs]
        delta_snr_u = (self.P_linear / self.sigma_n2) * (gamma_ur_t * pref_gamma_rb.unsqueeze(0))

        # Full 3D tensor of candidate incremental SNRs for every user, RIS, and candidate BS
        delta_snr_u_bs = (self.P_linear / self.sigma_n2) * (gamma_ur_t.unsqueeze(-1) * gamma_rb_t.unsqueeze(0))

        return {
            'initial_snr_u': initial_snr_u,
            'delta_snr_u': delta_snr_u,
            'delta_snr_u_bs': delta_snr_u_bs,
            'snr_threshold': snr_threshold,
            # Backwards-compatible aliases
            'initial_p_u': initial_snr_u,
            'delta_p_u': delta_snr_u,
            'p_threshold': snr_threshold,
        }

    def step(self, actions):
        """Apply one complete RIS allocation for the current holding window.

        The Plackett--Luce policy makes one action containing all selected
        RIS--BS assignments.  All assignments are applied before one coverage
        calculation, so there is no artificial K-step decision horizon.

        Args:
            actions: iterable of ``(ris_idx, bs_idx)`` pairs for this holding window.

        Returns:
            Raw smooth-coverage gain over the direct-link baseline.
        """
        no = 0
        actions = [(int(r), int(b)) for r, b in actions]

        if len(actions) > self.max_active_ris:
            raise ValueError("Batch action exceeds max_active_ris.")
        ris_indices = [r for r, _ in actions]
        if len(set(ris_indices)) != len(ris_indices):
            raise ValueError("A RIS can be assigned at most once per batch action.")

        for ris_idx, bs_idx in actions:
            if not (0 <= ris_idx < self.Nris and 0 <= bs_idx < self.Nbs[no]):
                raise IndexError("RIS or BS index is outside the current topology.")
            if not bool(self.valid_bs_mask[ris_idx, bs_idx]):
                raise ValueError("Batch action contains a disconnected RIS--BS pair.")

        # This loop applies the physical additive channel model, not multiple
        # policy decisions.
        for ris_idx, bs_idx in actions:
            self.assignments[ris_idx] = bs_idx
            self.current_gamma_total[:, bs_idx] += (
                self.gamma_ur[no][:, ris_idx] * self.gamma_rb[no][ris_idx, bs_idx]
            )

        self.action_history = actions.copy()

        P_u = np.max(self.P_linear * self.current_gamma_total, axis=1)
        new_coverage = calculate_smooth_coverage(
            self, {'P_u': P_u}, kappa=self.kappa
        )
        raw_gain = float(new_coverage.item() - self.current_coverage)
        self.current_coverage = new_coverage.item()
        return raw_gain


    def advance_time_frame(self, reset_assignments: bool = None, return_graph: bool = True, device=None):
        """
        Advances environment by 1 time frame T -> T+1: moves UEs and recomputes channels.
        Auto-calculates assignment reset when crossing holding boundary (t % H == 0).

        Parameters:
            reset_assignments (bool): If True, clears prior RIS allocations (holding period expired).
                                       If False, retains active assignments under updated UE locations.
            return_graph (bool): If True, constructs and returns the PyG graph state.
                                  If False, returns None as the state (skips expensive graph building).
            device: Target torch device for graph state.
        """
        self.current_time_frame += 1

        # Auto-detect holding boundary if reset_assignments is not explicitly passed
        if reset_assignments is None:
            reset_assignments = (self.current_time_frame % self.H == 0)

        no = 0
        self.update_user_mobility(no=no)
        self.recompute_dynamic_channels()

        # Update sliding history buffer
        new_feats = self._get_current_ue_norm_features(no=no)
        self.ue_history_buffer.pop(0)
        self.ue_history_buffer.append(new_feats)

        allocation_gain = 0.0

        if reset_assignments:
            # Reset allocation state for a new holding window
            self.assignments = np.full(self.Nris, -1, dtype=int)
            self.action_history = []  # Clear history for new window

            # Recalculate direct coverage baseline
            self.current_gamma_total = self.gamma_ub[no].copy()
            P_ub_base = self.P_linear * self.current_gamma_total
            metrics_dict = {'P_u': np.max(P_ub_base, axis=1)}
            self.current_coverage = calculate_smooth_coverage(self, metrics_dict, kappa=self.kappa).item()
        else:
            # Re-evaluate the complete allocation under the new UE positions.
            running_gamma = self.gamma_ub[no].copy()
            
            P_ub_base = self.P_linear * running_gamma
            direct_coverage = calculate_smooth_coverage(
                self, {'P_u': np.max(P_ub_base, axis=1)}, kappa=self.kappa
            ).item()

            for r_k, b_k in self.action_history:
                running_gamma[:, b_k] += self.gamma_ur[no][:, r_k] * self.gamma_rb[no][r_k, b_k]

            self.current_gamma_total = running_gamma
            self.current_coverage = calculate_smooth_coverage(
                self,
                {'P_u': np.max(self.P_linear * running_gamma, axis=1)},
                kappa=self.kappa,
            ).item()
            allocation_gain = self.current_coverage - direct_coverage

        graph_state = self._get_pyg_graph_state(device=device) if return_graph else None
        return graph_state, allocation_gain
