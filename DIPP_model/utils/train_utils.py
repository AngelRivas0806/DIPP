import random
import numpy as np
import torch
import logging
import os
from torch.utils.data import Dataset
from torch.nn import functional as F
from typing import Tuple, Optional
from utils.map_util import *
from typing import Union

# =========================================================
# Logging + Reproducibility
# =========================================================
def initLogging(log_file: str, level: str = "INFO"):
    logging.basicConfig(
        filename=log_file,
        filemode="w",
        level=getattr(logging, level, None),
        format="[%(levelname)s %(asctime)s] %(message)s",
        datefmt="%m-%d %H:%M:%S",
        )
    logging.getLogger().addHandler(logging.StreamHandler())


def set_seed(CUR_SEED: int):
    random.seed(CUR_SEED)
    np.random.seed(CUR_SEED)
    torch.manual_seed(CUR_SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def print_cost_weights(cost_function_weights, use_map):
    weights_to_print = cost_function_weights[0].detach().cpu().numpy()
    np.set_printoptions(precision=4, suppress=True)

    weight_names = [
        "acc",
        "jerk",
        "steer",
        "steer_change",
        "collision",
        "speed_limit",
        "endpoint_goal",
    ]

    if use_map:
        weight_names.append("obstacle")

    print(f"\n{'='*50}")
    print("Inicio de la Época")
    print(f"num_cost_weights: {len(weights_to_print)}")

    for name, value in zip(weight_names, weights_to_print):
        print(f"{name:15s}: {value:.4f}")

    print(f"{'='*50}\n")

def add_map_inputs_to_planner(planner_inputs, planner, map_segments, map_mask, batch_size, device, dtype):
    """
    Agrega entradas de mapa al planner solo si planner.use_map=True.
    """
    if not getattr(planner, "use_map", False):
        return planner_inputs

    if map_segments is None or map_mask is None:
        raise ValueError("planner.use_map=True, pero map_segments/map_mask son None.")

    planner_inputs["map_segments"] = map_segments
    planner_inputs["map_mask"] = map_mask.float()
    if "w_obstacle" not in planner_inputs:
        raise ValueError(
            "planner.use_map=True requiere w_obstacle aprendible en planner_inputs. "
            "La red debe producir 8 pesos y debes pasar w[:, 7]."
        )

    return planner_inputs
# =========================================================
# Dataset
# =========================================================

ETH_UCY_DATASETS = [
    "eth-hotel",
    "eth-univ",
    "ucy-zara01",
    "ucy-zara02",
    "ucy-univ",
]

THOR_MAGNI_DATASETS = [
    "THOR_MAGNI_120522_SC3",
    "THOR_MAGNI_130522_SC3",
    "THOR_MAGNI_170522_SC3",
    "THOR_MAGNI_180522_SC3",
]


def get_scene_names(dataset: str):
    dataset = dataset.lower()

    if dataset in ["eth_ucy", "ethucy", "eth-ucy"]:
        return ETH_UCY_DATASETS

    if dataset in ["thor", "thor_magni", "thor-magni"]:
        return THOR_MAGNI_DATASETS

    raise ValueError(f"Dataset no soportado: {dataset}")

class DrivingData(Dataset):
    """
    Dataset

    Espera un .npz con keys:
      - ego:             (N, obs_len, 6)          [x,y,vx,vy,ax,ay]
      - neighbors:       (N, K, obs_len, 7)       [x,y,vx,vy,ax,ay,flag]
      - gt_future_states:(N, K+1, pred_len, F)    F>=2 (idealmente 6)
      - scene_id:        (N,)   (requerido si use_map=True)

    Devuelve:
      - sin mapa: ego, neighbors, gt
      - con mapa: ego, neighbors, gt, map_segments, map_mask

    map_segments: (M,4) en ego-frame, ya CLIP al círculo de radio map_radius
    map_mask:     (M,) bool
    """

    def __init__(
        self,
        npz_path: str,
        ego_frame: bool = True,
        # ---- mapa (opcional) ----
        use_map: bool = False,
        map_root: str = "mapa",
        map_radius: float = 7.0,
        map_max_segments: int = 128,
        prefilter_margin: float = 1.0,
        dataset: str = "eth_ucy",
    ):
        assert npz_path.endswith(".npz") and os.path.isfile(npz_path), f"Archivo inválido: {npz_path}"
        self.npz_path = npz_path
        self.ego_frame = ego_frame

        self.use_map = bool(use_map)
        self.map_root = map_root
        self.map_radius = float(map_radius)
        self.map_max_segments = int(map_max_segments)
        self.prefilter_margin = float(prefilter_margin)
        self.dataset = dataset
        self.scene_names = get_scene_names(dataset)

        data = np.load(npz_path, allow_pickle=False)
        self.ego = data["ego"].astype(np.float32)             # (N, obs, 6)
        self.neighbors = data["neighbors"].astype(np.float32) # (N, K, obs, 7)
        self.gt = data["gt_future_states"].astype(np.float32) # (N, K+1, pred, F)

        assert self.ego.ndim == 3 and self.ego.shape[-1] == 6, f"ego debe ser (N,obs,6), got {self.ego.shape}"
        assert self.neighbors.ndim == 4 and self.neighbors.shape[-1] == 7, f"neighbors debe ser (N,K,obs,7), got {self.neighbors.shape}"
        assert self.gt.ndim == 4, f"gt_future_states debe ser (N,K+1,pred,F), got {self.gt.shape}"

        # --- mapa: cargar scene_id y precomputar segmentos por escena SOLO si use_map ---
        self.scene_id = None
        self._segments_by_scene: Optional[Dict[int, np.ndarray]] = None
        if self.use_map:
            if "scene_id" not in data.files:
                raise ValueError("use_map=True requiere que el npz tenga 'scene_id'. Reprocesa para incluirlo.")

            self.scene_id = data["scene_id"].astype(np.int64)
            assert self.scene_id.shape[0] == self.ego.shape[0]

            polys_by_scene = load_obstacles_polylines(
                self.map_root,
                dataset=self.dataset
            )

            self._segments_by_scene = {
                int(sid): polylines_to_segments(polys)
                for sid, polys in polys_by_scene.items()
            }

            print(f"[DrivingData] dataset={self.dataset}")
            print(f"[DrivingData] scene_names={self.scene_names}")
            print(f"[DrivingData] loaded map scene ids={sorted(self._segments_by_scene.keys())}")

    def __len__(self) -> int:
        return self.ego.shape[0]

    @staticmethod
    def _rot2d(xy: np.ndarray, c: float, s: float) -> Tuple[np.ndarray, np.ndarray]:
        xr = xy[..., 0] * c - xy[..., 1] * s
        yr = xy[..., 0] * s + xy[..., 1] * c
        return xr, yr

    def _ego_transform(self, ego: np.ndarray, neighbors: np.ndarray, gt: np.ndarray,
                    ego_center_world: np.ndarray, heading: float):
        # ego_center_world: (2,) en WORLD, heading en rad (WORLD)
        ego_pos0 = ego_center_world.astype(np.float32).copy()

        c = float(np.cos(-heading))
        s = float(np.sin(-heading))

        # ===== 1) Ego =====
        ego[:, 0:2] = ego[:, 0:2] - ego_pos0
        xr, yr = self._rot2d(ego[:, 0:2], c, s)
        ego[:, 0], ego[:, 1] = xr, yr

        xr, yr = self._rot2d(ego[:, 2:4], c, s)
        ego[:, 2], ego[:, 3] = xr, yr

        xr, yr = self._rot2d(ego[:, 4:6], c, s)
        ego[:, 4], ego[:, 5] = xr, yr

        # ===== 2) Neighbors =====
        flag_idx = -1
        for k in range(neighbors.shape[0]):
            if neighbors[k, -1, flag_idx] <= 0.0:
                continue

            neighbors[k, :, 0:2] = neighbors[k, :, 0:2] - ego_pos0
            xr, yr = self._rot2d(neighbors[k, :, 0:2], c, s)
            neighbors[k, :, 0], neighbors[k, :, 1] = xr, yr

            xr, yr = self._rot2d(neighbors[k, :, 2:4], c, s)
            neighbors[k, :, 2], neighbors[k, :, 3] = xr, yr

            xr, yr = self._rot2d(neighbors[k, :, 4:6], c, s)
            neighbors[k, :, 4], neighbors[k, :, 5] = xr, yr

        # ===== 3) GT =====
        Fdim = gt.shape[-1]
        for a in range(gt.shape[0]):
            if np.abs(gt[a]).sum() <= 1e-6:
                continue

            gt[a, :, 0:2] = gt[a, :, 0:2] - ego_pos0
            xr, yr = self._rot2d(gt[a, :, 0:2], c, s)
            gt[a, :, 0], gt[a, :, 1] = xr, yr

            if Fdim >= 4:
                xr, yr = self._rot2d(gt[a, :, 2:4], c, s)
                gt[a, :, 2], gt[a, :, 3] = xr, yr

            if Fdim >= 6:
                xr, yr = self._rot2d(gt[a, :, 4:6], c, s)
                gt[a, :, 4], gt[a, :, 5] = xr, yr

        return ego, neighbors, gt

    def __getitem__(self, idx: int):
        ego = self.ego[idx].copy()
        neighbors = self.neighbors[idx].copy()
        gt = self.gt[idx].copy()

        if np.all(ego == 0):
            raise ValueError(f"Sample {idx} tiene ego vacío (todo ceros). Revisa tu preprocessing.")

        # --- mapa local (calculado en WORLD frame, y devuelve ya en ego-frame) ---
        # --- pose del ego en WORLD: siempre se necesita para ego_frame ---
        ego_xy_hist_world = ego[:, 0:2].astype(np.float32)
        ego_center = ego_xy_hist_world[-1].copy()
        heading = estimate_heading_from_ego_history(ego_xy_hist_world)

        # --- mapa local opcional ---
        if self.use_map:
            sid = int(self.scene_id[idx])

            if sid not in self._segments_by_scene:
                raise KeyError(
                    f"No hay mapa cargado para scene_id={sid}. "
                    f"Dataset={self.dataset}. "
                    f"Mapas cargados={sorted(self._segments_by_scene.keys())}. "
                    f"scene_names={self.scene_names}"
                )

            segs_world = self._segments_by_scene[sid]

            map_segments, map_mask = extract_local_segments(
                segs_world=segs_world,
                ego_center_xy=ego_center,
                heading=heading,
                radius=self.map_radius,
                max_segments=self.map_max_segments,
                prefilter_margin=self.prefilter_margin,
            )
        else:
            map_segments, map_mask = None, None

        # --- tu transform actual para ego/neigh/gt ---
        if self.ego_frame:
             ego, neighbors, gt = self._ego_transform(ego, neighbors, gt, ego_center, heading)

        ego_t = torch.from_numpy(ego).float()
        neigh_t = torch.from_numpy(neighbors).float()
        gt_t = torch.from_numpy(gt).float()

        if not self.use_map:
            return ego_t, neigh_t, gt_t

        map_segs_t = torch.from_numpy(map_segments).float()
        map_mask_t = torch.from_numpy(map_mask.astype(np.bool_))
        ego_center_t = torch.from_numpy(ego_center.astype(np.float32))          # (2,)
        heading_t = torch.tensor([heading], dtype=torch.float32)                # (1,)
        return ego_t, neigh_t, gt_t, map_segs_t, map_mask_t, ego_center_t, heading_t
    
def get_current_cost_weights(predictor):
    """
    Lee los pesos actuales de la función de costo.
    Funciona para Predictor normal y PredictorVAE.
    """
    with torch.no_grad():
        if hasattr(predictor, "plan_net"):
            decoder = predictor.plan_net
        elif hasattr(predictor, "ego_decoder"):
            decoder = predictor.ego_decoder
        else:
            return {}

        raw_weights = decoder.cost_mlp(decoder.dummy_input)
        weights = F.softplus(raw_weights) + 1e-3
        weights = weights.squeeze(0).detach().cpu().numpy()

        names = [
            "acc",
            "jerk",
            "steer",
            "steer_change",
            "collision",
            "speed_limit",
            "endpoint_goal",
        ]

        weights_norm = weights / (weights.sum() + 1e-8)

        logs = {}
        for i, name in enumerate(names):
            logs[f"cost_weights/{name}"] = float(weights[i])
            logs[f"cost_weights_norm/{name}"] = float(weights_norm[i])

        return logs

# =========================================================
# Helpers for weights/masks (robusto)
# =========================================================
def _neighbor_presence_mask_from_weights(weights: torch.Tensor, N: int, T: int, device=None) -> torch.Tensor:
    """
    Devuelve máscara booleana (B, N, T, 1) indicando presencia del vecino por frame.
    - Si weights ya viene como (B,N,T,1) o (B,N,T,2) -> usa weights[...,0]
    - Si weights viene como (B,N,1,1) -> expande a T
    - Si weights viene como (B,N) -> expande a (B,N,T,1)
    """
    if device is None:
        device = weights.device

    if weights is None:
        # si no hay weights, asume todos presentes
        return torch.ones((1, N, T, 1), dtype=torch.bool, device=device)

    w = weights

    # Normaliza dims
    if w.ndim == 4:
        # (B,N,T,C)
        mask = w[..., 0:1] > 0.5
        # si T no coincide, intenta arreglar
        if mask.shape[2] != T:
            if mask.shape[2] == 1:
                mask = mask.expand(-1, -1, T, -1)
            else:
                mask = mask[:, :, :T, :]
        return mask
    elif w.ndim == 3:
        # (B,N,T)
        mask = w.unsqueeze(-1) > 0.5
        if mask.shape[2] != T:
            if mask.shape[2] == 1:
                mask = mask.expand(-1, -1, T, -1)
            else:
                mask = mask[:, :, :T, :]
        return mask
    elif w.ndim == 2:
        # (B,N)
        return (w > 0.5).unsqueeze(-1).unsqueeze(-1).expand(-1, -1, T, 1)
    else:
        raise ValueError(f"weights shape inesperado: {w.shape}")


# =========================================================
# Loss + Selection
# =========================================================
def MFMA_loss(plans, predictions, scores, ground_truth, weights, best_mode: Optional[torch.Tensor] = None, ego_in_pred_loss: bool = True):

    B, M, T, _ = plans.shape
    _, _, N, _, _ = predictions.shape

    # Máscara de vecinos presentes (B,N,T,1)
    neigh_mask = _neighbor_presence_mask_from_weights(weights, N=N, T=T, device=plans.device)
    neigh_any  = neigh_mask.any(dim=2, keepdim=True)  # (B,N,1,1)
    predictions_masked = predictions * neigh_any[:, None].float()

    if best_mode is None:
    
        # ---- Selección best_mode: suma de errores por modo (sin promediar)
        # Ego: suma sobre T y xy → (B, M)
        ego_loss_per_mode = F.smooth_l1_loss(plans[:, :, :, :2], ground_truth[:, None, 0, :, :2].expand(-1, M, -1, -1), reduction='none').sum(dim=[-1, -2])  

        # Vecinos: suma sobre xy → (B, M, N, T), luego suma sobre N y T enmascarando ausentes → (B, M)
        nei_loss_per_mode = F.smooth_l1_loss( predictions_masked[:, :, :, :, :2], ground_truth[:, None, 1:, :, :2].expand(-1, M, -1, -1, -1), reduction='none').sum(dim=-1) 
        nei_loss_per_mode = (nei_loss_per_mode * neigh_mask[:, None, :, :, 0].float()).sum(dim=[-1, -2])  # (B, M)

        # Suma conjunta: ego + vecinos (sin normalizar)
        joint_loss_per_mode = ego_loss_per_mode + nei_loss_per_mode  # (B, M)
        best_mode = torch.argmin(joint_loss_per_mode, dim=-1)  # (B,)

    score_loss = F.cross_entropy(scores, best_mode)

    # Seleccionar modo ganador
    best_mode_plan = plans[torch.arange(B, device=plans.device), best_mode]               # (B,T,C)
    best_mode_pred = predictions_masked[torch.arange(B, device=plans.device), best_mode]  # (B,N,T,2)

    # Trabajar solo con xy
    best_mode_plan_xy = best_mode_plan[:, :, :2]     # (B,T,2)
    best_mode_pred_xy = best_mode_pred[:, :, :, :2]  # (B,N,T,2)

    prediction_all   = torch.cat([best_mode_plan_xy.unsqueeze(1), best_mode_pred_xy], dim=1)  # (B,1+N,T,3)

    # ---- pred_loss sobre modo ganador: suma de errores (sin promediar)

    # Ego: solo si ego_in_pred_loss=True (con planning se supervisa vía imitation_loss)
    if ego_in_pred_loss:
        ego_l = F.smooth_l1_loss(prediction_all[:, 0, :, :2], ground_truth[:, 0, :, :2], reduction='sum')
    else:
        ego_l = torch.tensor(0.0, device=plans.device)
    # pred_loss = ego_l

    # Vecinos
    gt_nei_xy = ground_truth[:, 1:, :, :2]                          # (B, N, T, 2)
    pred_nei_xy = prediction_all[:, 1:, :, :2]                     # (B, N, T, 2)

    nei_l = F.smooth_l1_loss(
        pred_nei_xy,
        gt_nei_xy,
        reduction="none",
    ).sum(dim=-1, keepdim=True)                                    # (B, N, T, 1)

    nei_l = (nei_l * neigh_mask.float()).sum()                     # escalar

    pred_loss = ego_l + nei_l

    # =========================================================
    # 5) Total
    # =========================================================
    total = 0.5 * pred_loss + score_loss

    return total, pred_loss, score_loss, best_mode


# ==================================================
# Loss for VAE
# ==================================================

def VAE_loss(plans, predictions, ground_truth, weights, mu, logvar, ego_in_pred_loss: bool = True, beta: float = 1.0, prior_mu: Optional[torch.Tensor] = None, prior_logvar: Optional[torch.Tensor] = None):

    # plans:       (B, 1, T, 3)   -> (B, T, 3)
    # predictions: (B, 1, N, T, 2)-> (B, N, T, 2)
    plans = plans[:, 0]
    predictions = predictions[:, 0]

    B, T, _ = plans.shape
    _, N, _, _ = predictions.shape

    # neigh_mask: (B, N, T, 1)
    # indica si cada vecino está presente en cada timestep
    neigh_mask = _neighbor_presence_mask_from_weights( weights, N=N, T=T, device=plans.device)

    # neigh_any: (B, N, 1, 1)
    # indica si cada vecino apareció al menos una vez
    neigh_any = neigh_mask.any(dim=2, keepdim=True).float()
    predictions_masked = predictions * neigh_any

    # Pérdida de predicción / reconstrucción
    pred_loss = torch.tensor(0.0, device=plans.device)

    # Pérdida del ego
    if ego_in_pred_loss:
        ego_pred_xy = plans[:, :, :2]           # (B, T, 2)
        ego_gt_xy   = ground_truth[:, 0, :, :2] # (B, T, 2)

        ego_l = F.smooth_l1_loss(ego_pred_xy, ego_gt_xy, reduction='sum')
        pred_loss = pred_loss + ego_l

    # Pérdida de vecinos
    gt_nei_xy   = ground_truth[:, 1:, :, :2]       # (B, N, T, 2)
    pred_nei_xy = predictions_masked[:, :, :, :2]  # (B, N, T, 2)

    # Error por vecino y por tiempo
    # salida: (B, N, T, 1)
    nei_l = F.smooth_l1_loss(pred_nei_xy, gt_nei_xy, reduction='none').sum(dim=-1, keepdim=True)

    # Solo contar timesteps válidos según neigh_mask
    nei_l = (nei_l * neigh_mask.float()).sum()
 
    pred_loss = pred_loss + nei_l

    
    if prior_mu is not None and prior_logvar is not None:
        var_q = torch.exp(logvar)
        var_p = torch.exp(prior_logvar)

        kl = 0.5 * (prior_logvar - logvar + (var_q + (mu - prior_mu).pow(2)) / var_p - 1.0)

        # Sumamos sobre latent_dim y promediamos sobre batch
        kl_loss = kl.sum(dim=1).mean()

    else:

        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1).mean()

    total_loss = pred_loss + beta * kl_loss

    return total_loss, pred_loss, kl_loss

def select_future(plans, predictions, scores, best_mode: Optional[torch.Tensor] = None):
    """
    Seleccionar el mejor futuro basado en los scores (inferencia) o best_mode (entrenamiento)
    """

    B = plans.shape[0]

    if best_mode is None:
        best_mode = torch.argmax(scores, dim=-1)
    
    best_mode = best_mode.to(plans.device).long()

    plan = plans[torch.arange(B, device=plans.device), best_mode]
    prediction = predictions[torch.arange(B, device=plans.device), best_mode]
    return plan, prediction


def motion_metrics(plan_trajectory, prediction_trajectories, ground_truth_trajectories, weights):
    """
    plan_trajectory: (B, T, 3)
    prediction_trajectories: (B, N, T, 2)
    ground_truth_trajectories: (B, 1+N, T, F)
    weights: máscara/pesos para vecinos (idealmente 0/1)
    """
    B, T, _ = plan_trajectory.shape
    N = prediction_trajectories.shape[1]

    neigh_mask = _neighbor_presence_mask_from_weights(weights, N=N, T=T, device=plan_trajectory.device)  # (B,N,T,1)
    neigh_any = neigh_mask.any(dim=2, keepdim=True)  # (B,N,1,1)

    # planning
    plan_distance = torch.norm(plan_trajectory[:, :, :2] - ground_truth_trajectories[:, 0, :, :2], dim=-1)  # (B,T)
    plannerADE = torch.mean(plan_distance)
    plannerFDE = torch.mean(plan_distance[:, -1])

    # prediction
    pred_distance = torch.norm(
        prediction_trajectories[:, :, :, :2] - ground_truth_trajectories[:, 1:, :, :2],
        dim=-1,
        keepdim=True
    )  # (B,N,T,1)

    # ADE por vecino (promedio en T), luego promedio sobre vecinos presentes
    pred_ade_per_nei = pred_distance.mean(dim=2, keepdim=True)  # (B,N,1,1)
    predictorADE = (pred_ade_per_nei * neigh_any.float()).sum() / neigh_any.float().sum().clamp_min(1.0)

    pred_fde_per_nei = pred_distance[:, :, -1:, :]  # (B,N,1,1)
    predictorFDE = (pred_fde_per_nei * neigh_any.float()).sum() / neigh_any.float().sum().clamp_min(1.0)

    return plannerADE.item(), plannerFDE.item(), predictorADE.item(), predictorFDE.item()

def bicycle_model(control: torch.Tensor,
                  current_state: torch.Tensor,
                  dt: Union[torch.Tensor, float] = 0.4,
                  L: float = 0.5,
                  max_delta: float = 0.6,
                  max_a: float = 5.0):
    """
    Kinematic bicycle model (differentiable).

    control: (B, T, 2) = [accel, steering_angle]
    current_state:
        (B, 6) = [x, y, vx, vy, ax, ay]
        or
        (B, 4) = [x, y, theta, v]
    dt: float or scalar tensor (Theseus aux var)
    returns: (B, T, 4) = [x, y, theta, v]
    """
    if not torch.is_tensor(dt):
        dt = torch.tensor(dt, device=control.device, dtype=control.dtype)
    else:
        dt = dt.to(device=control.device, dtype=control.dtype)

    x0 = current_state[:, 0]
    y0 = current_state[:, 1]

    if current_state.shape[1] >= 6:
        vx0 = current_state[:, 2]
        vy0 = current_state[:, 3]
        theta0 = torch.atan2(vy0, vx0)
        v0 = torch.hypot(vx0, vy0)
    else:
        theta0 = current_state[:, 2]
        v0 = current_state[:, 3]

    a = control[:, :, 0].clamp(-max_a, max_a)
    delta = control[:, :, 1].clamp(-max_delta, max_delta)

    v = torch.clamp(v0.unsqueeze(1) + torch.cumsum(a * dt, dim=1), min=0.0)
    theta = theta0.unsqueeze(1) + torch.cumsum((v / L) * torch.tan(delta) * dt, dim=1)

    x = x0.unsqueeze(1) + torch.cumsum(v * torch.cos(theta) * dt, dim=1)
    y = y0.unsqueeze(1) + torch.cumsum(v * torch.sin(theta) * dt, dim=1)

    return torch.stack([x, y, theta, v], dim=-1)

def ddr_model(control: torch.Tensor,
              current_state: torch.Tensor,
              dt: Union[torch.Tensor, float] = 0.4,
              max_a: float = 5.0,
              max_v: float = 1.5,
              max_omega: float = 1.5):
    """
    Differential Drive Robot model, versión [accel, omega].

    control:
        (B, T, 2) = [linear_accel, angular_velocity]

    current_state:
        (B, 6) = [x, y, vx, vy, ax, ay]
        or
        (B, 4) = [x, y, theta, v]

    returns:
        (B, T, 4) = [x, y, theta, v]
    """

    if not torch.is_tensor(dt):
        dt = torch.tensor(dt, device=control.device, dtype=control.dtype)
    else:
        dt = dt.to(device=control.device, dtype=control.dtype)

    x0 = current_state[:, 0]
    y0 = current_state[:, 1]

    if current_state.shape[1] >= 6:
        vx0 = current_state[:, 2]
        vy0 = current_state[:, 3]
        theta0 = torch.atan2(vy0, vx0)
        v0 = torch.hypot(vx0, vy0)
    else:
        theta0 = current_state[:, 2]
        v0 = current_state[:, 3]

    a = control[:, :, 0].clamp(-max_a, max_a)
    omega = control[:, :, 1].clamp(-max_omega, max_omega)

    v = v0.unsqueeze(1) + torch.cumsum(a * dt, dim=1)
    v = torch.clamp(v, min=0.0, max=max_v)

    theta = theta0.unsqueeze(1) + torch.cumsum(omega * dt, dim=1)

    x = x0.unsqueeze(1) + torch.cumsum(v * torch.cos(theta) * dt, dim=1)
    y = y0.unsqueeze(1) + torch.cumsum(v * torch.sin(theta) * dt, dim=1)

    return torch.stack([x, y, theta, v], dim=-1)