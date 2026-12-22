import random
import numpy as np
import torch
import logging
import os
from torch.utils.data import Dataset
from torch.nn import functional as F
from typing import Tuple, Optional
from utils.test_utils.map_util import *
from typing import Union

# =========================================================
# Logging + Reproducibility
# =========================================================
def initLogging(log_file: str, level: str = "INFO"):
    root_logger = logging.getLogger()
    for handler in list(root_logger.handlers):
        root_logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(
        "[%(levelname)s %(asctime)s] %(message)s",
        datefmt="%m-%d %H:%M:%S",
    )
    root_logger.setLevel(getattr(logging, level, logging.INFO))

    file_handler = logging.FileHandler(log_file, mode="w")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)
    root_logger.addHandler(stream_handler)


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
        "omega",
        "omega_change",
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
        self._polys_by_scene = None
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
            self._polys_by_scene = {
                int(sid): polys
                for sid, polys in polys_by_scene.items()
            }

            self._segments_by_scene = {
                int(sid): polylines_to_segments(polys)
                for sid, polys in polys_by_scene.items()
            }

            # print(f"[DrivingData] dataset={self.dataset}")
            # print(f"[DrivingData] scene_names={self.scene_names}")
            # print(f"[DrivingData] loaded map scene ids={sorted(self._segments_by_scene.keys())}")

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
class PredictionData(Dataset):
    """
    Dataset para prediction-only.

    Espera un .npz con:
        agents:        (N, A, obs_len, 7)
                       [x,y,vx,vy,ax,ay,flag]

        future_agents: (N, A, pred_len, 6)
                       [x,y,vx,vy,ax,ay]

        agent_mask:    (N, A) bool

    Devuelve:
        agents:        (A, obs_len, 6)
        future_agents: (A, pred_len, 6)
        agent_mask:    (A,)

    No usa:
        ego
        neighbors
        mapa
        planner
    """

    def __init__(
        self,
        npz_path: str,
    ):
        assert (
            npz_path.endswith(".npz")
            and os.path.isfile(npz_path)
        ), f"Archivo inválido: {npz_path}"

        data = np.load(
            npz_path,
            allow_pickle=False,
        )

        required = [
            "agents",
            "future_agents",
            "agent_mask",
        ]

        for key in required:
            if key not in data.files:
                raise KeyError(
                    f"PredictionData requiere '{key}'. "
                    f"Keys encontradas: {data.files}"
                )

        agents = data["agents"].astype(np.float32)

        # El flag ya está representado por agent_mask.
        # La red recibe solamente las 6 features físicas.
        self.agents = agents[..., :6]

        self.future = data[
            "future_agents"
        ].astype(np.float32)

        self.agent_mask = data[
            "agent_mask"
        ].astype(np.bool_)

        assert self.agents.ndim == 4
        assert self.agents.shape[-1] == 6

        assert self.future.ndim == 4
        assert self.future.shape[-1] >= 2

        assert self.agent_mask.ndim == 2

        assert (
            self.agents.shape[0]
            == self.future.shape[0]
            == self.agent_mask.shape[0]
        )

        assert (
            self.agents.shape[1]
            == self.future.shape[1]
            == self.agent_mask.shape[1]
        )

        print(
            f"[PredictionData] samples={len(self.agents)}, "
            f"max_agents={self.agents.shape[1]}, "
            f"obs_len={self.agents.shape[2]}, "
            f"pred_len={self.future.shape[2]}"
        )

    def __len__(self):
        return self.agents.shape[0]

    def __getitem__(self, idx):

        agents = torch.from_numpy(
            self.agents[idx].copy()
        ).float()

        future = torch.from_numpy(
            self.future[idx].copy()
        ).float()

        mask = torch.from_numpy(
            self.agent_mask[idx].copy()
        ).bool()

        return agents, future, mask
def get_current_cost_weights(predictor):
    """
    Lee los pesos actuales de la función de costo.

    Para pesos globales:
        devuelve los pesos aprendidos.

    Para pesos contextuales:
        no existe un único vector global de pesos, así que no se
        pueden obtener sin una muestra/contexto real.
    """

    with torch.no_grad():

        if hasattr(predictor, "plan_net"):
            decoder = predictor.plan_net

        elif hasattr(predictor, "ego_decoder"):
            decoder = predictor.ego_decoder

        else:
            return {}

        # =====================================================
        # PESOS CONTEXTUALES
        # =====================================================
        if getattr(decoder, "contextual_cost_weights", False):
            return {}

        # =====================================================
        # PESOS GLOBALES
        # =====================================================
        raw_weights = decoder.cost_mlp(decoder.dummy_input)

        weights = F.softplus(raw_weights) + 1e-3
        weights = weights.squeeze(0).detach().cpu().numpy()

        names = [
            "acc",
            "jerk",
            "omega",
            "omega_change",
            "collision",
            "speed_limit",
            "endpoint_goal",
        ]

        if len(weights) == 8:
            names.append("obstacle")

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

def prediction_multimodal_metrics(
    predictions,
    ground_truth,
    agent_mask,
    scores=None,
):
    """
    Métricas para predicción multiagente multimodal.

    predictions:
        (B, M, A, T, 2)

    ground_truth:
        (B, A, T, F)
        se usan únicamente x,y

    agent_mask:
        (B, A)
        True = agente válido

    scores:
        (B, M), opcional.
        Si existe, ADE/FDE se calculan sobre el modo más probable.

    Returns:
        dict con sumas y conteo para agregación global.
    """

    gt_xy = ground_truth[..., :2]

    B, M, A, T, _ = predictions.shape

    # =========================================
    # Distancia euclidiana
    # =========================================

    gt_expanded = gt_xy[:, None].expand(
        -1,
        M,
        -1,
        -1,
        -1,
    )

    dist = torch.norm(
        predictions - gt_expanded,
        dim=-1,
    )
    # (B, M, A, T)

    # =========================================
    # ADE/FDE por modo y agente
    # =========================================

    ade_per_mode = dist.mean(dim=-1)
    # (B, M, A)

    fde_per_mode = dist[..., -1]
    # (B, M, A)

    valid = agent_mask.bool()
    num_agents = valid.sum()

    # =========================================
    # Top-1 según score
    # =========================================

    if scores is not None:

        best_score_mode = scores.argmax(dim=1)
        # (B,)

        batch_idx = torch.arange(
            B,
            device=predictions.device,
        )

        top1_ade = ade_per_mode[
            batch_idx,
            best_score_mode,
        ]
        # (B,A)

        top1_fde = fde_per_mode[
            batch_idx,
            best_score_mode,
        ]

    else:

        # útil después para VAE si no existen scores
        top1_ade = ade_per_mode[:, 0]
        top1_fde = fde_per_mode[:, 0]

    # =========================================
    # Oracle best-of-M por agente
    # =========================================

    minade = ade_per_mode.min(dim=1).values
    # (B,A)

    minfde = fde_per_mode.min(dim=1).values
    # (B,A)

    # =========================================
    # Solo agentes válidos
    # =========================================

    return {
        "ADE_sum": top1_ade[valid].sum().item(),
        "FDE_sum": top1_fde[valid].sum().item(),

        "minADE_sum": minade[valid].sum().item(),
        "minFDE_sum": minfde[valid].sum().item(),

        "num_agents": num_agents.item(),
    }
def prediction_mfma_loss(
    predictions,
    scores,
    ground_truth,
    agent_mask,
):
    """
    Loss multimodal para prediction-only.

    predictions:
        (B, M, A, T, 2)

    scores:
        (B, M)

    ground_truth:
        (B, A, T, F)

    agent_mask:
        (B, A)

    returns:
        loss
        metrics
    """

    B, M, A, T, _ = predictions.shape

    gt_xy = ground_truth[..., :2]

    # (B,A,T,1)
    mask = (
        agent_mask[:, :, None, None]
        .expand(-1, -1, T, 1)
        .float()
    )

    # ======================================
    # Error por modo
    # ======================================

    B, M, A, T, _ = predictions.shape

    gt_expanded = gt_xy[:, None].expand(
        -1,
        M,
        -1,
        -1,
        -1,
    )

    error = F.smooth_l1_loss(
        predictions,
        gt_expanded,
        reduction="none",
    ).sum(dim=-1)

    # error:
    # (B,M,A,T)

    mask_mt = mask[..., 0][:, None]

    error_masked = error * mask_mt

    # Error total por modo y muestra.
    #
    # No importa usar suma para elegir best_mode
    # porque todos los modos de una misma muestra
    # tienen exactamente la misma máscara.
    error_per_mode = error_masked.sum(
        dim=(2, 3)
    )  # (B,M)

    best_mode = torch.argmin(
        error_per_mode,
        dim=1,
    )

    # ======================================
    # Score loss
    # ======================================

    score_loss = F.cross_entropy(
        scores,
        best_mode,
    )

    # ======================================
    # Seleccionar mejor modo
    # ======================================

    batch_idx = torch.arange(
        B,
        device=predictions.device,
    )

    best_prediction = predictions[
        batch_idx,
        best_mode,
    ]  # (B,A,T,2)

    # ======================================
    # Reconstruction loss
    # ======================================

    rec_error = F.smooth_l1_loss(
        best_prediction,
        gt_xy,
        reduction="none",
    ).sum(dim=-1)  # (B,A,T)

    valid = (
        agent_mask[:, :, None]
        .expand(-1, -1, T)
        .float()
    )

    # Normalizamos por agente-timestep válido.
    # denom = valid.sum().clamp_min(1.0)

    # pred_loss = (
    #     rec_error * valid
    # ).sum() / denom

    # Reconstrucción acumulada por escena,
    # promediada sobre el batch.
    # Reconstruction loss sobre la mejor hipótesis
    rec_error = F.smooth_l1_loss(
        best_prediction,
        gt_xy,
        reduction="none",
    ).sum(dim=-1)

    # (B, A, T)
    valid = (
        agent_mask[:, :, None]
        .expand(-1, -1, T)
        .float()
    )

    # Reconstrucción acumulada por escena,
    # promediada sobre el batch.
    pred_loss = (
        rec_error * valid
    ).sum() / B

    total_loss = (
        pred_loss
        + score_loss
    )

    metrics = prediction_metrics(
        best_prediction,
        ground_truth,
        agent_mask,
    )

    metrics["pred_loss"] = float(
        pred_loss.detach().item()
    )

    metrics["score_loss"] = float(
        score_loss.detach().item()
    )

    return total_loss, metrics
def compute_multimodal_pedestrian_metrics(
    predictions_all,
    ground_truth,
    collision_threshold=0.4,
):
    """
    predictions_all: (B, K, N, T, 2)
    ground_truth:     (B, 1+N, T, D)

    Returns:
        minADE
        minFDE
        JADE
        JFDE
    CR_JADE, CR_mean
    """
    gt = ground_truth[:, 1:, :, :2]
    pred = predictions_all[..., :2]

    B, K, N, T, _ = pred.shape

    valid_mask = (
        torch.sum(torch.abs(gt), dim=(2, 3)) > 0
    )

    dist = torch.norm(
        pred - gt[:, None],
        dim=-1
    )  # (B,K,N,T)

    ade_kn = dist.mean(dim=-1)
    fde_kn = dist[..., -1]

    # Marginal
    minade_bn = ade_kn.min(dim=1).values
    minfde_bn = fde_kn.min(dim=1).values

    marginal_minADE = minade_bn[valid_mask]
    marginal_minFDE = minfde_bn[valid_mask]

    # Joint
    mask = valid_mask.float()
    valid_count = mask.sum(dim=1).clamp(min=1.0)

    joint_ade_k = (
        ade_kn * mask[:, None, :]
    ).sum(dim=-1) / valid_count[:, None]

    joint_fde_k = (
        fde_kn * mask[:, None, :]
    ).sum(dim=-1) / valid_count[:, None]

    jade_values, jade_idx = joint_ade_k.min(dim=1)
    jfde_values, jfde_idx = joint_fde_k.min(dim=1)

    # CR@minJADE
    batch_ids = torch.arange(
        B,
        device=pred.device
    )

    pred_jade = pred[
        batch_ids,
        jade_idx
    ]  # (B,N,T,2)

    pair_dist = torch.norm(
        pred_jade[:, :, None]
        - pred_jade[:, None, :],
        dim=-1
    )  # (B,N,N,T)

    valid_pairs = (
        valid_mask[:, :, None]
        & valid_mask[:, None, :]
    )

    eye = torch.eye(
        N,
        dtype=torch.bool,
        device=pred.device
    ).unsqueeze(0)

    valid_pairs = valid_pairs & ~eye

    collision = (
        pair_dist < collision_threshold
    )

    collision = (
        collision
        & valid_pairs[..., None]
    )

    collided_agent = (
        collision
        .any(dim=-1)
        .any(dim=-1)
    )

    collided_agent = (
        collided_agent
        & valid_mask
    )

    collision_rate_scene = (
        collided_agent.float().sum(dim=1)
        / valid_count
    )
    valid_scene = valid_mask.any(dim=1)

    # CRmean counts each valid agent at most once per hypothesis, then
    # averages the per-hypothesis rates. Scenes with fewer than two
    # pedestrians have no meaningful pairwise collision rate.
    valid_collision_scene = valid_count >= 2
    pair_dist_all = torch.norm(
        pred[:, :, :, None] - pred[:, :, None, :, :], dim=-1
    )  # (B,K,N,N,T)
    valid_pairs_all = (
        valid_mask[:, None, :, None]
        & valid_mask[:, None, None, :]
    )
    eye_all = torch.eye(N, dtype=torch.bool, device=pred.device)[None, None]
    collision_all = (
        (pair_dist_all < collision_threshold)
        & valid_pairs_all[..., None]
        & ~eye_all[..., None]
    )
    collided_all = collision_all.any(dim=-1).any(dim=-1)  # (B,K,N)
    cr_mean_scene = (
        (collided_all.float() * valid_mask[:, None, :]).sum(dim=-1)
        / valid_count[:, None].clamp_min(1)
    ).mean(dim=1)

    return {
        "minADE": marginal_minADE,
        "minFDE": marginal_minFDE,
        "JADE": jade_values[valid_scene],
        "JFDE": jfde_values[valid_scene],
        "CR_JADE": collision_rate_scene[valid_collision_scene],
        "CR_mean": cr_mean_scene[valid_collision_scene],
        "jade_idx": jade_idx,
        "jfde_idx": jfde_idx,
    }
# ==================================================
# Loss for VAE
# ==================================================
def prediction_metrics(
    prediction,
    ground_truth,
    agent_mask,
):
    """
    prediction:
        (B,A,T,2)

    ground_truth:
        (B,A,T,F)

    agent_mask:
        (B,A)
    """

    gt_xy = ground_truth[..., :2]

    dist = torch.norm(
        prediction - gt_xy,
        dim=-1,
    )  # (B,A,T)

    valid = agent_mask.float()

    # ======================================
    # ADE por agente
    # ======================================

    ade_agent = dist.mean(dim=-1)

    ade = (
        ade_agent * valid
    ).sum() / valid.sum().clamp_min(1.0)

    # ======================================
    # FDE por agente
    # ======================================

    fde_agent = dist[..., -1]

    fde = (
        fde_agent * valid
    ).sum() / valid.sum().clamp_min(1.0)

    return {
        "ADE": float(ade.detach().item()),
        "FDE": float(fde.detach().item()),
    }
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
def prediction_vae_loss(
    predictions,
    ground_truth,
    agent_mask,
    mu,
    logvar,
    prior_mu=None,
    prior_logvar=None,
    beta=1.0,
):
    """
    VAE loss para prediction-only.

    predictions:
        (B,1,A,T,2)
        o
        (B,A,T,2)

    ground_truth:
        (B,A,T,F)

    agent_mask:
        (B,A)
    """

    # Entrenamiento VAE usa una muestra.
    if predictions.ndim == 5:
        predictions = predictions[:, 0]

    gt_xy = ground_truth[..., :2]

    B, A, T, _ = predictions.shape

    valid = (
        agent_mask[:, :, None]
        .expand(-1, -1, T)
        .float()
    )

    # ======================================
    # Reconstruction
    # ======================================

    rec = F.smooth_l1_loss(
        predictions,
        gt_xy,
        reduction="none",
    ).sum(dim=-1)

    denom = valid.sum().clamp_min(1.0)

    pred_loss = (
        rec * valid
    ).sum() / denom

    # ======================================
    # KL
    # ======================================

    if (
        prior_mu is not None
        and prior_logvar is not None
    ):

        var_q = torch.exp(logvar)
        var_p = torch.exp(prior_logvar)

        kl = 0.5 * (
            prior_logvar
            - logvar
            + (
                var_q
                + (mu - prior_mu).pow(2)
            ) / var_p
            - 1.0
        )

        # Todo excepto batch.
        kl_loss = kl.reshape(
            kl.shape[0],
            -1,
        ).sum(dim=1).mean()

    else:

        kl = -0.5 * (
            1
            + logvar
            - mu.pow(2)
            - logvar.exp()
        )

        kl_loss = kl.reshape(
            kl.shape[0],
            -1,
        ).sum(dim=1).mean()

    # ======================================
    # Total
    # ======================================

    loss = (
        pred_loss
        + beta * kl_loss
    )

    metrics = prediction_metrics(
        predictions,
        ground_truth,
        agent_mask,
    )

    metrics["pred_loss"] = float(
        pred_loss.detach().item()
    )

    metrics["kl_loss"] = float(
        kl_loss.detach().item()
    )

    return loss, metrics

def kl_gaussian_loss(
    mu,
    logvar,
    prior_mu=None,
    prior_logvar=None,
):
    """
    KL(q || p).

    Si prior_mu/prior_logvar son None:
        p(z) = N(0, I)

    Si existen:
        p(z) = N(prior_mu, prior_var)
    """

    if (
        prior_mu is not None
        and prior_logvar is not None
    ):

        var_q = torch.exp(logvar)
        var_p = torch.exp(prior_logvar)

        kl = 0.5 * (
            prior_logvar
            - logvar
            + (
                var_q
                + (mu - prior_mu).pow(2)
            ) / var_p
            - 1.0
        )

    else:

        kl = -0.5 * (
            1
            + logvar
            - mu.pow(2)
            - logvar.exp()
        )

    kl_loss = kl.reshape(
        kl.shape[0],
        -1,
    ).sum(dim=1).mean()

    return kl_loss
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

def average_prediction_metrics(
    metrics_list
):
    if len(metrics_list) == 0:
        return {}

    keys = metrics_list[0].keys()

    return {
        key: float(
            np.mean([
                m[key]
                for m in metrics_list
                if key in m
            ])
        )
        for key in keys
    }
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
