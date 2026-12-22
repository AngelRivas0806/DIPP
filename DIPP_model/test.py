from html import parser
from xml.parsers.expat import model
import torch
import argparse
import numpy as np
import os
import logging
import subprocess
import sys
import csv
import json
import math
from pathlib import Path
from tqdm import tqdm
from torch.utils.data import DataLoader
from utils.test_utils.plot_eth_ucy_video import (
    get_video_info,
    load_scene_homography,
    get_video_frame,
    plot_prediction_sample,
    plot_sample,
    world_to_image,
)
from model.predictorvae import PredictorVAE
from model.predictor import Predictor
from model.planner import MotionPlanner
from utils.test_utils.map_util import point_in_any_polygon
from utils.train_utils import *
from utils.test_utils.visualization import save_visualizations_from_samples
import warnings

warnings.filterwarnings(
    "ignore",
    message="The PyTorch API of nested tensors is in prototype stage.*",
    category=UserWarning
)

# =========================================================
# Utils
# =========================================================

def save_prediction_video_visualizations(
    vis_samples,
    vis_rows,
    test_set_path,
    scene,
    save_dir,
    predictor_type,
    scene_root=None,
):
    """
    Genera las visualizaciones ETH-UCY utilizando
    las predicciones calculadas durante el test.

    No vuelve a ejecutar inferencia.
    """

    if scene_root is None:
        project_root = os.path.dirname(
            os.path.abspath(__file__)
        )

        scene_root = os.path.abspath(
            os.path.join(
                project_root,
                "..",
                "datasets",
                scene,
            )
        )

    video_path = os.path.join(
        scene_root,
        "video.avi"
    )

    os.makedirs(save_dir, exist_ok=True)

    video_info = get_video_info(video_path)

    H = load_scene_homography(
        scene_root,
        video_info,
    )

    # Asociar índices del test con los peatones
    # seleccionados originalmente en el catálogo.
    reference_pids = {}

    for row in vis_rows:
        idx = int(row["test_sample_idx"])
        pid = int(row["ego_pid"])
        reference_pids.setdefault(idx, set()).add(pid)

    saved = 0

    with np.load(
        test_set_path,
        allow_pickle=False,
    ) as raw:

        for sample in vis_samples:

            idx = int(sample["sample_idx"])

            center_frame = int(
                raw["center_frame"][idx]
            )

            frame, video_idx, time_seconds = (
                get_video_frame(
                    video_path,
                    center_frame,
                    offset=-1,
                )
            )

            agents_world = (
                raw["agents"][idx, :, :, :2]
                .astype(np.float32)
            )

            future_world = (
                raw["future_agents"][idx, :, :, :2]
                .astype(np.float32)
            )

            agent_mask = (
                raw["agent_mask"][idx]
                .astype(bool)
            )

            agent_ids = (
                raw["agent_ids"][idx]
                if "agent_ids" in raw.files
                else None
            )

            predictions = np.asarray(
                sample["predictions"],
                dtype=np.float32,
            )

            # Comprobar dimensiones.
            if predictions.ndim != 4:
                raise ValueError(
                    f"sample={idx}: predictions debe "
                    f"tener forma (K,A,T,2), "
                    f"recibido {predictions.shape}"
                )

            if predictions.shape[1] != len(agent_mask):
                raise ValueError(
                    f"sample={idx}: cantidad de agentes "
                    "incompatible con agent_mask."
                )

            # -----------------------------------------
            # Selección del futuro a mostrar
            # -----------------------------------------

            if predictor_type == "Predictor":

                selected_mode = int(
                    sample["selected_mode"]
                )

                selected_prediction = predictions[
                    selected_mode
                ]

            else:

                # CVAE: primera muestra, sin usar GT.
                selected_mode = 0
                selected_prediction = predictions[0]

            # -----------------------------------------
            # Agente de referencia del catálogo
            # -----------------------------------------

            reference_idx = None

            if agent_ids is not None:

                for pid in sorted(
                    reference_pids.get(idx, set())
                ):

                    matches = np.flatnonzero(
                        (agent_ids == pid) & agent_mask
                    )

                    if matches.size > 0:
                        reference_idx = int(matches[0])
                        break

            # -----------------------------------------
            # Figura
            # -----------------------------------------

            output_path = os.path.join(
                save_dir,
                f"sample_{idx:04d}.pdf"
            )

            title = (
                f"{scene} | {predictor_type} | "
                f"sample={idx} | "
                f"frame={center_frame} | "
                f"mode={selected_mode} | "
                f"t={time_seconds:.2f}s"
            )

            

            plot_prediction_sample(
                frame=frame,
                H=H,

                agents_world=agents_world,
                future_world=future_world,
                agent_mask=agent_mask,

                selected_prediction_world=(
                    selected_prediction
                ),

                all_predictions_world=(
                    predictions
                    if predictor_type == "PredictorVAE"
                    else None
                ),

                predictor_type=predictor_type,

                prediction_vis="all",
                reference_agent_index=None,
                agent_ids=agent_ids,

                show_all_samples=(
                    predictor_type == "PredictorVAE"
                ),

                title=title,
                save_path=output_path,
                show=False,
            )

            saved += 1

    return saved
def save_vanilla_video_visualizations(
    vis_samples,
    test_set_path,
    scene,
    save_dir,
    scene_root=None,
    map_radius=7.0,
    show_radius=False,
):
    """
    Reutiliza plot_sample() para dibujar Vanilla
    sobre el video original ETH-UCY.

    No vuelve a ejecutar el modelo.

    Utiliza las mismas predicciones obtenidas
    durante test_eth_ucy.py.
    """

    if scene_root is None:

        project_root = os.path.dirname(
            os.path.abspath(__file__)
        )

        scene_root = os.path.abspath(
            os.path.join(
                project_root,
                "..",
                "datasets",
                scene,
            )
        )

    video_path = os.path.join(
        scene_root,
        "video.avi",
    )

    os.makedirs(
        save_dir,
        exist_ok=True,
    )

    video_info = get_video_info(
        video_path
    )

    H = load_scene_homography(
        scene_root,
        video_info,
    )

    saved = 0

    with np.load(
        test_set_path,
        allow_pickle=False,
    ) as raw:

        if "center_frame" not in raw.files:
            raise KeyError(
                "El dataset no contiene center_frame."
            )

        for sample in vis_samples:

            idx = int(
                sample["sample_idx"]
            )

            center_frame = int(
                raw["center_frame"][idx]
            )

            frame, video_idx, time_seconds = (
                get_video_frame(
                    video_path,
                    center_frame,
                    offset=-1,
                )
            )

            # =====================================
            # Trayectorias ya calculadas en WORLD
            # =====================================

            ego_hist_world = np.asarray(
                sample["ego_hist"]
            )

            ego_gt_world = np.asarray(
                sample["ego_gt"]
            )

            neighbor_hist_world = np.asarray(
                sample["neighbors_hist"]
            )

            neighbor_gt_world = np.asarray(
                sample["neighbors_gt"]
            )

            neighbor_valid = np.asarray(
                sample["neighbors_valid"],
                dtype=bool,
            )

            # =====================================
            # Predictor / PredictorVAE
            # =====================================

            if sample["kind"] == "vanilla_vae":

                ego_samples_world = np.asarray(
                    sample["ego_samples_trajs"]
                )

                ego_pred_world = np.asarray(
                    sample["ego_final"]
                    if sample.get("planning_enabled", False)
                    else sample["ego_pred"]
                )

            elif sample["kind"] == "standard_topk":

                ego_samples_world = np.asarray(
                    sample["ego_topk_trajs"]
                )

                # Primera hipótesis: mayor score
                ego_pred_world = np.asarray(
                    sample.get(
                        "ego_final",
                        ego_samples_world[0],
                    )
                )

            else:
                raise ValueError(
                    "Tipo Vanilla no soportado: "
                    f"{sample['kind']}"
                )

            # =====================================
            # Mapa opcional
            # =====================================

            map_segments_img = None

            segments = sample.get(
                "map_segments"
            )

            map_mask = sample.get(
                "map_mask"
            )

            if segments is not None:

                segments = np.asarray(
                    segments,
                    dtype=np.float32,
                )

                if segments.ndim == 2 and segments.shape[1] == 4:
                    segments = segments.reshape(-1, 2, 2)

                if segments.ndim != 3 or segments.shape[1:] != (2, 2):
                    raise ValueError(
                        f"map_segments inválido: {segments.shape}"
                    )

                map_segments_img = world_to_image(
                    segments,
                    H,
                ).reshape(-1, 4)

            # =====================================
            # Salida
            # =====================================

            output_path = os.path.join(
                save_dir,
                f"sample_{idx:04d}.pdf",
            )

            title = (
                f"{scene} | Vanilla | "
                f"sample={idx} | "
                f"frame={center_frame} | "
                f"t={time_seconds:.2f}s"
            )

            plot_sample(
                frame=frame,
                H=H,

                ego_hist_world=ego_hist_world,
                ego_gt_world=ego_gt_world,

                neighbor_hist_world=neighbor_hist_world,
                neighbor_gt_world=neighbor_gt_world,
                neighbor_valid=neighbor_valid,

                ego_pred_world=ego_pred_world,
                neighbor_pred_world=None,

                task="vanilla",

                ego_samples_world=ego_samples_world,
                neighbor_samples_world=None,

                show_vae_samples=True,

                planner_all_samples=False,

                use_planning=sample.get(
                    "planning_enabled",
                    False,
                ),

                map_segments_img=map_segments_img,
                map_mask=map_mask,

                attn_ego=sample.get(
                    "attn_ego"
                ),

                map_center_world=sample.get(
                    "ego_center"
                ),

                map_radius=map_radius,

                show_map_segments=(
                    map_segments_img is not None
                ),

                show_attention=False,
                show_radius=show_radius,

                title=title,
                save_path=output_path,
                show=False,
            )

            saved += 1

    return saved
def load_visualization_samples(
    catalog_path,
    scene,
    test_set_path,
    task,
    num_vis_samples=20,
    min_neighbors=0,
):
    """
    Lee el catálogo y devuelve:
      - los índices válidos para el dataset del test;
      - la información original de las muestras.

    Para prediction, busca correspondencias por frame e ID.
    Para vanilla/joint, utiliza los índices de data_ego
    y comprueba los metadatos.
    """

    catalog_fields = []
    try:
        with open(catalog_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            catalog_fields = reader.fieldnames or []
            rows = [row for row in reader if row.get("scene") == scene]
    except FileNotFoundError:
        if task != "vanilla":
            raise
        rows = []

    if not rows and task != "vanilla":
        raise ValueError(
            f"No hay muestras para {scene} en {catalog_path}"
        )

    selected = []

    with np.load(test_set_path, allow_pickle=False) as data:
        if "center_frame" not in data.files:
            raise KeyError(
                "El dataset no contiene center_frame. "
                "No se pueden vincular las muestras de forma segura."
            )

        frames = data["center_frame"].astype(int)
        ego_ids = (
            data["ego_pid"].astype(int)
            if "ego_pid" in data.files else None
        )
        agent_ids = (
            data["agent_ids"]
            if "agent_ids" in data.files else None
        )
        neighbor_counts = None
        if task == "vanilla":
            dataset_scene = os.path.basename(
                os.path.dirname(os.path.dirname(os.path.abspath(test_set_path)))
            )
            if dataset_scene != scene:
                raise ValueError(
                    f"La escena solicitada ({scene}) no coincide con el dataset "
                    f"de evaluación ({dataset_scene}): {test_set_path}"
                )
            if ego_ids is None:
                raise KeyError(
                    "El dataset Vanilla no contiene ego_pid; no se puede "
                    "verificar la identidad de las muestras del catálogo."
                )
            if "neighbors" in data.files:
                neighbor_history = data["neighbors"]
                neighbor_counts = (
                    neighbor_history[:, :, -1, 6] > 0
                ).sum(axis=1)
            else:
                raise KeyError(
                    "El dataset Vanilla no contiene neighbors; no es posible "
                    "aplicar min_neighbors de forma segura."
                )

        for row in rows:
            frame = int(row["center_frame"])
            pid = int(row["ego_pid"])
            original_idx = int(row["sample_idx"])

            if task == "prediction":

                scene_to_id = {
                    "eth-hotel": 0,
                    "eth-univ": 1,
                    "ucy-zara01": 2,
                    "ucy-zara02": 3,
                    "ucy-univ": 4,
                }

                expected_scene_id = scene_to_id[scene]

                scene_ids = data["scene_id"].astype(int)
                masks = data["agent_mask"].astype(bool)

                candidates = np.flatnonzero(
                    (frames == frame)
                    & (scene_ids == expected_scene_id)
                )

                if agent_ids is not None:
                    candidates = [
                        int(i)
                        for i in candidates
                        if np.any(
                            (agent_ids[i] == pid)
                            & masks[i]
                        )
                    ]

                if len(candidates) != 1:
                    print(
                        f"[WARN] frame={frame}, pid={pid}: "
                        f"{len(candidates)} coincidencias. "
                        "Muestra omitida."
                    )
                    continue

                idx = int(candidates[0])

            elif task == "vanilla":
                # Catalog sample_idx belongs to its preprocessing step and is
                # not portable across step10/step20. Resolve by the stable
                # same-scene identity instead.
                candidates = np.flatnonzero(
                    (frames == frame)
                    & (ego_ids == pid)
                ) if ego_ids is not None else np.empty(0, dtype=int)
                if len(candidates) != 1:
                    continue
                idx = int(candidates[0])
                if neighbor_counts[idx] < min_neighbors:
                    continue

            else:
                idx = original_idx

                if idx < 0 or idx >= len(frames):
                    print(f"[WARN] Índice fuera de rango: {idx}")
                    continue

                if frames[idx] != frame:
                    print(f"[WARN] Frame no coincide: {idx}")
                    continue

                if ego_ids is not None and ego_ids[idx] != pid:
                    print(f"[WARN] Ego PID no coincide: {idx}")
                    continue

            if any(item["test_sample_idx"] == idx for item in selected):
                continue
            selected.append({
                **row,
                "test_sample_idx": idx,
            })

        if task == "vanilla" and len(selected) < num_vis_samples:
            eligible = np.flatnonzero(neighbor_counts >= min_neighbors)
            already_selected = {item["test_sample_idx"] for item in selected}
            remaining = [int(idx) for idx in eligible if int(idx) not in already_selected]
            needed = min(num_vis_samples - len(selected), len(remaining))
            if needed:
                positions = np.linspace(
                    0, len(remaining) - 1, num=needed, dtype=int
                )
                template_fields = catalog_fields or [
                    "scene", "step", "sample_idx", "center_frame", "ego_pid",
                    "neighbors", "raw_pedestrians", "considered", "missing",
                    "coverage", "category",
                ]
                step_dir = os.path.basename(
                    os.path.dirname(
                        os.path.dirname(
                            os.path.dirname(os.path.abspath(test_set_path))
                        )
                    )
                )
                step_value = step_dir[4:] if step_dir.startswith("step") else step_dir
                for position in positions:
                    idx = remaining[int(position)]
                    fallback_row = {field: "" for field in template_fields}
                    fallback_row.update({
                        "scene": scene,
                        "step": step_value,
                        "sample_idx": idx,
                        "center_frame": int(frames[idx]),
                        "ego_pid": int(ego_ids[idx]),
                        "neighbors": int(neighbor_counts[idx]),
                        "category": "dataset_fallback",
                        "test_sample_idx": idx,
                    })
                    selected.append(fallback_row)

    if not selected:
        raise ValueError(
            f"No hay muestras Vanilla compatibles en {scene} con "
            f"min_neighbors={min_neighbors}."
        )

    return selected
def compute_ade_fde(predictions, ground_truth):
    """
    predictions: (B, T, 2)
    ground_truth: (B, T, 2)
    """
    displacement = torch.norm(predictions - ground_truth, dim=-1)
    ade = torch.mean(displacement)
    fde = torch.mean(displacement[:, -1])
    return ade.item(), fde.item()

def compute_ego_multimodal_metrics(
    plan_trajs,
    ego_gt,
):
    """
    plan_trajs: (B,K,T,2/3/4)
    ego_gt:     (B,T,2)

    Returns por muestra:
        minADE: (B,)
        minFDE: (B,)
        best_ade_idx: (B,)
    """

    pred = plan_trajs[..., :2]

    dist = torch.norm(
        pred - ego_gt[:, None, :, :],
        dim=-1,
    )  # (B,K,T)

    ade_k = dist.mean(dim=-1)  # (B,K)
    fde_k = dist[..., -1]      # (B,K)

    minADE, best_ade_idx = ade_k.min(dim=1)
    minFDE = fde_k.min(dim=1).values

    return {
        "minADE": minADE,
        "minFDE": minFDE,
        "best_ade_idx": best_ade_idx,
    }


def compute_vanilla_robot_pedestrian_metrics(
    ego_trajectory,
    pedestrian_ground_truth,
    pedestrian_valid_mask,
    collision_threshold=0.4,
):
    """Retrospective sample-level robot/pedestrian metrics, in meters."""
    future_xy = pedestrian_ground_truth[..., :2]
    valid = (
        pedestrian_valid_mask.bool()
        & (future_xy.abs().sum(dim=(-1, -2)) > 0)
        & torch.isfinite(future_xy).all(dim=(-1, -2))
    )
    distances = torch.norm(
        ego_trajectory[:, None, :, :2] - future_xy,
        dim=-1,
    ).masked_fill(~valid[:, :, None], float("inf"))
    min_distance = distances.amin(dim=(1, 2))
    evaluable = valid.any(dim=1)
    collision = (min_distance < collision_threshold) & evaluable
    return evaluable, collision, min_distance
# def compute_multimodal_pedestrian_metrics(
#     predictions_all,
#     ground_truth,
#     collision_threshold=0.4,
# ):
#     """
#     Métricas multimodales para peatones.

#     predictions_all:
#         (B, K, N, T, 2)

#     ground_truth:
#         (B, 1+N, T, D)

#     collision_threshold:
#         Distancia entre centros por debajo de la cual
#         consideramos colisión peatón-peatón.

#     Returns:
#         minADE
#         minFDE
#         JADE
#         JFDE
#         CR_JADE
#     """

#     # =========================================================
#     # Ground truth de vecinos
#     # =========================================================

#     gt = ground_truth[
#         :, 1:, :, :2
#     ]  # (B,N,T,2)

#     pred = predictions_all[
#         ..., :2
#     ]  # (B,K,N,T,2)

#     B, K, N, T, _ = pred.shape

#     # =========================================================
#     # Vecinos válidos
#     # =========================================================

#     valid_mask = (
#         torch.sum(
#             torch.abs(gt),
#             dim=(2, 3)
#         ) > 0
#     )  # (B,N)

#     # =========================================================
#     # Error de posición
#     # =========================================================

#     dist = torch.norm(
#         pred - gt[:, None, :, :, :],
#         dim=-1
#     )  # (B,K,N,T)

#     ade_kn = dist.mean(
#         dim=-1
#     )  # (B,K,N)

#     fde_kn = dist[
#         ..., -1
#     ]  # (B,K,N)

#     # =========================================================
#     # MARGINAL: minADE / minFDE
#     #
#     # Cada peatón puede elegir un k diferente
#     # =========================================================

#     minade_bn = ade_kn.min(
#         dim=1
#     ).values  # (B,N)

#     minfde_bn = fde_kn.min(
#         dim=1
#     ).values  # (B,N)

#     marginal_minADE = minade_bn[
#         valid_mask
#     ]

#     marginal_minFDE = minfde_bn[
#         valid_mask
#     ]

#     # =========================================================
#     # JOINT: JADE / JFDE
#     # =========================================================

#     mask = valid_mask.float()

#     valid_count = mask.sum(
#         dim=1
#     ).clamp(min=1.0)  # (B,)

#     # ---------------------------------------------------------
#     # Error conjunto de cada futuro k
#     # ---------------------------------------------------------

#     joint_ade_k = (
#         ade_kn
#         * mask[:, None, :]
#     ).sum(dim=-1) / valid_count[:, None]

#     # (B,K)

#     joint_fde_k = (
#         fde_kn
#         * mask[:, None, :]
#     ).sum(dim=-1) / valid_count[:, None]

#     # (B,K)

#     # =========================================================
#     # Mejor futuro conjunto para JADE
#     # =========================================================

#     jade_values, jade_idx = joint_ade_k.min(
#         dim=1
#     )

#     # jade_values : (B,)
#     # jade_idx    : (B,)

#     # =========================================================
#     # Mejor futuro conjunto para JFDE
#     # =========================================================

#     jfde_values, jfde_idx = joint_fde_k.min(
#         dim=1
#     )

#     # =========================================================
#     # CR @ minJADE
#     #
#     # IMPORTANTE:
#     # utilizamos EL MISMO k que minimizó JADE
#     # =========================================================

#     batch_idx = torch.arange(
#         B,
#         device=pred.device
#     )

#     pred_jade = pred[
#         batch_idx,
#         jade_idx
#     ]  # (B,N,T,2)

#     # =========================================================
#     # Distancia peatón <-> peatón
#     #
#     # pred_i : (B,N,1,T,2)
#     # pred_j : (B,1,N,T,2)
#     #
#     # pair_dist : (B,N,N,T)
#     # =========================================================

#     pair_dist = torch.norm(
#         pred_jade[:, :, None, :, :]
#         - pred_jade[:, None, :, :, :],
#         dim=-1
#     )

#     # =========================================================
#     # Pares válidos
#     # =========================================================

#     valid_pairs = (
#         valid_mask[:, :, None]
#         & valid_mask[:, None, :]
#     )  # (B,N,N)

#     # ---------------------------------------------------------
#     # Eliminar diagonal:
#     #
#     # peatón i no puede colisionar consigo mismo
#     # ---------------------------------------------------------

#     eye = torch.eye(
#         N,
#         dtype=torch.bool,
#         device=pred.device
#     ).unsqueeze(0)

#     valid_pairs = (
#         valid_pairs
#         & ~eye
#     )

#     # =========================================================
#     # Colisión en cada timestep
#     # =========================================================

#     collision_bt = (
#         pair_dist
#         < collision_threshold
#     )

#     collision_bt = (
#         collision_bt
#         & valid_pairs[..., None]
#     )

#     # (B,N,N,T)

#     # =========================================================
#     # ¿El peatón i colisionó alguna vez con otro peatón?
#     #
#     # Primero cualquier timestep
#     # después cualquier otro agente
#     # =========================================================

#     collided_agent = (
#         collision_bt
#         .any(dim=-1)   # (B,N,N)
#         .any(dim=-1)   # (B,N)
#     )

#     # Solo agentes válidos
#     collided_agent = (
#         collided_agent
#         & valid_mask
#     )

#     # =========================================================
#     # Collision Rate por escena
#     #
#     # número de agentes que colisionan
#     # --------------------------------
#     # número de agentes válidos
#     # =========================================================

#     collision_rate_scene = (
#         collided_agent.float().sum(dim=1)
#         / valid_count
#     )  # (B,)

#     # =========================================================
#     # Quitar escenas sin vecinos válidos
#     # =========================================================

#     valid_scene = valid_mask.any(
#         dim=1
#     )

#     JADE = jade_values[
#         valid_scene
#     ]

#     JFDE = jfde_values[
#         valid_scene
#     ]

#     CR_JADE = collision_rate_scene[
#         valid_scene
#     ]

#     return {
#         "minADE": marginal_minADE,
#         "minFDE": marginal_minFDE,
#         "JADE": JADE,
#         "JFDE": JFDE,
#         "CR_JADE": CR_JADE,

#         # Opcionales para debug
#         "jade_idx": jade_idx,
#         "jfde_idx": jfde_idx,
#     }
def compute_efficiency_metrics(
    ego_traj,
    control,
    neighbor_pred,
    neighbor_valid_mask=None,
    safety_distance=0.5,
    dt=0.4,
):
    """
    ego_traj:      (B, T, 3) o (B, T, 4), trayectoria del ego
    control:       (B, T, 2), [acceleration, angular_velocity]
    neighbor_pred: (B, N, T, 2), predicciones de vecinos

    Returns dict con promedios por batch.
    """

    """
    control: (B, T, 2), [acceleration, angular_velocity]
    """

    acc = control[:, :, 0]
    omega = control[:, :, 1]

    jerk = torch.diff(acc, dim=1) / dt
    omega_change = torch.diff(omega, dim=1) / dt

    acc_metric = acc.abs().mean().item()
    jerk_metric = jerk.abs().mean().item()
    omega_metric = omega.abs().mean().item()
    omega_change_metric = omega_change.abs().mean().item()

    # ==========================
    # Collision / safety violation
    # ==========================
        # =========================================================
    # Ego <-> pedestrian
    # =========================================================
    ego_pos = ego_traj[:, :, :2]  # (B,T,2)

    if neighbor_valid_mask is None:
        if neighbor_pred.dim() == 4:
            neighbor_valid_mask = (
                neighbor_pred[..., :2].abs().sum(dim=(-1, -2)) > 0.01
            )
        elif neighbor_pred.dim() == 5:
            # usamos cualquier muestra para detectar qué agentes existen
            neighbor_valid_mask = (
                neighbor_pred[:, 0, ..., :2]
                .abs()
                .sum(dim=(-1, -2)) > 0.01
            )
        else:
            raise ValueError(
                f"neighbor_pred shape no soportado: {neighbor_pred.shape}"
            )

    neighbor_valid_mask = neighbor_valid_mask.bool()

    # =========================================================
    # Single future: (B,N,T,2)
    # =========================================================
    if neighbor_pred.dim() == 4:

        neighbors_pos = neighbor_pred[..., :2]

        distances = torch.norm(
            ego_pos.unsqueeze(1) - neighbors_pos,
            dim=-1
        )  # (B,N,T)

        distances = torch.where(
            neighbor_valid_mask.unsqueeze(-1),
            distances,
            torch.full_like(distances, 1e4)
        )

        min_distances = distances.min(dim=1).values  # (B,T)

    # =========================================================
    # Multi-future: (B,K,N,T,2)
    # =========================================================
    elif neighbor_pred.dim() == 5:

        neighbors_pos = neighbor_pred[..., :2]

        distances = torch.norm(
            ego_pos[:, None, None, :, :] - neighbors_pos,
            dim=-1
        )  # (B,K,N,T)

        distances = torch.where(
            neighbor_valid_mask[:, None, :, None],
            distances,
            torch.full_like(distances, 1e4)
        )

        min_distances = distances.min(dim=2).values  # (B,K,T)

    else:
        raise ValueError(
            f"neighbor_pred shape no soportado: {neighbor_pred.shape}"
        )

    has_valid_neighbor = neighbor_valid_mask.any(dim=1)  # (B,)

    safety_violation = torch.clamp(
        safety_distance - min_distances,
        min=0.0
    )

    timestep_collision = min_distances < safety_distance

    # En single: (B,)
    # En multi:  (B,K)
    trajectory_collision = timestep_collision.any(dim=-1)

    if has_valid_neighbor.any():

        ego_ped_mean_min_distance = (
            min_distances[has_valid_neighbor]
            .mean()
            .item()
        )

        ego_ped_safety_violation = (
            safety_violation[has_valid_neighbor]
            .mean()
            .item()
        )

        ego_ped_timestep_collision_rate = (
            timestep_collision[has_valid_neighbor]
            .float()
            .mean()
            .item()
        )

        ego_ped_trajectory_collision_rate = (
            trajectory_collision[has_valid_neighbor]
            .float()
            .mean()
            .item()
        )

    else:

        ego_ped_mean_min_distance = 0.0
        ego_ped_safety_violation = 0.0
        ego_ped_timestep_collision_rate = 0.0
        ego_ped_trajectory_collision_rate = 0.0

    return {
        "acceleration": acc_metric,
        "jerk": jerk_metric,
        "omega": omega_metric,
        "omega_change": omega_change_metric,

        "ego_ped_mean_min_distance": ego_ped_mean_min_distance,
        "ego_ped_safety_violation": ego_ped_safety_violation,
        "ego_ped_timestep_collision_rate": ego_ped_timestep_collision_rate,
        "ego_ped_trajectory_collision_rate": ego_ped_trajectory_collision_rate,
    }

def segs_ego_to_world(segs_ego, ego_center_world, heading_rad):
    # segs_ego: (M,4) [x1,y1,x2,y2] en ego-frame
    c, s = np.cos(heading_rad), np.sin(heading_rad)

    R = np.array([[c, -s],
                  [s,  c]], dtype=np.float32)

    a = segs_ego[:, 0:2] @ R.T + ego_center_world
    b = segs_ego[:, 2:4] @ R.T + ego_center_world

    return np.concatenate([a, b], axis=1)

def make_current_state(ego, neighbors):
    """
    Return: (B, 1+N, feat_dim_last)
    Usa el último timestep de ego y vecinos (sin flag).
    """
    # ego: (B, T_obs, 6)
    # neighbors: (B, N, T_obs, 7) -> quitamos flag
    return torch.cat([ego.unsqueeze(1), neighbors[..., :-1]], dim=1)[:, :, -1]  # (B, 1+N, 6)


def get_visualization_candidates(raw_dataset, num_vis_samples, min_neighbors):
    neighbors_raw = raw_dataset.neighbors
    valid_counts = np.array([
        int(np.sum(np.sum(np.abs(neighbors_raw[i]), axis=(1, 2)) > 0))
        for i in range(len(raw_dataset))
    ])

    candidates = np.where(valid_counts >= min_neighbors)[0]
    if len(candidates) >= num_vis_samples:
        step = max(1, len(candidates) // num_vis_samples)
        selected = candidates[::step][:num_vis_samples]
    else:
        selected = candidates

    return set(int(x) for x in selected)


def denorm_xy_factory(raw_dataset, raw_idx):
    raw_ego = raw_dataset.ego[raw_idx]

    ego_xy_hist_world = raw_ego[:, :2].astype(np.float32)
    ego_pos0 = ego_xy_hist_world[-1].copy()

    heading = estimate_heading_from_ego_history(
        ego_xy_hist_world
    )

    c, s = np.cos(heading), np.sin(heading)

    def denorm_xy(xy):
        xr = xy[..., 0] * c - xy[..., 1] * s
        yr = xy[..., 0] * s + xy[..., 1] * c

        out = np.stack([xr, yr], axis=-1)
        out = out + ego_pos0

        return out

    return denorm_xy


def tensor_to_list(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy().tolist()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x


def align_neighbor_predictions(pred_tensor, num_neighbors_expected):
    """
    Alinea tensor (B, A, T, 2) para que solo contenga vecinos.
    Si viene el ego incluido como primer agente, lo quita.
    """
    if pred_tensor.shape[1] == num_neighbors_expected:
        return pred_tensor
    if pred_tensor.shape[1] == num_neighbors_expected + 1:
        return pred_tensor[:, 1:]
    raise ValueError(
        f"Predicciones con número inesperado de agentes: "
        f"{pred_tensor.shape[1]} vs vecinos esperados {num_neighbors_expected}"
    )


def align_neighbor_predictions_all(pred_tensor, num_neighbors_expected):
    """
    Alinea tensor multimodo (B, M, A, T, 2) para que solo contenga vecinos.
    Si viene el ego incluido como primer agente, lo quita.
    """
    if pred_tensor.shape[2] == num_neighbors_expected:
        return pred_tensor
    if pred_tensor.shape[2] == num_neighbors_expected + 1:
        return pred_tensor[:, :, 1:]
    raise ValueError(
        f"Predicciones multimodo con número inesperado de agentes: "
        f"{pred_tensor.shape[2]} vs vecinos esperados {num_neighbors_expected}"
    )


def compute_joint_scene_error(plan_trajs, predictions_all, ground_truth):
    """
    plan_trajs:      (B, K, T, 3)
    predictions_all: (B, K, N, T, 2)
    ground_truth:    (B, 1+N, T, D)

    Returns:
        joint_err: (B, K)  -> error conjunto ego + vecinos válidos
    """
    ego_gt = ground_truth[:, 0, :, :2]      # (B, T, 2)
    nei_gt = ground_truth[:, 1:, :, :2]     # (B, N, T, 2)

    valid_mask = torch.sum(torch.abs(nei_gt), dim=(2, 3)) > 0  # (B, N)

    all_joint_err = []
    K = plan_trajs.shape[1]

    for k in range(K):
        ego_pred_k = plan_trajs[:, k, :, :2]                           # (B, T, 2)
        ego_err_k = torch.norm(ego_pred_k - ego_gt, dim=-1).mean(dim=-1)  # (B,)

        nei_pred_k = predictions_all[:, k, :, :, :2]                   # (B, N, T, 2)
        nei_disp_k = torch.norm(nei_pred_k - nei_gt, dim=-1)           # (B, N, T)
        nei_ade_k = nei_disp_k.mean(dim=-1)                            # (B, N)
        nei_ade_k = torch.where(valid_mask, nei_ade_k, torch.zeros_like(nei_ade_k))

        valid_counts = valid_mask.sum(dim=1).clamp(min=1)              # (B,)
        nei_err_k = nei_ade_k.sum(dim=1) / valid_counts                # (B,)

        joint_err_k = ego_err_k + nei_err_k
        all_joint_err.append(joint_err_k)

    joint_err = torch.stack(all_joint_err, dim=1)  # (B, K)
    return joint_err


# =========================================================
# Batch runners
# =========================================================
def get_cost_weight_names(use_map):
    names = [
        "acc",
        "jerk",
        "omega",
        "omega_change",
        "collision",
        "speed_limit",
        "endpoint_goal",
    ]

    if use_map:
        names.append("obstacle")

    return names


def log_cost_weights_test(cost_weights, use_map, prefix="TEST"):
    """
    Imprime pesos de costo en test.
    Acepta:
      (B, C)
      (B, K, C)
    """
    w = cost_weights

    if w.dim() == 3:
        w = w[:, 0]

    w0 = w[0].detach().cpu().numpy()
    names = get_cost_weight_names(use_map)

    logging.info("=" * 60)
    logging.info(f"{prefix} COST WEIGHTS")
    logging.info(f"num_cost_weights: {len(w0)}")

    for name, value in zip(names, w0):
        logging.info(f"  {name:15s}: {value:.6f}")


def resolve_planning_weights(cost_weights, planner, mode="learned", fixed_weights=None):
    """Return per-sample planner weights, replacing network weights when fixed."""
    if mode not in ("learned", "fixed"):
        raise ValueError("planning_weights_mode debe ser 'learned' o 'fixed'.")
    use_map = bool(getattr(planner, "use_map", False))
    expected = len(get_cost_weight_names(use_map))
    if mode == "learned":
        if cost_weights.dim() == 3 and cost_weights.shape[1] == 1:
            cost_weights = cost_weights[:, 0]
        if cost_weights.dim() != 2 or cost_weights.shape[1] != expected:
            raise ValueError(
                f"El planner requiere {expected} pesos aprendidos, "
                f"pero recibió forma {tuple(cost_weights.shape)}."
            )
        return cost_weights

    if fixed_weights is None or len(fixed_weights) != expected:
        actual = 0 if fixed_weights is None else len(fixed_weights)
        raise ValueError(
            f"planning_weights_mode='fixed' requiere {expected} pesos "
            f"({'incluido obstacle' if use_map else 'sin obstacle'}); recibidos: {actual}."
        )
    if not all(math.isfinite(float(value)) for value in fixed_weights):
        raise ValueError("--fixed_cost_weights solo admite valores finitos.")
    fixed = torch.as_tensor(fixed_weights, device=cost_weights.device, dtype=cost_weights.dtype)
    return fixed.unsqueeze(0).expand(cost_weights.shape[0], -1)

    logging.info("=" * 60)

    return w0.tolist()

@torch.no_grad()
def run_batch_standard(model, ego, neighbors, ground_truth=None,
                       map_segments=None, map_mask=None, return_attn: bool = False):
    """
    Predictor normal (multi-modal):
      - sin mapa: model(ego, neighbors)
      - con mapa: model(ego, neighbors, map_segments, map_mask)
    Opcional: return_attn=True si tu Predictor.forward ya devuelve attn_w como 5to output.
    """
    attn_w = None

    if return_attn:
        if map_segments is None or map_mask is None:
            plans, predictions_all, scores, cost_function_weights, attn_w = model(
                ego, neighbors, return_attn=True
            )
        else:
            plans, predictions_all, scores, cost_function_weights, attn_w = model(
                ego, neighbors, map_segments, map_mask, return_attn=True
            )
    else:
        if map_segments is None or map_mask is None:
            plans, predictions_all, scores, cost_function_weights = model(ego, neighbors)
        else:
            plans, predictions_all, scores, cost_function_weights = model(ego, neighbors, map_segments, map_mask)

    num_modes = plans.shape[1]
    num_neighbors_expected = neighbors.shape[1]
    predictions_all = align_neighbor_predictions_all(predictions_all, num_neighbors_expected)

    plan_trajs = torch.stack(
        [kinematic_model(plans[:, k], ego[:, -1])[:, :, :3] for k in range(num_modes)],
        dim=1
    )  # (B,K,T,3)

    out = {
        "mode": "standard",
        "plans": plans,
        "predictions_all": predictions_all,
        "scores": scores,
        "cost_function_weights": cost_function_weights,
        "plan_trajs": plan_trajs,
        "num_modes": num_modes,
        "ground_truth": ground_truth,
    }
    if return_attn:
        out["attn_w"] = attn_w
    return out
@torch.no_grad()
def run_batch_vanilla_standard(
    model,
    ego,
    neighbors,
    ground_truth=None,
    map_segments=None,
    map_mask=None,
    return_attn=False,
):
    """
    Predictor estándar en task=vanilla.

    Returns:
        plans: (B,M,T,2)
        scores: (B,M)
        cost_function_weights: (B,C) o (B,M,C)
        plan_trajs: (B,M,T,3)
    """

    attn_w = None

    if return_attn:
        if map_segments is not None and map_mask is not None:
            outputs = model(
                ego,
                neighbors,
                map_segments,
                map_mask,
                return_attn=True,
            )
        else:
            outputs = model(
                ego,
                neighbors,
                return_attn=True,
            )

        if len(outputs) == 4:
            plans, scores, cost_function_weights, attn_w = outputs
        else:
            raise ValueError(
                f"Salida Vanilla Predictor inesperada: len={len(outputs)}"
            )

    else:
        if map_segments is not None and map_mask is not None:
            plans, scores, cost_function_weights = model(
                ego,
                neighbors,
                map_segments,
                map_mask,
            )
        else:
            plans, scores, cost_function_weights = model(
                ego,
                neighbors,
            )

    M = plans.shape[1]

    plan_trajs = torch.stack(
        [
            kinematic_model(
                plans[:, k],
                ego[:, -1],
            )[:, :, :3]
            for k in range(M)
        ],
        dim=1,
    )

    out = {
        "mode": "vanilla_standard",
        "plans": plans,
        "scores": scores,
        "cost_function_weights": cost_function_weights,
        "plan_trajs": plan_trajs,
        "num_modes": M,
        "ground_truth": ground_truth,
    }

    if return_attn:
        out["attn_w"] = attn_w

    return out
def pack_vis_sample_standard_topk(
    b, batch_start, ego, neighbors, ground_truth,
    plan_trajs_all, predictions_all, scores,
    topk=3, raw_dataset=None
):
    ego_hist = ego[b, :, :2].cpu().numpy()
    ego_gt   = ground_truth[b, 0, :, :2].cpu().numpy()

    nb_hist = neighbors[b, :, :, :2].cpu().numpy()
    nb_gt   = ground_truth[b, 1:, :, :2].cpu().numpy()

    neigh_valid = (neighbors[b, :, -1, 6] > 0).cpu().numpy()
    n_valid = int(np.sum([np.sum(np.abs(nb_hist[n])) > 0 for n in range(nb_hist.shape[0])]))

    # top-k por prob/score
    k = min(topk, scores.shape[1])
    topk_idx = torch.topk(scores[b], k=k, dim=0).indices  # (k,)

    ego_samples_trajs = plan_trajs_all[b, topk_idx, :, :2].cpu().numpy()         # (k,T,2)
    neighbor_samples  = predictions_all[b, topk_idx, :, :, :2].cpu().numpy()     # (k,N,T,2)
    # scores: (B, M) logits/scores crudos
    scores_prob = torch.softmax(scores, dim=1)     # (B, M) en [0,1]
    topk_scores = scores_prob[b, topk_idx].detach().cpu().numpy()  # (K,)

    if raw_dataset is not None:
        raw_idx = batch_start + b
        scene_id = None
        if hasattr(raw_dataset, "scene_id") and raw_dataset.scene_id is not None:
            scene_id = int(raw_dataset.scene_id[raw_idx])

        denorm_xy = denorm_xy_factory(raw_dataset, raw_idx)
        ego_hist = denorm_xy(ego_hist)
        ego_gt   = denorm_xy(ego_gt)
        nb_hist  = denorm_xy(nb_hist)
        nb_gt    = denorm_xy(nb_gt)
        ego_samples_trajs = np.stack([denorm_xy(ego_samples_trajs[i]) for i in range(k)], axis=0)
        neighbor_samples  = np.stack([denorm_xy(neighbor_samples[i])  for i in range(k)], axis=0)

    out = {
        "kind": "standard_topk",
        "ego_hist": ego_hist,
        "ego_gt": ego_gt,
        "neighbors_hist": nb_hist,
        "neighbors_gt": nb_gt,
        "neighbors_valid": neigh_valid,
        "num_valid_neighbors": int(n_valid),

        "ego_topk_trajs": ego_samples_trajs,          # (K,T,2)
        "ego_topk_scores": topk_scores,               # (K,)
        "ego_topk_nb_preds": neighbor_samples,        # (K,N,T,2)
    }

    # centro del ego (en world si raw_dataset existe, si no, en el frame actual)
    out["ego_center"] = ego_hist[-1].copy()

    if raw_dataset is not None:
        out["scene_id"] = scene_id  # puede ser None si no existe

    return out

@torch.no_grad()
def run_batch_vae(
    model,
    ego,
    neighbors,
    ground_truth=None,
    num_samples=1,
    vae_prior="fixed",
    map_segments=None,
    map_mask=None,
    return_attn: bool = False,
):
    """
    PredictorVAE batch runner.

    - vae_prior="fixed"   -> z ~ N(0, I)
    - vae_prior="learned" -> z ~ p(z | past) (prior aprendida condicionada al pasado)

    Si return_attn=True y el modelo lo soporta, regresa también attn_w
    (esperado: (B, modes, heads, A, M) o similar dependiendo de tu implementación).
    """

    want_attn = bool(return_attn)

    # ---- Call inference (prefer keyword args, robust to older signatures) ----
    try:
        outputs = model.inference(
            ego,
            neighbors,
            map_segments=map_segments,
            map_mask=map_mask,
            num_samples=num_samples,
            prior=("learned" if vae_prior == "learned" else "fixed"),
            return_attn=want_attn,
        )
    # except TypeError:
    #     # Backward compatibility: model.inference may not accept some kwargs
    #     if vae_prior == "learned" and hasattr(model, "inference_learned_prior"):
    #         outputs = model.inference_learned_prior(ego, neighbors, num_samples=num_samples)
    #     else:
    #         # Try without map + return_attn + prior
    #         outputs = model.inference(ego, neighbors, num_samples=num_samples)
    except TypeError as e:
        print("\n[ERROR] model.inference no aceptó los argumentos con mapa/atención")
        print("return_attn:", want_attn)
        print("map_segments is None?", map_segments is None)
        print("map_mask is None?", map_mask is None)
        print("TypeError:", e)
        raise

    # ---- Unpack outputs ----
    z = None
    attn_w = None

    if isinstance(outputs, (list, tuple)):
        if len(outputs) == 5:
            plans, predictions_all, cost_function_weights, z, attn_w = outputs
        elif len(outputs) == 4:
            plans, predictions_all, cost_function_weights, z = outputs
        elif len(outputs) == 3:
            plans, predictions_all, cost_function_weights = outputs
        else:
            raise ValueError(f"Salida inesperada de PredictorVAE.inference(...): len={len(outputs)}")
    else:
        raise ValueError(f"Salida inesperada de PredictorVAE.inference(...): type={type(outputs)}")

    # ---- Align neighbor predictions (safety) ----
    num_modes = plans.shape[1]
    num_neighbors_expected = neighbors.shape[1]
    predictions_all = align_neighbor_predictions_all(predictions_all, num_neighbors_expected)

    # ---- Convert controls to trajectories ----
    plan_trajs = torch.stack(
        [kinematic_model(plans[:, k], ego[:, -1])[:, :, :3] for k in range(num_modes)],
        dim=1
    )  # (B,K,T,3)

    out = {
        "mode": "vae",
        "vae_prior": vae_prior,
        "plans": plans,
        "predictions_all": predictions_all,
        "cost_function_weights": cost_function_weights,
        "plan_trajs": plan_trajs,
        "z": z,
        "num_modes": num_modes,
        "ground_truth": ground_truth,
    }
    if want_attn:
        out["attn_w"] = attn_w

    return out

@torch.no_grad()
def run_batch_vanilla_vae(
    model,
    ego,
    neighbors,
    ground_truth=None,
    num_samples=20,
    vae_prior="fixed",
    map_segments=None,
    map_mask=None,
):
    """
    PredictorVAE con task=vanilla.

    Returns:
        plans: (B,K,T,2)
        cost_function_weights: (B,K,C) o (B,C)
        plan_trajs: (B,K,T,3)
        z
    """

    outputs = model.inference_vanilla(
        ego,
        neighbors,
        map_segments=map_segments,
        map_mask=map_mask,
        num_samples=num_samples,
        prior=(
            "learned"
            if vae_prior == "learned"
            else "fixed"
        ),
    )

    if not isinstance(outputs, (tuple, list)):
        raise ValueError(
            f"Salida inesperada de inference_vanilla: {type(outputs)}"
        )

    if len(outputs) == 3:
        plans, cost_function_weights, z = outputs
    elif len(outputs) == 2:
        plans, cost_function_weights = outputs
        z = None
    else:
        raise ValueError(
            f"Salida inesperada de inference_vanilla: len={len(outputs)}"
        )

    K = plans.shape[1]

    plan_trajs = torch.stack(
        [
            kinematic_model(
                plans[:, k],
                ego[:, -1],
            )[:, :, :3]
            for k in range(K)
        ],
        dim=1,
    )

    return {
        "mode": "vanilla_vae",
        "plans": plans,
        "cost_function_weights": cost_function_weights,
        "plan_trajs": plan_trajs,
        "z": z,
        "num_modes": K,
        "ground_truth": ground_truth,
    }
# =========================================================
# Planning (UNA sola optimización final)
# =========================================================

@torch.no_grad()
def apply_planning_single(
    plan_control_init,          # (B,T,2)
    prediction_init,            # (B,N,T,2)
    cost_function_weights_init, # (B,7)
    ego,
    current_state,
    planner,
    ground_truth,
    T=12,
    map_segments=None,
    map_mask=None,
):
    """
    Corre Theseus UNA vez con una inicialización (plan_control_init) y un set de predicciones (prediction_init).
    Return refined_plan_traj: (B,T,3)
    """
    B = plan_control_init.shape[0]

    planner_inputs = {
        "control_variables": plan_control_init.view(B, -1),
        "predictions": prediction_init,
        "current_state": current_state,
        "gt_trajectory": ground_truth[:, 0, :, :2],
        "w_acc": cost_function_weights_init[:, 0].unsqueeze(1),
        "w_jerk": cost_function_weights_init[:, 1].unsqueeze(1),
        "w_omega": cost_function_weights_init[:, 2].unsqueeze(1),
        "w_omega_change": cost_function_weights_init[:, 3].unsqueeze(1),
        "w_collision": cost_function_weights_init[:, 4].unsqueeze(1),
        "w_speed_limit":  cost_function_weights_init[:, 5].unsqueeze(1),
        "w_endpoint_goal": cost_function_weights_init[:, 6].unsqueeze(1)
    }
    if getattr(planner, "use_map", False):
        if map_segments is None or map_mask is None:
            raise ValueError("planner.use_map=True requiere map_segments y map_mask")

        planner_inputs["map_segments"] = map_segments
        planner_inputs["map_mask"] = map_mask.float()
        if cost_function_weights_init.shape[1] < 8:
            raise ValueError(
                f"El planner con mapa requiere 8 pesos, pero la red produjo {cost_function_weights_init.shape[1]}."
            )

        planner_inputs["w_obstacle"] = cost_function_weights_init[:, 7].unsqueeze(1)
    
    # print(
    #     "[PLANNER DEBUG]",
    #     "predictions:",
    #     tuple(prediction_init.shape),
    #     "controls:",
    #     tuple(plan_control_init.shape),
    #     "weights:",
    #     tuple(cost_function_weights_init.shape),
    # )

    final_values, info = planner.layer.forward(planner_inputs)
    refined_control = final_values["control_variables"].view(B, T, 2)

    refined_plan_traj = kinematic_model(refined_control, ego[:, -1], dt=0.4)[:, :, :3]  # (B,T,3)
    return refined_plan_traj, refined_control

@torch.no_grad()
def apply_planning_vanilla(
    plan_control_init,
    cost_function_weights_init,
    ego,
    current_state,
    planner,
    ground_truth,
    T=12,
    map_segments=None,
    map_mask=None,
):
    """
    Planner Vanilla:
    NO usa predicciones futuras de peatones.
    NO usa w_collision.
    """

    B = plan_control_init.shape[0]

    planner_inputs = {
        "control_variables":
            plan_control_init.reshape(B, -1),

        "current_state":
            current_state,

        "gt_trajectory":
            ground_truth[:, 0, :, :2],

        "w_acc":
            cost_function_weights_init[:, 0].unsqueeze(1),

        "w_jerk":
            cost_function_weights_init[:, 1].unsqueeze(1),

        "w_omega":
            cost_function_weights_init[:, 2].unsqueeze(1),

        "w_omega_change":
            cost_function_weights_init[:, 3].unsqueeze(1),

        # índice 4 = collision
        # NO se utiliza en Vanilla

        "w_speed_limit":
            cost_function_weights_init[:, 5].unsqueeze(1),

        "w_endpoint_goal":
            cost_function_weights_init[:, 6].unsqueeze(1),
    }

    if getattr(planner, "use_map", False):

        if map_segments is None or map_mask is None:
            raise ValueError(
                "Vanilla planner con mapa requiere map_segments y map_mask"
            )

        planner_inputs["map_segments"] = map_segments
        planner_inputs["map_mask"] = map_mask.float()

        if cost_function_weights_init.shape[-1] < 8:
            raise ValueError(
                "Vanilla planner con mapa requiere 8 pesos."
            )

        planner_inputs["w_obstacle"] = (
            cost_function_weights_init[:, 7].unsqueeze(1)
        )

    final_values, info = planner.layer.forward(
        planner_inputs
    )

    refined_control = final_values[
        "control_variables"
    ].reshape(B, T, 2)

    refined_plan_traj = kinematic_model(
        refined_control,
        ego[:, -1],
        dt=0.4,
    )[:, :, :3]

    return refined_plan_traj, refined_control

def select_vae_candidate_before_planning(
    model_out, ground_truth, selection_mode="best_of_k"
):
    """
    Selecciona UNA trayectoria/predicción a partir de las K muestras del VAE ANTES de planificar.
    Devuelve:
      plan_control_init: (B,T,2)
      prediction_init:   (B,N,T,2)
      weights_init:      (B,5)
      selected_idx:      (B,) o None
      aux_for_vis:       dict con info extra (por si quieres visualizar K muestras)
    """
    plans = model_out["plans"]                       # (B,K,T,2)
    predictions_all = model_out["predictions_all"]   # (B,K,N,T,2)
    plan_trajs = model_out["plan_trajs"]             # (B,K,T,3) sin planner
    w = model_out["cost_function_weights"]           # (B,5) o (B,K,5)

    B, K = plans.shape[0], plans.shape[1]
    batch_ids = torch.arange(B, device=plans.device)

    if selection_mode == "mean_of_k":
        plan_control_init = plans.mean(dim=1)             # (B,T,2)
        prediction_init = predictions_all.mean(dim=1)     # (B,N,T,2)
        weights_init = w.mean(dim=1) if w.dim() == 3 else w
        selected_idx = None

    elif selection_mode == "first":
        selected_idx = torch.zeros(B, dtype=torch.long, device=plans.device)
        plan_control_init = plans[:, 0]
        prediction_init = predictions_all[:, 0]
        weights_init = w[:, 0] if w.dim() == 3 else w

    else:  # "best_of_k" (oracle con GT)
        if ground_truth is None:
            raise ValueError("best_of_k requiere ground_truth para seleccionar k*.")

        joint_err = compute_joint_scene_error(plan_trajs, predictions_all, ground_truth)  # (B,K)
        selected_idx = torch.argmin(joint_err, dim=1)                                      # (B,)

        plan_control_init = plans[batch_ids, selected_idx]         # (B,T,2)
        prediction_init = predictions_all[batch_ids, selected_idx] # (B,N,T,2)
        weights_init = (w[batch_ids, selected_idx] if w.dim() == 3 else w)  # (B,5)

    aux_for_vis = {
        "plan_trajs_all": plan_trajs,            # (B,K,T,3)
        "predictions_all": predictions_all,      # (B,K,N,T,2)
        "selected_idx": selected_idx
    }
    return plan_control_init, prediction_init, weights_init, selected_idx, aux_for_vis

@torch.no_grad()
def prediction_joint_metrics(
    predictions,
    ground_truth,
    agent_mask,
    collision_threshold=0.4,
):
    """
    Métricas conjuntas para prediction-only.

    predictions: (B, K, A, T, 2)
    ground_truth: (B, A, T, F)
    agent_mask: (B, A), True = agente válido

    JADE y JFDE:
        Seleccionan una sola hipótesis por escena.

    CR@minJADE:
        Fracción de agentes con al menos una colisión
        predicha en la hipótesis que minimiza JADE.

    Devuelve sumas y conteos para agregación global.
    """

    B, K, A, T, _ = predictions.shape

    gt = ground_truth[..., :2]
    valid = agent_mask.bool()

    valid_count = valid.sum(dim=1)
    valid_scenes = valid_count > 0

    # ==========================================
    # 1. Error de desplazamiento
    # ==========================================

    dist = torch.norm(
        predictions - gt[:, None],
        dim=-1
    )  # (B, K, A, T)

    ade = dist.mean(dim=-1)  # (B, K, A)
    fde = dist[..., -1]     # (B, K, A)

    # ==========================================
    # 2. Error conjunto por hipótesis
    # ==========================================

    mask = valid[:, None, :].float()

    joint_ade = (
        (ade * mask).sum(dim=-1)
        / valid_count[:, None].clamp_min(1)
    )  # (B, K)

    joint_fde = (
        (fde * mask).sum(dim=-1)
        / valid_count[:, None].clamp_min(1)
    )  # (B, K)

    # ==========================================
    # 3. JADE y JFDE
    # ==========================================

    jade, jade_idx = joint_ade.min(dim=1)
    jfde = joint_fde.min(dim=1).values

    # ==========================================
    # 4. Seleccionar hipótesis de menor JADE
    # ==========================================

    batch_idx = torch.arange(
        B,
        device=predictions.device
    )

    pred_jade = predictions[
        batch_idx,
        jade_idx
    ]  # (B, A, T, 2)

    # ==========================================
    # 5. Distancias entre agentes
    # ==========================================

    pair_dist = torch.norm(
        pred_jade[:, :, None]
        - pred_jade[:, None, :],
        dim=-1
    )  # (B, A, A, T)

    # ==========================================
    # 6. Máscara de pares válidos
    # ==========================================

    valid_pairs = (
        valid[:, :, None]
        & valid[:, None, :]
    )

    # Excluir comparación de un agente consigo mismo
    eye = torch.eye(
        A,
        dtype=torch.bool,
        device=predictions.device
    ).unsqueeze(0)

    valid_pairs = valid_pairs & ~eye

    # ==========================================
    # 7. Detectar colisiones
    # ==========================================

    collision = (
        (pair_dist < collision_threshold)
        & valid_pairs[..., None]
    )

    # Agentes que colisionan al menos una vez
    collided_agents = (
        collision.any(dim=-1)
        .any(dim=-1)
    )  # (B, A)

    # Reuse the same discrete center-distance collision definition for all
    # K hypotheses, counting each valid agent once in each hypothesis.
    pair_dist_all = torch.norm(
        predictions[:, :, :, None] - predictions[:, :, None, :, :],
        dim=-1,
    )  # (B, K, A, A, T)
    valid_pairs_all = valid[:, None, :, None] & valid[:, None, None, :]
    eye_all = torch.eye(A, dtype=torch.bool, device=predictions.device)[None, None]
    collision_all = (
        (pair_dist_all < collision_threshold)
        & valid_pairs_all[..., None]
        & ~eye_all[..., None]
    )
    collided_agents_all = collision_all.any(dim=-1).any(dim=-1)  # (B,K,A)
    cr_mean_scene = (
        (collided_agents_all.float() * valid[:, None, :]).sum(dim=-1)
        / valid_count[:, None].clamp_min(1)
    ).mean(dim=1)

    # ==========================================
    # 8. Collision Rate
    # ==========================================

    valid_collision_scenes = valid_count >= 2

    cr_scene = (
        collided_agents.float().sum(dim=1)
        / valid_count.clamp_min(1)
    )

    # ==========================================
    # 9. Resultados
    # ==========================================

    return {
        "JADE_sum": jade[valid_scenes].sum().item(),
        "JFDE_sum": jfde[valid_scenes].sum().item(),

        "num_joint_scenes": valid_scenes.sum().item(),

        "CR_sum": cr_scene[
            valid_collision_scenes
        ].sum().item(),

        "num_collision_scenes":
            valid_collision_scenes.sum().item(),

        "CR_mean_sum": cr_mean_scene[
            valid_collision_scenes
        ].sum().item(),
    }

@torch.no_grad()
def evaluate_prediction_only(
    model,
    data_loader,
    device,
    predictor_type,
    num_samples=20,
    vae_prior="fixed",
    save_vis=False,
    num_vis_samples=10,
    collision_threshold=0.4,
    vis_indices=None,
):
    """
    Evaluación de predicción multimodal para Predictor y PredictorVAE.

    Calcula:
        - Selected ADE / FDE (Predictor)
        - minADE@K / minFDE@K
        - JADE@K / JFDE@K
        - CR@minJADE

    Visualizaciones:
        - Si vis_indices contiene índices, guarda únicamente esas muestras.
        - Si vis_indices=None, guarda las primeras num_vis_samples.
        - Conserva las K hipótesis predichas.
        - Guarda el índice global de cada muestra.

    Requiere que el DataLoader no utilice shuffle.
    """

    model.eval()

    # =========================================================
    # ACUMULADORES: MÉTRICAS INDIVIDUALES
    # =========================================================

    total_minADE = 0.0
    total_minFDE = 0.0
    total_ADE = 0.0
    total_FDE = 0.0
    total_agents = 0

    # =========================================================
    # ACUMULADORES: MÉTRICAS CONJUNTAS
    # =========================================================

    total_JADE = 0.0
    total_JFDE = 0.0
    total_CR = 0.0
    total_CR_mean = 0.0

    total_joint_scenes = 0
    total_collision_scenes = 0

    # =========================================================
    # CONFIGURACIÓN DE VISUALIZACIONES
    # =========================================================

    vis_samples = []

    if vis_indices is not None:
        vis_indices = set(int(idx) for idx in vis_indices)

    # Índice global de la primera muestra de cada batch.
    batch_start = 0

    num_modes = None

    # =========================================================
    # EVALUACIÓN
    # =========================================================

    for batch in tqdm(
        data_loader,
        desc="Evaluating prediction-only"
    ):

        agents = batch[0].to(device)
        future = batch[1].to(device)
        agent_mask = batch[2].to(device)

        B = agents.shape[0]

        # =====================================================
        # 1. INFERENCIA
        # =====================================================

        scores = None

        if predictor_type == "PredictorVAE":

            predictions_all = model.inference_prediction(
                agents,
                agent_mask,
                num_samples=num_samples,
                prior=vae_prior,
            )

            eval_metrics = prediction_multimodal_metrics(
                predictions_all,
                future,
                agent_mask,
                scores=None,
            )

        else:

            predictions_all, scores = model(
                agents,
                agent_mask=agent_mask,
            )

            eval_metrics = prediction_multimodal_metrics(
                predictions_all,
                future,
                agent_mask,
                scores=scores,
            )

            total_ADE += eval_metrics["ADE_sum"]
            total_FDE += eval_metrics["FDE_sum"]

        num_modes = predictions_all.shape[1]

        # =====================================================
        # 2. MÉTRICAS INDIVIDUALES
        # =====================================================

        total_minADE += eval_metrics["minADE_sum"]
        total_minFDE += eval_metrics["minFDE_sum"]
        total_agents += eval_metrics["num_agents"]

        # =====================================================
        # 3. MÉTRICAS CONJUNTAS
        # =====================================================

        joint_metrics = prediction_joint_metrics(
            predictions=predictions_all,
            ground_truth=future,
            agent_mask=agent_mask,
            collision_threshold=collision_threshold,
        )

        total_JADE += joint_metrics["JADE_sum"]
        total_JFDE += joint_metrics["JFDE_sum"]
        total_CR += joint_metrics["CR_sum"]
        total_CR_mean += joint_metrics["CR_mean_sum"]

        total_joint_scenes += joint_metrics["num_joint_scenes"]
        total_collision_scenes += joint_metrics["num_collision_scenes"]

        # =====================================================
        # 4. RECOPILAR MUESTRAS PARA VISUALIZACIÓN
        # =====================================================

        if save_vis:

            for b in range(B):

                # Índice real dentro del dataset de evaluación.
                sample_idx = batch_start + b

                # ---------------------------------------------
                # Selección por catálogo
                # ---------------------------------------------

                if vis_indices is not None:

                    if sample_idx not in vis_indices:
                        continue

                # ---------------------------------------------
                # Selección automática anterior
                # ---------------------------------------------

                else:

                    if len(vis_samples) >= num_vis_samples:
                        break

                # ---------------------------------------------
                # Ignorar muestras sin agentes válidos
                # ---------------------------------------------

                if not agent_mask[b].any():
                    continue

                # ---------------------------------------------
                # Preparar visualización
                # ---------------------------------------------

                sample_vis = {
                    "kind": "prediction_multi",

                    # Identificación
                    "sample_idx": sample_idx,

                    # (A, Tobs, 2)
                    "agents_hist": (
                        agents[b, :, :, :2]
                        .detach()
                        .cpu()
                        .numpy()
                    ),

                    # (A, Tpred, 2)
                    "agents_gt": (
                        future[b, :, :, :2]
                        .detach()
                        .cpu()
                        .numpy()
                    ),

                    # (K, A, Tpred, 2)
                    "predictions": (
                        predictions_all[b, :, :, :, :2]
                        .detach()
                        .cpu()
                        .numpy()
                    ),

                    # (A,)
                    "agent_mask": (
                        agent_mask[b]
                        .detach()
                        .cpu()
                        .numpy()
                    ),
                }

                # ---------------------------------------------
                # Scores del Predictor estándar
                # ---------------------------------------------

                if scores is not None:

                    sample_vis["scores"] = (
                        scores[b]
                        .detach()
                        .cpu()
                        .numpy()
                    )

                    sample_vis["selected_mode"] = int(
                        scores[b].argmax().item()
                    )

                # ---------------------------------------------
                # Mejor hipótesis conjunta según JADE
                # ---------------------------------------------

                gt_xy = future[b, :, :, :2]

                valid = agent_mask[b].bool()

                pred_valid = predictions_all[
                    b, :, valid, :, :
                ]

                gt_valid = gt_xy[valid]

                # (K, A_valid, Tpred)
                distances = torch.norm(
                    pred_valid - gt_valid.unsqueeze(0),
                    dim=-1,
                )

                # (K,)
                joint_ade = distances.mean(
                    dim=(1, 2)
                )

                sample_vis["best_jade_mode"] = int(
                    joint_ade.argmin().item()
                )

                vis_samples.append(sample_vis)

        # =====================================================
        # 5. ACTUALIZAR ÍNDICE GLOBAL
        # =====================================================

        batch_start += B

    # =========================================================
    # 6. PROMEDIOS FINALES
    # =========================================================

    denom = max(total_agents, 1)

    results = {
        # ---------------------------------------------
        # Métricas individuales
        # ---------------------------------------------
        "minADE": total_minADE / denom,
        "minFDE": total_minFDE / denom,

        "num_agents": total_agents,
        "num_samples": len(data_loader.dataset),

        # ---------------------------------------------
        # Métricas conjuntas
        # ---------------------------------------------
        "JADE": total_JADE / max(total_joint_scenes, 1),
        "JFDE": total_JFDE / max(total_joint_scenes, 1),
        "CR_JADE": total_CR / max(total_collision_scenes, 1),
        "CR_mean": total_CR_mean / max(total_collision_scenes, 1),

        "num_joint_scenes": total_joint_scenes,
        "num_collision_scenes": total_collision_scenes,

        # ---------------------------------------------
        # Modelo
        # ---------------------------------------------
        "num_modes": num_modes,

        "predictor_type": (
            "vae"
            if predictor_type == "PredictorVAE"
            else "standard"
        ),

        # ---------------------------------------------
        # Visualizaciones
        # ---------------------------------------------
        "vis_samples": vis_samples,
    }

    # =========================================================
    # 7. MÉTRICAS DEL PREDICTOR ESTÁNDAR
    # =========================================================

    if predictor_type == "Predictor":

        results["ADE"] = total_ADE / denom
        results["FDE"] = total_FDE / denom

    return results


def pack_vis_sample_vae_final_only(
    b, batch_start, ego, neighbors, ground_truth,
    final_plan_traj, final_prediction,
    raw_dataset=None
):
    ego_hist = ego[b, :, :2].cpu().numpy()
    ego_gt = ground_truth[b, 0, :, :2].cpu().numpy()

    nb_hist = neighbors[b, :, :, :2].cpu().numpy()
    nb_gt = ground_truth[b, 1:, :, :2].cpu().numpy()

    neigh_valid = (neighbors[b, :, -1, 6] > 0).cpu().numpy()
    n_valid = int(np.sum([np.sum(np.abs(nb_hist[n])) > 0 for n in range(nb_hist.shape[0])]))

    ego_pred = final_plan_traj[b, :, :2].cpu().numpy()
    nb_pred = final_prediction[b, :, :, :2].cpu().numpy()

    scene_id = None
    if raw_dataset is not None:
        raw_idx = batch_start + b
        if hasattr(raw_dataset, "scene_id") and raw_dataset.scene_id is not None:
            scene_id = int(raw_dataset.scene_id[raw_idx])

        denorm_xy = denorm_xy_factory(raw_dataset, raw_idx)
        ego_hist = denorm_xy(ego_hist)
        ego_gt = denorm_xy(ego_gt)
        nb_hist = denorm_xy(nb_hist)
        nb_gt = denorm_xy(nb_gt)
        ego_pred = denorm_xy(ego_pred)
        nb_pred = denorm_xy(nb_pred)

    out = {
        "kind": "vae_final",
        "ego_hist": ego_hist,
        "ego_gt": ego_gt,
        "ego_pred": ego_pred,
        "neighbors_hist": nb_hist,
        "neighbors_gt": nb_gt,
        "neighbors_pred": nb_pred,
        "neighbors_valid": neigh_valid,
        "num_valid_neighbors": int(n_valid),
        "ego_center": ego_hist[-1].copy(),
    }

    if scene_id is not None:
        out["scene_id"] = scene_id

    return out


def pack_vis_sample_vae_multi_optional(
    b, batch_start, ego, neighbors, ground_truth,
    plan_trajs_all, predictions_all, selected_idx=None,
    raw_dataset=None
):
    """
    Guarda K muestras del VAE en una sola escena (solo visualización).
    """
    ego_hist = ego[b, :, :2].cpu().numpy()
    ego_gt = ground_truth[b, 0, :, :2].cpu().numpy()

    nb_hist = neighbors[b, :, :, :2].cpu().numpy()
    nb_gt = ground_truth[b, 1:, :, :2].cpu().numpy()

    neigh_valid = (neighbors[b, :, -1, 6] > 0).cpu().numpy()
    n_valid = int(np.sum([np.sum(np.abs(nb_hist[n])) > 0 for n in range(nb_hist.shape[0])]))

    ego_samples_trajs = plan_trajs_all[b, :, :, :2].cpu().numpy()            # (K,T,2)
    neighbor_samples_preds = predictions_all[b, :, :, :, :2].cpu().numpy()   # (K,N,T,2)

    scene_id = None
    if raw_dataset is not None:
        raw_idx = batch_start + b

        # escena para obstacles.txt
        if hasattr(raw_dataset, "scene_id") and raw_dataset.scene_id is not None:
            scene_id = int(raw_dataset.scene_id[raw_idx])

        denorm_xy = denorm_xy_factory(raw_dataset, raw_idx)

        ego_hist = denorm_xy(ego_hist)
        ego_gt = denorm_xy(ego_gt)
        nb_hist = denorm_xy(nb_hist)
        nb_gt = denorm_xy(nb_gt)

        ego_samples_trajs = np.stack(
            [denorm_xy(ego_samples_trajs[k]) for k in range(ego_samples_trajs.shape[0])], axis=0
        )
        neighbor_samples_preds = np.stack(
            [denorm_xy(neighbor_samples_preds[k]) for k in range(neighbor_samples_preds.shape[0])], axis=0
        )

    out = {
        "kind": "vae_multi",
        "ego_hist": ego_hist,
        "ego_gt": ego_gt,
        "neighbors_hist": nb_hist,
        "neighbors_gt": nb_gt,
        "neighbors_valid": neigh_valid,
        "num_valid_neighbors": int(n_valid),
        "ego_samples_trajs": ego_samples_trajs,
        "neighbor_samples_preds": neighbor_samples_preds,
        "ego_center": ego_hist[-1].copy(),   # para círculo en visualization.py
    }

    if scene_id is not None:
        out["scene_id"] = scene_id

    if selected_idx is not None:
        out["selected_idx"] = int(selected_idx[b].item())

    return out


# =========================================================
# Evaluators
# =========================================================
def compute_polygon_collision_counts(
    ego_traj,
    neighbor_pred,
    neighbors,
    raw_dataset,
    batch_start,
):
    """
    Calcula colisiones geométricas contra obstáculos usando
    point-in-polygon.

    ego_traj:
        (B,T,3/4) en ego-frame

    neighbor_pred:
        (B,N,T,2) en ego-frame

    neighbors:
        (B,N,Tobs,7), para obtener flag de vecinos válidos

    Returns:
        conteos, NO promedios.
    """

    ego_traj_np = ego_traj[:, :, :2].detach().cpu().numpy()
    
    neighbor_pred_np = (
        neighbor_pred[..., :2]
        .detach()
        .cpu()
        .numpy()
    )

    valid_neighbors = (
        neighbors[:, :, -1, 6] > 0
    ).detach().cpu().numpy()  # (B,N)

    ego_collision_steps = 0
    ego_total_steps = 0

    ego_collision_trajectories = 0
    ego_total_trajectories = 0

    ped_collision_steps = 0
    ped_total_steps = 0

    ped_collision_trajectories = 0
    ped_total_trajectories = 0

    B = ego_traj_np.shape[0]

    for b in range(B):

        raw_idx = batch_start + b

        scene_id = int(raw_dataset.scene_id[raw_idx])

        polygons = raw_dataset._polys_by_scene.get(
            scene_id,
            []
        )
        # if raw_idx == 0:

            # print("\n========== POLYGON DEBUG ==========")
            # print("scene_id:", scene_id)
            # print("num polygons:", len(polygons))

            # for i, poly in enumerate(polygons):
            #     print(
            #         f"polygon {i}:",
            #         "num_vertices =", len(poly),
            #         "min =", poly.min(axis=0),
            #         "max =", poly.max(axis=0)
            #     )

            # print("===================================\n")

        # =====================================================
        # Transformar ego-frame -> world-frame
        # =====================================================

        denorm_xy = denorm_xy_factory(
            raw_dataset,
            raw_idx
        )
        ego_world = denorm_xy(
            ego_traj_np[b]
        )  # (T,2)

        if raw_idx == 0:

            print("Ego future points:")

            for t in range(ego_world.shape[0]):
                inside_each = [
                    point_in_any_polygon(
                        ego_world[t],
                        [poly],
                        include_boundary=True
                    )
                    for poly in polygons
                ]

                # print(
                #     f"t={t:02d}",
                #     "point =", ego_world[t],
                #     "inside =", inside_each
                # )

        # =====================================================
        # Ego <-> obstacle
        # =====================================================
        ego_inside = []

        for t in range(ego_world.shape[0]):

            inside = point_in_any_polygon(
                ego_world[t],
                polygons,
                include_boundary=True
            )

            ego_inside.append(inside)

        ego_inside = np.asarray(
            ego_inside,
            dtype=bool
        )

        ego_collision_steps += int(
            ego_inside.sum()
        )

        ego_total_steps += int(
            ego_inside.size
        )

        ego_collision_trajectories += int(
            ego_inside.any()
        )

        ego_total_trajectories += 1

        # =====================================================
        # Pedestrian <-> obstacle
        # =====================================================
        neighbor_world = denorm_xy(
            neighbor_pred_np[b]
        )

        # Normalizamos:
        # single -> (1,N,T,2)
        # multi  -> (K,N,T,2)
        if neighbor_world.ndim == 3:
            neighbor_world = neighbor_world[None, ...]

        K = neighbor_world.shape[0]
        N = neighbor_world.shape[1]

        for k in range(K):

            for n in range(N):

                if not valid_neighbors[b, n]:
                    continue

                ped_inside = []

                for t in range(neighbor_world.shape[2]):

                    inside = point_in_any_polygon(
                        neighbor_world[k, n, t],
                        polygons,
                        include_boundary=True
                    )

                    ped_inside.append(inside)

                ped_inside = np.asarray(
                    ped_inside,
                    dtype=bool
                )

                ped_collision_steps += int(
                    ped_inside.sum()
                )

                ped_total_steps += int(
                    ped_inside.size
                )

                ped_collision_trajectories += int(
                    ped_inside.any()
                )

                ped_total_trajectories += 1

    return {
        "ego_obstacle_collision_steps":
            ego_collision_steps,

        "ego_obstacle_total_steps":
            ego_total_steps,

        "ego_obstacle_collision_trajectories":
            ego_collision_trajectories,

        "ego_obstacle_total_trajectories":
            ego_total_trajectories,

        "ped_obstacle_collision_steps":
            ped_collision_steps,

        "ped_obstacle_total_steps":
            ped_total_steps,

        "ped_obstacle_collision_trajectories":
            ped_collision_trajectories,

        "ped_obstacle_total_trajectories":
            ped_total_trajectories,
    }


@torch.no_grad()
def evaluate_vanilla_standard(
    model,
    data_loader,
    device,
    use_planning=False,
    planner=None,
    save_vis=False,
    num_vis_samples=10,
    min_neighbors=0,
    raw_dataset=None,
    save_attn=False,
    vis_indices=None,
):
    model.eval()

    ego_ades = []
    ego_fdes = []

    ego_minades = []
    ego_minfdes = []
    robot_collision_samples = 0
    robot_evaluable_samples = 0
    robot_dmin_sum = 0.0

    eff_accs = []
    eff_jerks = []
    eff_omegas = []
    eff_omega_changes = []

    eff_ped_min_distances = []
    eff_ped_safety_violations = []
    eff_ped_timestep_collision_rates = []
    eff_ped_trajectory_collision_rates = []

    ego_obs_collision_steps = 0
    ego_obs_total_steps = 0
    ego_obs_collision_trajs = 0
    ego_obs_total_trajs = 0

    vis_samples = []
    cost_weights_logged = None
    num_modes = None

    vis_candidate_indices = set()

    # =========================================================
    # VISUALIZATION SAMPLE SELECTION
    # =========================================================

    vis_candidate_indices = set()

    if save_vis:

        if vis_indices is not None:

            # Muestras elegidas mediante el catálogo
            vis_candidate_indices = set(vis_indices)

        elif raw_dataset is not None:

            # Compatibilidad con selección anterior
            vis_candidate_indices = get_visualization_candidates(
                raw_dataset,
                num_vis_samples,
                min_neighbors,
            )

    for batch_idx, batch in enumerate(
        tqdm(
            data_loader,
            desc="Evaluating Vanilla standard",
        )
    ):

        ego = batch[0].to(device)
        neighbors = batch[1].to(device)
        ground_truth = batch[2].to(device)

        map_segments = None
        map_mask = None
        ego_center_batch = None
        heading_batch = None

        if len(batch) >= 5:
            map_segments = batch[3].to(device)
            map_mask = batch[4].to(device)

        if len(batch) >= 7:
            ego_center_batch = batch[5].to(device)
            heading_batch = batch[6].to(device)

        current_state = make_current_state(
            ego,
            neighbors,
        )

        out = run_batch_vanilla_standard(
            model=model,
            ego=ego,
            neighbors=neighbors,
            ground_truth=ground_truth,
            map_segments=map_segments,
            map_mask=map_mask,
            return_attn=save_attn,
        )

        B = ego.shape[0]
        batch_ids = torch.arange(
            B,
            device=device,
        )

        if num_modes is None:
            num_modes = out["num_modes"]

        # =====================================================
        # ORACLE multimodal metrics
        # =====================================================

        ego_gt = ground_truth[
            :, 0, :, :2
        ]

        multi = compute_ego_multimodal_metrics(
            out["plan_trajs"],
            ego_gt,
        )

        ego_minades.extend(
            multi["minADE"].cpu().tolist()
        )

        ego_minfdes.extend(
            multi["minFDE"].cpu().tolist()
        )

        # =====================================================
        # Modo seleccionado por Score
        # =====================================================

        selected_idx = torch.argmax(
            out["scores"],
            dim=1,
        )

        plan_control_init = out["plans"][
            batch_ids,
            selected_idx,
        ]

        final_plan_traj = out["plan_trajs"][
            batch_ids,
            selected_idx,
        ]

        final_control = plan_control_init

        w = out["cost_function_weights"]

        if w.dim() == 3:
            if w.shape[1] == out["num_modes"]:
                weights_init = w[
                    batch_ids,
                    selected_idx,
                ]
            else:
                weights_init = w[:, 0]
        else:
            weights_init = w

        if batch_idx == 0:
            cost_weights_logged = (
                log_cost_weights_test(
                    weights_init,
                    use_map=getattr(
                        model,
                        "use_map",
                        False,
                    ),
                    prefix="VANILLA STANDARD TEST",
                )
            )

        # =====================================================
        # Planner
        # =====================================================

        if use_planning and planner is not None:

            final_plan_traj, final_control = (
                apply_planning_vanilla(
                    plan_control_init=
                        plan_control_init,

                    cost_function_weights_init=
                        weights_init,

                    ego=ego,

                    current_state=
                        current_state,

                    planner=planner,

                    ground_truth=
                        ground_truth,

                    T=12,

                    map_segments=
                        map_segments,

                    map_mask=
                        map_mask,
                )
            )

        # =====================================================
        # Selected ADE / FDE
        # =====================================================

        ego_disp = torch.norm(
            final_plan_traj[:, :, :2] - ego_gt,
            dim=-1,
        )  # (B,T)

        ego_ade_batch = ego_disp.mean(dim=-1)   # (B,)
        ego_fde_batch = ego_disp[:, -1]         # (B,)

        ego_ades.extend(
            ego_ade_batch.detach().cpu().tolist()
        )

        ego_fdes.extend(
            ego_fde_batch.detach().cpu().tolist()
        )

        # =====================================================
        # Seguridad contra PEATONES REALES
        # Solo evaluación; NO entran al planner
        # =====================================================

        neighbor_gt = ground_truth[
            :, 1:, :, :2
        ]

        neighbor_valid_mask = (
            neighbors[:, :, -1, 6] > 0
        )

        social_evaluable, social_collision, social_min_distance = (
            compute_vanilla_robot_pedestrian_metrics(
                final_plan_traj,
                neighbor_gt,
                neighbor_valid_mask,
                collision_threshold=0.4,
            )
        )
        robot_evaluable_samples += int(social_evaluable.sum().item())
        robot_collision_samples += int(social_collision.sum().item())
        robot_dmin_sum += float(
            social_min_distance[social_evaluable].sum().item()
        )

        eff = compute_efficiency_metrics(
            ego_traj=final_plan_traj,
            control=final_control,
            neighbor_pred=neighbor_gt,
            neighbor_valid_mask=
                neighbor_valid_mask,
            safety_distance=0.5,
            dt=0.4,
        )

        eff_accs.append(
            eff["acceleration"]
        )
        eff_jerks.append(
            eff["jerk"]
        )
        eff_omegas.append(
            eff["omega"]
        )
        eff_omega_changes.append(
            eff["omega_change"]
        )

        eff_ped_min_distances.append(
            eff[
                "ego_ped_mean_min_distance"
            ]
        )
        eff_ped_safety_violations.append(
            eff[
                "ego_ped_safety_violation"
            ]
        )
        eff_ped_timestep_collision_rates.append(
            eff[
                "ego_ped_timestep_collision_rate"
            ]
        )
        eff_ped_trajectory_collision_rates.append(
            eff[
                "ego_ped_trajectory_collision_rate"
            ]
        )

        # =====================================================
        # Obstáculos
        # =====================================================

        if (
            raw_dataset is not None
            and getattr(
                raw_dataset,
                "_polys_by_scene",
                None,
            ) is not None
        ):

            batch_start = (
                batch_idx
                * data_loader.batch_size
            )

            poly_metrics = (
                compute_polygon_collision_counts(
                    ego_traj=
                        final_plan_traj,

                    # Usamos GT únicamente para poder
                    # reutilizar esta función.
                    neighbor_pred=
                        neighbor_gt,

                    neighbors=
                        neighbors,

                    raw_dataset=
                        raw_dataset,

                    batch_start=
                        batch_start,
                )
            )

            ego_obs_collision_steps += (
                poly_metrics[
                    "ego_obstacle_collision_steps"
                ]
            )

            ego_obs_total_steps += (
                poly_metrics[
                    "ego_obstacle_total_steps"
                ]
            )

            ego_obs_collision_trajs += (
                poly_metrics[
                    "ego_obstacle_collision_trajectories"
                ]
            )

            ego_obs_total_trajs += (
                poly_metrics[
                    "ego_obstacle_total_trajectories"
                ]
            )

        # =====================================================
        # VIS
        # =====================================================

        max_vis_samples = (
            len(vis_candidate_indices)
            if vis_indices is not None
            else num_vis_samples
        )

        if (
            save_vis
            and len(vis_samples) < max_vis_samples
        ):

            batch_start = (
                batch_idx
                * data_loader.batch_size
            )

            for bb in range(B):

                if len(vis_samples) >= max_vis_samples:
                     break

                global_idx = (
                    batch_start + bb
                )

                if (
                    raw_dataset is not None
                    and global_idx
                    not in vis_candidate_indices
                ):
                    continue

                k = min(
                    3,
                    out["scores"].shape[1],
                )

                topk_idx = torch.topk(
                    out["scores"][bb],
                    k=k,
                ).indices

                ego_hist = (
                    ego[bb, :, :2]
                    .cpu()
                    .numpy()
                )

                ego_gt_vis = (
                    ground_truth[
                        bb, 0, :, :2
                    ]
                    .cpu()
                    .numpy()
                )

                nb_hist = (
                    neighbors[
                        bb, :, :, :2
                    ]
                    .cpu()
                    .numpy()
                )

                nb_gt = (
                    ground_truth[
                        bb, 1:, :, :2
                    ]
                    .cpu()
                    .numpy()
                )

                neigh_valid = (
                    neighbors[
                        bb, :, -1, 6
                    ] > 0
                ).cpu().numpy()

                ego_topk = (
                    out["plan_trajs"][
                        bb,
                        topk_idx,
                        :,
                        :2,
                    ]
                    .cpu()
                    .numpy()
                )

                topk_scores = torch.softmax(
                    out["scores"][bb],
                    dim=0,
                )[topk_idx].cpu().numpy()

                scene_id = None

                if raw_dataset is not None:

                    scene_ids = getattr(
                        raw_dataset,
                        "scene_id",
                        None,
                    )

                    if scene_ids is not None:
                        scene_id = int(scene_ids[global_idx])


                    denorm_xy = (
                        denorm_xy_factory(
                            raw_dataset,
                            global_idx,
                        )
                    )

                    ego_hist = denorm_xy(
                        ego_hist
                    )
                    ego_gt_vis = denorm_xy(
                        ego_gt_vis
                    )
                    nb_hist = denorm_xy(
                        nb_hist
                    )
                    nb_gt = denorm_xy(
                        nb_gt
                    )

                    ego_topk = np.stack(
                        [
                            denorm_xy(
                                ego_topk[j]
                            )
                            for j in range(k)
                        ],
                        axis=0,
                    )

                sample = {
                    "kind":
                        "standard_topk",

                    "ego_hist":
                        ego_hist,

                    "ego_gt":
                        ego_gt_vis,

                    "neighbors_hist":
                        nb_hist,

                    "neighbors_gt":
                        nb_gt,

                    "neighbors_valid":
                        neigh_valid,

                    "ego_topk_trajs":
                        ego_topk,

                    "ego_topk_scores":
                        topk_scores,

                    # IMPORTANTE:
                    # NO ego_topk_nb_preds

                    "ego_center":
                        ego_hist[-1].copy(),

                    "task":
                        "vanilla",

                    "sample_idx": int(global_idx),
                }

                # =====================================================
                # Atención ego -> segmentos
                # =====================================================

                attn_w = out.get("attn_w", None)

                if attn_w is not None:

                    aw = attn_w[bb]

                    # Caso esperado:
                    # (modes, heads, agents, segments)
                    if aw.dim() == 4:

                        # promedio entre modos
                        aw = aw.mean(dim=0)

                        # promedio entre heads
                        aw = aw.mean(dim=0)

                        # agente 0 = ego
                        attn_ego = aw[0]

                    # Por si viene:
                    # (heads, agents, segments)
                    elif aw.dim() == 3:

                        aw = aw.mean(dim=0)
                        attn_ego = aw[0]

                    else:

                        raise ValueError(
                            f"Forma inesperada de attn_w Vanilla: {aw.shape}"
                        )

                    attn_ego = (
                        attn_ego
                        / (attn_ego.max() + 1e-8)
                    )

                    sample["attn_ego"] = (
                        attn_ego
                        .detach()
                        .cpu()
                        .numpy()
                    )

                if scene_id is not None:
                    sample["scene_id"] = (
                        scene_id
                    )

                if (
                    map_segments is not None
                    and map_mask is not None
                ):

                    seg_ego = (
                        map_segments[bb]
                        .cpu()
                        .numpy()
                        .astype(np.float32)
                    )

                    if (
                        raw_dataset is not None
                        and ego_center_batch
                            is not None
                        and heading_batch
                            is not None
                    ):

                        center = (
                            ego_center_batch[bb]
                            .cpu()
                            .numpy()
                            .astype(np.float32)
                        )

                        heading = float(
                            heading_batch[bb]
                            .cpu()
                            .item()
                        )

                        sample[
                            "map_segments"
                        ] = segs_ego_to_world(
                            seg_ego,
                            center,
                            heading,
                        )
                    else:
                        sample[
                            "map_segments"
                        ] = seg_ego

                    sample["map_mask"] = (
                        map_mask[bb]
                        .cpu()
                        .numpy()
                    )

                vis_samples.append(
                    sample
                )

    ego_obstacle_timestep_collision_rate = (
        ego_obs_collision_steps
        / max(ego_obs_total_steps, 1)
    )

    ego_obstacle_trajectory_collision_rate = (
        ego_obs_collision_trajs
        / max(ego_obs_total_trajs, 1)
    )

    return {
        "predictor_type":
            "standard",

        "ego_ADE":
            np.mean(ego_ades)
            if ego_ades else 0.0,

        "ego_FDE":
            np.mean(ego_fdes)
            if ego_fdes else 0.0,

        "ego_minADE":
            np.mean(ego_minades)
            if ego_minades else 0.0,

        "ego_minFDE":
            np.mean(ego_minfdes)
            if ego_minfdes else 0.0,

        "CR_robot": (
            robot_collision_samples / robot_evaluable_samples
            if robot_evaluable_samples else None
        ),
        "Dmin_robot": (
            robot_dmin_sum / robot_evaluable_samples
            if robot_evaluable_samples else None
        ),
        "num_collision_samples": robot_collision_samples,
        "num_social_samples_evaluated": robot_evaluable_samples,

        "num_prediction_modes":
            num_modes,

        "acceleration":
            np.mean(eff_accs)
            if eff_accs else 0.0,

        "jerk":
            np.mean(eff_jerks)
            if eff_jerks else 0.0,

        "omega":
            np.mean(eff_omegas)
            if eff_omegas else 0.0,

        "omega_change":
            np.mean(eff_omega_changes)
            if eff_omega_changes else 0.0,

        "ego_ped_mean_min_distance":
            np.mean(
                eff_ped_min_distances
            )
            if eff_ped_min_distances
            else 0.0,

        "ego_ped_safety_violation":
            np.mean(
                eff_ped_safety_violations
            )
            if eff_ped_safety_violations
            else 0.0,

        "ego_ped_timestep_collision_rate":
            np.mean(
                eff_ped_timestep_collision_rates
            )
            if eff_ped_timestep_collision_rates
            else 0.0,

        "ego_ped_trajectory_collision_rate":
            np.mean(
                eff_ped_trajectory_collision_rates
            )
            if eff_ped_trajectory_collision_rates
            else 0.0,

        "ego_obstacle_timestep_collision_rate":
            ego_obstacle_timestep_collision_rate,

        "ego_obstacle_trajectory_collision_rate":
            ego_obstacle_trajectory_collision_rate,

        "num_samples":
            len(data_loader.dataset),

        "vis_samples":
            vis_samples,

        "cost_weights":
            cost_weights_logged,
    }

@torch.no_grad()
def evaluate_vanilla_vae(
    model,
    data_loader,
    device,
    use_planning=False,
    planner=None,
    save_vis=False,
    num_vis_samples=10,
    min_neighbors=0,
    raw_dataset=None,
    vae_prior="fixed",
    vae_num_samples=20,
    vae_select_mode="first",
    vae_vis_mode="multi",
    vis_indices=None,
):
    model.eval()

    ego_ades = []
    ego_fdes = []

    ego_minades = []
    ego_minfdes = []
    robot_collision_samples = 0
    robot_evaluable_samples = 0
    robot_dmin_sum = 0.0

    eff_accs = []
    eff_jerks = []
    eff_omegas = []
    eff_omega_changes = []

    eff_ped_min_distances = []
    eff_ped_safety_violations = []
    eff_ped_timestep_collision_rates = []
    eff_ped_trajectory_collision_rates = []

    ego_obs_collision_steps = 0
    ego_obs_total_steps = 0
    ego_obs_collision_trajs = 0
    ego_obs_total_trajs = 0

    vis_samples = []
    cost_weights_logged = None
    num_modes = None

    vis_candidate_indices = set()

    # =========================================================
    # VISUALIZATION SAMPLE SELECTION
    # =========================================================

    vis_candidate_indices = set()

    if save_vis:

        if vis_indices is not None:

            # Muestras elegidas mediante el catálogo
            vis_candidate_indices = set(vis_indices)

        elif raw_dataset is not None:

            # Compatibilidad con selección anterior
            vis_candidate_indices = get_visualization_candidates(
                raw_dataset,
                num_vis_samples,
                min_neighbors,
            )

    for batch_idx, batch in enumerate(
        tqdm(
            data_loader,
            desc="Evaluating Vanilla VAE",
        )
    ):
        ego = batch[0].to(device)
        neighbors = batch[1].to(device)
        ground_truth = batch[2].to(device)

        map_segments = None
        map_mask = None
        ego_center_batch = None
        heading_batch = None

        if len(batch) >= 5:
            map_segments = batch[3].to(device)
            map_mask = batch[4].to(device)

        if len(batch) >= 7:
            ego_center_batch = batch[5].to(device)
            heading_batch = batch[6].to(device)

        current_state = make_current_state(
            ego,
            neighbors,
        )

        out = run_batch_vanilla_vae(
            model=model,
            ego=ego,
            neighbors=neighbors,
            ground_truth=ground_truth,
            num_samples=vae_num_samples,
            vae_prior=vae_prior,
            map_segments=map_segments,
            map_mask=map_mask,
        )

        B = ego.shape[0]
        K = out["num_modes"]

        if num_modes is None:
            num_modes = K

        ego_gt = ground_truth[
            :, 0, :, :2
        ]

        # =====================================================
        # MÉTRICAS ORACLE MULTIMODALES
        # =====================================================

        multi = compute_ego_multimodal_metrics(
            out["plan_trajs"],
            ego_gt,
        )

        ego_minades.extend(
            multi["minADE"]
            .detach()
            .cpu()
            .tolist()
        )

        ego_minfdes.extend(
            multi["minFDE"]
            .detach()
            .cpu()
            .tolist()
        )

        # =====================================================
        # SELECCIÓN DE UNA MUESTRA
        # =====================================================

        batch_ids = torch.arange(
            B,
            device=device,
        )

        if vae_select_mode == "first":

            selected_idx = torch.zeros(
                B,
                dtype=torch.long,
                device=device,
            )

            plan_control_init = out["plans"][
                batch_ids,
                selected_idx,
            ]

        elif vae_select_mode == "mean_of_k":

            selected_idx = None

            plan_control_init = (
                out["plans"].mean(dim=1)
            )

        else:
            # best_of_k:
            # oracle SOLO DEL EGO
            selected_idx = multi[
                "best_ade_idx"
            ]

            plan_control_init = out["plans"][
                batch_ids,
                selected_idx,
            ]

        # =====================================================
        # COST WEIGHTS
        # =====================================================

        w = out[
            "cost_function_weights"
        ]

        if w.dim() == 3:

            if vae_select_mode == "mean_of_k":
                weights_init = w.mean(dim=1)

            elif selected_idx is not None:
                weights_init = w[
                    batch_ids,
                    selected_idx,
                ]

            else:
                weights_init = w[:, 0]

        else:
            weights_init = w

        if batch_idx == 0:
            cost_weights_logged = log_cost_weights_test(
                weights_init,
                use_map=getattr(
                    model,
                    "use_map",
                    False,
                ),
                prefix="VANILLA VAE TEST",
            )

        # =====================================================
        # TRAYECTORIA FINAL SIN PLANNER
        # =====================================================

        final_control = plan_control_init

        final_plan_traj = kinematic_model(
            final_control,
            ego[:, -1],
        )[:, :, :3]
        initial_plan_traj = final_plan_traj.clone()
        # =====================================================
        # PLANNER
        # =====================================================

        if use_planning and planner is not None:

            final_plan_traj, final_control = (
                apply_planning_vanilla(
                    plan_control_init=
                        plan_control_init,

                    cost_function_weights_init=
                        weights_init,

                    ego=ego,

                    current_state=
                        current_state,

                    planner=planner,

                    ground_truth=
                        ground_truth,

                    T=12,

                    map_segments=
                        map_segments,

                    map_mask=
                        map_mask,
                )
            )

        # =====================================================
        # ADE / FDE DE LA SALIDA FINAL
        # =====================================================

        ego_disp = torch.norm(
            final_plan_traj[:, :, :2] - ego_gt,
            dim=-1,
        )  # (B,T)

        ego_ade_batch = ego_disp.mean(dim=-1)   # (B,)
        ego_fde_batch = ego_disp[:, -1]         # (B,)

        ego_ades.extend(
            ego_ade_batch.detach().cpu().tolist()
        )

        ego_fdes.extend(
            ego_fde_batch.detach().cpu().tolist()
        )

        # =====================================================
        # SEGURIDAD VS GT DE PEATONES
        # SOLO EVALUACIÓN
        # =====================================================

        neighbor_gt = ground_truth[
            :, 1:, :, :2
        ]

        neighbor_valid_mask = (
            neighbors[:, :, -1, 6] > 0
        )

        social_evaluable, social_collision, social_min_distance = (
            compute_vanilla_robot_pedestrian_metrics(
                final_plan_traj,
                neighbor_gt,
                neighbor_valid_mask,
                collision_threshold=0.4,
            )
        )
        robot_evaluable_samples += int(social_evaluable.sum().item())
        robot_collision_samples += int(social_collision.sum().item())
        robot_dmin_sum += float(
            social_min_distance[social_evaluable].sum().item()
        )

        eff = compute_efficiency_metrics(
            ego_traj=final_plan_traj,
            control=final_control,
            neighbor_pred=neighbor_gt,
            neighbor_valid_mask=
                neighbor_valid_mask,
            safety_distance=0.5,
            dt=0.4,
        )

        eff_accs.append(
            eff["acceleration"]
        )
        eff_jerks.append(
            eff["jerk"]
        )
        eff_omegas.append(
            eff["omega"]
        )
        eff_omega_changes.append(
            eff["omega_change"]
        )

        eff_ped_min_distances.append(
            eff[
                "ego_ped_mean_min_distance"
            ]
        )

        eff_ped_safety_violations.append(
            eff[
                "ego_ped_safety_violation"
            ]
        )

        eff_ped_timestep_collision_rates.append(
            eff[
                "ego_ped_timestep_collision_rate"
            ]
        )

        eff_ped_trajectory_collision_rates.append(
            eff[
                "ego_ped_trajectory_collision_rate"
            ]
        )

        # =====================================================
        # OBSTÁCULOS
        # =====================================================

        if (
            raw_dataset is not None
            and getattr(
                raw_dataset,
                "_polys_by_scene",
                None,
            ) is not None
        ):

            batch_start = (
                batch_idx
                * data_loader.batch_size
            )

            poly_metrics = compute_polygon_collision_counts(
                ego_traj=final_plan_traj,

                # GT solo para reutilizar función;
                # no entra al modelo ni al planner
                neighbor_pred=neighbor_gt,

                neighbors=neighbors,
                raw_dataset=raw_dataset,
                batch_start=batch_start,
            )

            ego_obs_collision_steps += (
                poly_metrics[
                    "ego_obstacle_collision_steps"
                ]
            )

            ego_obs_total_steps += (
                poly_metrics[
                    "ego_obstacle_total_steps"
                ]
            )

            ego_obs_collision_trajs += (
                poly_metrics[
                    "ego_obstacle_collision_trajectories"
                ]
            )

            ego_obs_total_trajs += (
                poly_metrics[
                    "ego_obstacle_total_trajectories"
                ]
            )

        # =====================================================
        # VISUALIZACIÓN
        # =====================================================

        max_vis_samples = (
            len(vis_candidate_indices)
            if vis_indices is not None
            else num_vis_samples
        )

        if (
            save_vis
            and len(vis_samples) < max_vis_samples
        ):

            batch_start = (
                batch_idx
                * data_loader.batch_size
            )

            for bb in range(B):

                if len(vis_samples) >= max_vis_samples:
                    break

                global_idx = (
                    batch_start + bb
                )

                if (
                    raw_dataset is not None
                    and global_idx
                    not in vis_candidate_indices
                ):
                    continue

                ego_hist = (
                    ego[bb, :, :2]
                    .detach()
                    .cpu()
                    .numpy()
                )

                ego_gt_vis = (
                    ground_truth[
                        bb, 0, :, :2
                    ]
                    .detach()
                    .cpu()
                    .numpy()
                )

                nb_hist = (
                    neighbors[
                        bb, :, :, :2
                    ]
                    .detach()
                    .cpu()
                    .numpy()
                )

                nb_gt = (
                    ground_truth[
                        bb, 1:, :, :2
                    ]
                    .detach()
                    .cpu()
                    .numpy()
                )

                neigh_valid = (
                    neighbors[
                        bb, :, -1, 6
                    ] > 0
                ).detach().cpu().numpy()

                ego_samples = (
                    out["plan_trajs"][
                        bb, :, :, :2
                    ]
                    .detach()
                    .cpu()
                    .numpy()
                )

                ego_pred = (
                    final_plan_traj[
                        bb, :, :2
                    ]
                    .detach()
                    .cpu()
                    .numpy()
                )

                scene_id = None

                if raw_dataset is not None:

                    scene_ids = getattr(
                        raw_dataset,
                        "scene_id",
                        None,
                    )

                    if scene_ids is not None:
                        scene_id = int(scene_ids[global_idx])

                    denorm_xy = (
                        denorm_xy_factory(
                            raw_dataset,
                            global_idx,
                        )
                    )

                    ego_hist = denorm_xy(
                        ego_hist
                    )

                    ego_gt_vis = denorm_xy(
                        ego_gt_vis
                    )

                    nb_hist = denorm_xy(
                        nb_hist
                    )

                    nb_gt = denorm_xy(
                        nb_gt
                    )

                    ego_pred = denorm_xy(
                        ego_pred
                    )

                    ego_samples = np.stack(
                        [
                            denorm_xy(
                                ego_samples[k]
                            )
                            for k in range(
                                ego_samples.shape[0]
                            )
                        ],
                        axis=0,
                    )
                    ego_initial_vis = (
                        initial_plan_traj[bb, :, :2]
                        .detach()
                        .cpu()
                        .numpy()
                    )

                    ego_final_vis = (
                        final_plan_traj[bb, :, :2]
                        .detach()
                        .cpu()
                        .numpy()
                    )

                    if raw_dataset is not None:
                        ego_initial_vis = denorm_xy(ego_initial_vis)
                        ego_final_vis = denorm_xy(ego_final_vis)
                    
                


                sample = {
                    "kind":
                        "vanilla_vae",

                    "ego_hist":
                        ego_hist,

                    "ego_gt":
                        ego_gt_vis,

                    "ego_pred":
                        ego_pred,

                    "ego_samples_trajs":
                        ego_samples,

                    "neighbors_hist":
                        nb_hist,

                    "neighbors_gt":
                        nb_gt,

                    "neighbors_valid":
                        neigh_valid,

                    "ego_center":
                        ego_hist[-1].copy(),

                    "task":
                        "vanilla",

                    "vae_select_mode":
                        vae_select_mode,

                    "sample_idx": int(global_idx),

                    "ego_initial": ego_initial_vis,
                    "ego_final": ego_final_vis,
                    "planning_enabled": bool(use_planning),
                }

                if selected_idx is not None:
                    sample["selected_idx"] = int(
                        selected_idx[
                            bb
                        ].item()
                    )

                if scene_id is not None:
                    sample["scene_id"] = scene_id

                if (
                    map_segments is not None
                    and map_mask is not None
                ):

                    seg_ego = (
                        map_segments[bb]
                        .detach()
                        .cpu()
                        .numpy()
                        .astype(np.float32)
                    )

                    if (
                        raw_dataset is not None
                        and ego_center_batch
                            is not None
                        and heading_batch
                            is not None
                    ):

                        center = (
                            ego_center_batch[bb]
                            .detach()
                            .cpu()
                            .numpy()
                            .astype(np.float32)
                        )

                        heading = float(
                            heading_batch[bb]
                            .detach()
                            .cpu()
                            .item()
                        )

                        sample[
                            "map_segments"
                        ] = segs_ego_to_world(
                            seg_ego,
                            center,
                            heading,
                        )

                    else:
                        sample[
                            "map_segments"
                        ] = seg_ego

                    sample[
                        "map_mask"
                    ] = (
                        map_mask[bb]
                        .detach()
                        .cpu()
                        .numpy()
                    )

                vis_samples.append(
                    sample
                )

    ego_obstacle_timestep_collision_rate = (
        ego_obs_collision_steps
        / max(
            ego_obs_total_steps,
            1,
        )
    )

    ego_obstacle_trajectory_collision_rate = (
        ego_obs_collision_trajs
        / max(
            ego_obs_total_trajs,
            1,
        )
    )

    return {
        "predictor_type":
            "vae",

        "ego_ADE":
            np.mean(ego_ades)
            if ego_ades else 0.0,

        "ego_FDE":
            np.mean(ego_fdes)
            if ego_fdes else 0.0,

        "ego_minADE":
            np.mean(ego_minades)
            if ego_minades else 0.0,

        "ego_minFDE":
            np.mean(ego_minfdes)
            if ego_minfdes else 0.0,

        "CR_robot": (
            robot_collision_samples / robot_evaluable_samples
            if robot_evaluable_samples else None
        ),
        "Dmin_robot": (
            robot_dmin_sum / robot_evaluable_samples
            if robot_evaluable_samples else None
        ),
        "num_collision_samples": robot_collision_samples,
        "num_social_samples_evaluated": robot_evaluable_samples,

        "num_prediction_modes":
            num_modes,

        "acceleration":
            np.mean(eff_accs)
            if eff_accs else 0.0,

        "jerk":
            np.mean(eff_jerks)
            if eff_jerks else 0.0,

        "omega":
            np.mean(eff_omegas)
            if eff_omegas else 0.0,

        "omega_change":
            np.mean(eff_omega_changes)
            if eff_omega_changes else 0.0,

        "ego_ped_mean_min_distance":
            np.mean(
                eff_ped_min_distances
            )
            if eff_ped_min_distances
            else 0.0,

        "ego_ped_safety_violation":
            np.mean(
                eff_ped_safety_violations
            )
            if eff_ped_safety_violations
            else 0.0,

        "ego_ped_timestep_collision_rate":
            np.mean(
                eff_ped_timestep_collision_rates
            )
            if eff_ped_timestep_collision_rates
            else 0.0,

        "ego_ped_trajectory_collision_rate":
            np.mean(
                eff_ped_trajectory_collision_rates
            )
            if eff_ped_trajectory_collision_rates
            else 0.0,

        "ego_obstacle_timestep_collision_rate":
            ego_obstacle_timestep_collision_rate,

        "ego_obstacle_trajectory_collision_rate":
            ego_obstacle_trajectory_collision_rate,

        "num_samples":
            len(data_loader.dataset),

        "vis_samples":
            vis_samples,

        "cost_weights":
            cost_weights_logged,
    }

@torch.no_grad()
def evaluate_model_standard(
    model, data_loader, device,
    use_planning=False, planner=None,
    save_vis=False, num_vis_samples=10,
    min_neighbors=0, raw_dataset=None,
    save_attn: bool = False, 
    ped_collision_threshold=0.4,
    planning_weights_mode="learned",
    fixed_cost_weights=None,
):
    model.eval()



    eff_accs = []
    eff_jerks = []
    eff_omegas = []
    eff_omega_changes = []
    eff_ped_min_distances = []
    eff_ped_safety_violations = []
    eff_ped_timestep_collision_rates = []
    eff_ped_trajectory_collision_rates = []
    ego_ades, ego_fdes = [], []
    neighbor_ades, neighbor_fdes = [], []
    neighbor_minades = []
    neighbor_minfdes = []

    neighbor_jades = []
    neighbor_jfdes = []

    neighbor_cr_jades = []
    neighbor_cr_means = []

    num_prediction_modes = None
    vis_samples = []
    cost_weights_logged = None

    # =====================================================
    # Polygon collision counters
    # =====================================================
    ego_obs_collision_steps = 0
    ego_obs_total_steps = 0

    ego_obs_collision_trajs = 0
    ego_obs_total_trajs = 0

    ped_obs_collision_steps = 0
    ped_obs_total_steps = 0

    ped_obs_collision_trajs = 0
    ped_obs_total_trajs = 0

    vis_candidate_indices = set()
    if save_vis and raw_dataset is not None:
        vis_candidate_indices = get_visualization_candidates(raw_dataset, num_vis_samples, min_neighbors)

    for batch_idx, batch in enumerate(tqdm(data_loader, desc="Evaluating standard predictor")):
        ego = batch[0].to(device)
        neighbors = batch[1].to(device)
        ground_truth = batch[2].to(device)
        map_segments = None
        map_mask = None
        ego_center_batch = None
        heading_batch = None

        if len(batch) >= 5:
            map_segments = batch[3].to(device)
            map_mask = batch[4].to(device)

        if len(batch) >= 7:
            ego_center_batch = batch[5].to(device)  # (B,2)
            heading_batch = batch[6].to(device)     # (B,1)

        current_state = make_current_state(ego, neighbors)

        model_out = run_batch_standard(
            model=model,
            ego=ego,
            neighbors=neighbors,
            ground_truth=ground_truth,
            map_segments=map_segments,
            map_mask=map_mask,
            return_attn=save_attn,
            )
        
        # =====================================================
        # Métricas multimodales de predicción
        # =====================================================

        predictions_all = model_out[
            "predictions_all"
        ]

        if num_prediction_modes is None:
            num_prediction_modes = (
                predictions_all.shape[1]
            )

        multi_metrics = (
            compute_multimodal_pedestrian_metrics(
                predictions_all,
                ground_truth,
                collision_threshold=
                    ped_collision_threshold,
            )
        )

        neighbor_minades.extend(
            multi_metrics["minADE"]
            .detach()
            .cpu()
            .tolist()
        )

        neighbor_minfdes.extend(
            multi_metrics["minFDE"]
            .detach()
            .cpu()
            .tolist()
        )

        neighbor_jades.extend(
            multi_metrics["JADE"]
            .detach()
            .cpu()
            .tolist()
        )

        neighbor_jfdes.extend(
            multi_metrics["JFDE"]
            .detach()
            .cpu()
            .tolist()
        )
        neighbor_cr_jades.extend(
            multi_metrics["CR_JADE"]
            .detach()
            .cpu()
            .tolist()
        )
        neighbor_cr_means.extend(
            multi_metrics["CR_mean"].detach().cpu().tolist()
        )
        if batch_idx == 0 and planning_weights_mode == "learned":
            cost_weights_logged = log_cost_weights_test(
                model_out["cost_function_weights"],
                use_map=getattr(model, "use_map", False),
                prefix="STANDARD TEST"
            )
        # Elegir modo final: argmax de scores
        batch_ids = torch.arange(ego.shape[0], device=device)
        best_mode_idx = torch.argmax(model_out["scores"], dim=1)  # (B,)

        # Trayectoria y predicción del modo seleccionado ANTES del planner
        final_plan_traj = model_out["plan_trajs"][batch_ids, best_mode_idx]          # (B,T,3)
        initial_plan_traj = final_plan_traj.clone()
        final_prediction = model_out["predictions_all"][batch_ids, best_mode_idx]    # (B,N,T,2)

        # Control inicial del modo seleccionado
        plan_control_init = model_out["plans"][batch_ids, best_mode_idx]             # (B,T,2)

        # Por defecto, si NO hay planning, el control final es el control inicial
        final_control = plan_control_init

        # Si hay planning, Theseus refina el control
        if use_planning and planner is not None:

            w = resolve_planning_weights(
                model_out["cost_function_weights"], planner,
                mode=planning_weights_mode, fixed_weights=fixed_cost_weights,
            )

            final_plan_traj, final_control = apply_planning_single(
                plan_control_init=plan_control_init,
                prediction_init=final_prediction,
                cost_function_weights_init=w,
                ego=ego,
                current_state=current_state,
                planner=planner,
                ground_truth=ground_truth,
                T=12,
                map_segments=map_segments,
                map_mask=map_mask,
            )
        if (
            raw_dataset is not None
            and getattr(raw_dataset, "_polys_by_scene", None) is not None
        ):

            batch_start = batch_idx * data_loader.batch_size

            poly_metrics = compute_polygon_collision_counts(
                ego_traj=final_plan_traj,
                neighbor_pred=final_prediction,
                neighbors=neighbors,
                raw_dataset=raw_dataset,
                batch_start=batch_start,
            )

            ego_obs_collision_steps += (
                poly_metrics["ego_obstacle_collision_steps"]
            )

            ego_obs_total_steps += (
                poly_metrics["ego_obstacle_total_steps"]
            )

            ego_obs_collision_trajs += (
                poly_metrics["ego_obstacle_collision_trajectories"]
            )

            ego_obs_total_trajs += (
                poly_metrics["ego_obstacle_total_trajectories"]
            )

            ped_obs_collision_steps += (
                poly_metrics["ped_obstacle_collision_steps"]
            )

            ped_obs_total_steps += (
                poly_metrics["ped_obstacle_total_steps"]
            )

            ped_obs_collision_trajs += (
                poly_metrics["ped_obstacle_collision_trajectories"]
            )

            ped_obs_total_trajs += (
                poly_metrics["ped_obstacle_total_trajectories"]
            )
        # =========================
        # Efficiency / safety metrics
        # =========================
        neighbor_valid_mask = neighbors[:, :, -1, 6] > 0
        eff = compute_efficiency_metrics(
            ego_traj=final_plan_traj,
            control=final_control,
            neighbor_pred=final_prediction,
            neighbor_valid_mask=neighbor_valid_mask,
            safety_distance=0.5,
            dt=0.4,
        )

        eff_accs.append(eff["acceleration"])
        eff_jerks.append(eff["jerk"])
        eff_omegas.append(eff["omega"])
        eff_omega_changes.append(eff["omega_change"])
        eff_ped_min_distances.append(
        eff["ego_ped_mean_min_distance"]
        )

        eff_ped_safety_violations.append(
            eff["ego_ped_safety_violation"]
        )

        eff_ped_timestep_collision_rates.append(
            eff["ego_ped_timestep_collision_rate"]
        )

        eff_ped_trajectory_collision_rates.append(
            eff["ego_ped_trajectory_collision_rate"]
        )

        # Metrics - ego
        ego_gt = ground_truth[:, 0, :, :2]
        ego_pred = final_plan_traj[:, :, :2]
        ade, fde = compute_ade_fde(ego_pred, ego_gt)
        ego_ades.append(ade)
        ego_fdes.append(fde)

        # Metrics - neighbors
        neighbor_gt = ground_truth[:, 1:, :, :2]
        neighbor_pred = final_prediction[:, :, :, :2]
        valid_mask = torch.sum(torch.abs(neighbor_gt), dim=(2, 3)) > 0

        for bb in range(neighbor_gt.shape[0]):
            for n in range(neighbor_gt.shape[1]):
                if valid_mask[bb, n]:
                    ade, fde = compute_ade_fde(
                        neighbor_pred[bb, n:n+1],
                        neighbor_gt[bb, n:n+1]
                    )
                    neighbor_ades.append(ade)
                    neighbor_fdes.append(fde)

        # Visualizations
        # (tu visual standard ya la tienes, no la toco aquí para no alargar)
        # Si quieres también te la ajusto a "final only", pero lo principal era VAE.
        if save_vis and len(vis_samples) < num_vis_samples:
            batch_start = batch_idx * data_loader.batch_size
            for bb in range(ego.shape[0]):
                if len(vis_samples) >= num_vis_samples:
                    break

                global_idx = batch_start + bb
                
                if raw_dataset is not None and global_idx not in vis_candidate_indices:
                    continue

                sample_multi = pack_vis_sample_standard_topk(
                    b=bb,
                    batch_start=batch_start,
                    ego=ego,
                    neighbors=neighbors,
                    ground_truth=ground_truth,
                    plan_trajs_all=model_out["plan_trajs"],
                    predictions_all=model_out["predictions_all"],
                    scores=model_out["scores"],
                    topk=3,
                    raw_dataset=raw_dataset
                )
                # ---- Adjuntar mapa local ----
                if map_segments is not None and map_mask is not None:
                    # ---- Adjuntar mapa local (segmentos) en WORLD ----
                    if map_segments is not None and map_mask is not None and raw_dataset is not None:
                        seg_ego = map_segments[bb].detach().cpu().numpy().astype(np.float32)

                        ego_center_world = ego_center_batch[bb].detach().cpu().numpy().astype(np.float32)
                        heading = float(heading_batch[bb].detach().cpu().item())

                        seg_world = segs_ego_to_world(seg_ego, ego_center_world, heading)

                        sample_multi["map_segments"] = seg_world
                        sample_multi["map_mask"]     = map_mask[bb].detach().cpu().numpy()
                    elif map_segments is not None and map_mask is not None:
                        # fallback: si no hay raw_dataset, dejamos en el frame actual
                        sample_multi["map_segments"] = map_segments[bb].detach().cpu().numpy()
                        sample_multi["map_mask"]     = map_mask[bb].detach().cpu().numpy()
                # ---- Adjuntar atención (solo ego) si existe ----
                attn_w = model_out.get("attn_w", None)   # esperado: (B, modes, heads, A, M)
                if attn_w is not None:
                    aw = attn_w[bb]               # (modes, heads, A, M)
                    aw = aw.mean(dim=0)           # promedio modos -> (heads, A, M)
                    aw = aw.mean(dim=0)           # promedio heads -> (A, M)
                    attn_ego = aw[0]              # ego idx 0 -> (M,)
                    attn_ego = attn_ego / (attn_ego.max() + 1e-8)
                    sample_multi["attn_ego"] = attn_ego.detach().cpu().numpy()
                vis_samples.append(sample_multi)

    ego_obstacle_timestep_collision_rate = (
        ego_obs_collision_steps /
        max(ego_obs_total_steps, 1)
    )

    ego_obstacle_trajectory_collision_rate = (
        ego_obs_collision_trajs /
        max(ego_obs_total_trajs, 1)
    )

    ped_obstacle_timestep_collision_rate = (
        ped_obs_collision_steps /
        max(ped_obs_total_steps, 1)
    )

    ped_obstacle_trajectory_collision_rate = (
        ped_obs_collision_trajs /
        max(ped_obs_total_trajs, 1)
    )
    return {
        "predictor_type": "standard",
        "ego_ADE": np.mean(ego_ades) if ego_ades else 0.0,
        "ego_FDE": np.mean(ego_fdes) if ego_fdes else 0.0,
        "neighbor_ADE": np.mean(neighbor_ades) if neighbor_ades else 0.0,
        "neighbor_FDE": np.mean(neighbor_fdes) if neighbor_fdes else 0.0,
        "neighbor_minADE":
            np.mean(neighbor_minades)
            if neighbor_minades else 0.0,

        "neighbor_minFDE":
            np.mean(neighbor_minfdes)
            if neighbor_minfdes else 0.0,

        "neighbor_JADE":
            np.mean(neighbor_jades)
            if neighbor_jades else 0.0,

        "neighbor_JFDE":
            np.mean(neighbor_jfdes)
            if neighbor_jfdes else 0.0,

        "neighbor_CR_JADE":
            np.mean(neighbor_cr_jades)
            if neighbor_cr_jades else 0.0,
        "neighbor_CR_mean":
            np.mean(neighbor_cr_means)
            if neighbor_cr_means else 0.0,

        "num_prediction_modes":
            num_prediction_modes,
        "acceleration": np.mean(eff_accs) if eff_accs else 0.0,
        "jerk": np.mean(eff_jerks) if eff_jerks else 0.0,
        "omega": np.mean(eff_omegas) if eff_omegas else 0.0,
        "omega_change": np.mean(eff_omega_changes) if eff_omega_changes else 0.0,
        "ego_ped_mean_min_distance":
            np.mean(eff_ped_min_distances)
            if eff_ped_min_distances else 0.0,

        "ego_ped_safety_violation":
            np.mean(eff_ped_safety_violations)
            if eff_ped_safety_violations else 0.0,

        "ego_ped_timestep_collision_rate":
            np.mean(eff_ped_timestep_collision_rates)
            if eff_ped_timestep_collision_rates else 0.0,

        "ego_ped_trajectory_collision_rate":
            np.mean(eff_ped_trajectory_collision_rates)
            if eff_ped_trajectory_collision_rates else 0.0,

        "ego_obstacle_timestep_collision_rate":
            ego_obstacle_timestep_collision_rate,

        "ego_obstacle_trajectory_collision_rate":
            ego_obstacle_trajectory_collision_rate,

        "ped_obstacle_timestep_collision_rate":
            ped_obstacle_timestep_collision_rate,

        "ped_obstacle_trajectory_collision_rate":
            ped_obstacle_trajectory_collision_rate,
        "num_samples": len(data_loader.dataset),
        "num_neighbors_evaluated": len(neighbor_ades),
        "vis_samples": vis_samples,
        "cost_weights": cost_weights_logged,
    }


@torch.no_grad()
def evaluate_model_vae(
    model, data_loader, device,
    use_planning=False, planner=None,
    save_vis=False, num_vis_samples=10,
    min_neighbors=0, raw_dataset=None,
    vae_prior="fixed",
    vae_num_samples=15,
    vae_select_mode="best_of_k",      # best_of_k | mean_of_k | first
    vae_vis_mode="final",
    save_attn: bool = False,              # final | multi | both
    planner_all_samples=False,
    ped_collision_threshold=0.4,
    planning_weights_mode="learned",
    fixed_cost_weights=None,
):
    """
    Nuevo flujo VAE:
    1) sample K (plans, neighbors)
    2) selecciona UNA (best_of_k) o promedio (mean_of_k)
    3) planner optimiza UNA vez
    4) visualiza una escena final (y opcionalmente también las K muestras)
    """
    model.eval()

    eff_accs = []
    eff_jerks = []
    eff_omegas = []
    eff_omega_changes = []
    eff_ped_min_distances = []
    eff_ped_safety_violations = []
    eff_ped_timestep_collision_rates = []
    eff_ped_trajectory_collision_rates = []
    ego_ades, ego_fdes = [], []
    neighbor_ades, neighbor_fdes = [], []
    neighbor_minades = []
    neighbor_minfdes = []

    neighbor_jades = []
    neighbor_jfdes = []

    neighbor_cr_jades = []
    neighbor_cr_means = []

    num_prediction_modes = None
    vis_samples = []
    cost_weights_logged = None

    # =====================================================
    # Polygon collision counters
    # =====================================================
    ego_obs_collision_steps = 0
    ego_obs_total_steps = 0

    ego_obs_collision_trajs = 0
    ego_obs_total_trajs = 0

    ped_obs_collision_steps = 0
    ped_obs_total_steps = 0

    ped_obs_collision_trajs = 0
    ped_obs_total_trajs = 0

    vis_candidate_indices = set()
    if save_vis and raw_dataset is not None:
        vis_candidate_indices = get_visualization_candidates(raw_dataset, num_vis_samples, min_neighbors)

    for batch_idx, batch in enumerate(tqdm(data_loader, desc="Evaluating VAE predictor")):
        ego = batch[0].to(device)
        neighbors = batch[1].to(device)
        ground_truth = batch[2].to(device)

        map_segments = None
        map_mask = None
        ego_center_batch = None
        heading_batch = None

        if len(batch) >= 5:
            map_segments = batch[3].to(device)
            map_mask = batch[4].to(device)

        if len(batch) >= 7:
            ego_center_batch = batch[5].to(device)  # (B,2)
            heading_batch = batch[6].to(device)     # (B,1)

        current_state = make_current_state(ego, neighbors)

        # 1) Genera K muestras
        model_out = run_batch_vae(
            model=model,
            ego=ego,
            neighbors=neighbors,
            ground_truth=ground_truth,
            num_samples=vae_num_samples,
            vae_prior=vae_prior,
            map_segments=map_segments,
            map_mask=map_mask,
            return_attn=save_attn,
            )
        predictions_all = model_out[
            "predictions_all"
        ]

        if num_prediction_modes is None:
            num_prediction_modes = (
                predictions_all.shape[1]
            )

        multi_metrics = (
            compute_multimodal_pedestrian_metrics(
                predictions_all,
                ground_truth,
                collision_threshold=ped_collision_threshold,
            )
        )

        neighbor_minades.extend(
            multi_metrics["minADE"]
            .detach()
            .cpu()
            .tolist()
        )

        neighbor_minfdes.extend(
            multi_metrics["minFDE"]
            .detach()
            .cpu()
            .tolist()
        )

        neighbor_jades.extend(
            multi_metrics["JADE"]
            .detach()
            .cpu()
            .tolist()
        )

        neighbor_jfdes.extend(
            multi_metrics["JFDE"]
            .detach()
            .cpu()
            .tolist()
        )

        neighbor_cr_jades.extend(
            multi_metrics["CR_JADE"]
            .detach()
            .cpu()
            .tolist()
        )
        neighbor_cr_means.extend(
            multi_metrics["CR_mean"].detach().cpu().tolist()
        )
        # 2) Selección antes del planner
        if planner_all_samples:

            # Todas las salidas del VAE
            plans_all = model_out["plans"]
            predictions_all = model_out["predictions_all"]
            weights_all = model_out["cost_function_weights"]

            # ---------------------------------------------------------
            # Una sola inicialización para la trayectoria del ego.
            # Por ahora usamos el promedio de los controles VAE.
            # ---------------------------------------------------------
            plan_control_init = plans_all.mean(dim=1)

            # ---------------------------------------------------------
            # IMPORTANTE:
            # conservar las K predicciones de peatones.
            #
            # (B, K, N, T, 2)
            # ---------------------------------------------------------
            prediction_init = predictions_all

            # ---------------------------------------------------------
            # Los pesos contextuales dependen del pasado.
            # No necesitamos K pesos distintos.
            # ---------------------------------------------------------
            if weights_all.dim() == 3:
                weights_init = weights_all[:, 0]
            else:
                weights_init = weights_all

            selected_idx = None

            aux_vis = {
                "plan_trajs_all": model_out["plan_trajs"],
                "predictions_all": predictions_all,
                "selected_idx": None,
            }

        else:

            plan_control_init, prediction_init, weights_init, selected_idx, aux_vis = \
                select_vae_candidate_before_planning(
                    model_out=model_out,
                    ground_truth=ground_truth,
                    selection_mode=vae_select_mode
                )
        if batch_idx == 0 and planning_weights_mode == "learned":
            cost_weights_logged = log_cost_weights_test(
                weights_init,
                use_map=getattr(model, "use_map", False),
                prefix="VAE TEST"
            )

        # 3) Planner: UNA sola optimización (si use_planning)
        if use_planning and planner is not None:
            weights_init = resolve_planning_weights(
                weights_init, planner,
                mode=planning_weights_mode, fixed_weights=fixed_cost_weights,
            )
            final_plan_traj, final_control = apply_planning_single(
                plan_control_init=plan_control_init,
                prediction_init=prediction_init,
                cost_function_weights_init=weights_init,
                ego=ego,
                current_state=current_state,
                planner=planner,
                ground_truth=ground_truth,
                T=12,
                map_segments=map_segments,
                map_mask=map_mask,
            )
        else:
            final_control = plan_control_init
            final_plan_traj = kinematic_model(final_control, ego[:, -1])[:, :, :3]

        final_prediction = prediction_init  # vecinos (seleccionados o promedio)
        if planner_all_samples:
            prediction_for_metrics = final_prediction.mean(dim=1)
            prediction_for_vis = final_prediction.mean(dim=1)
        else:
            prediction_for_metrics = final_prediction
            prediction_for_vis = final_prediction

        if (
            raw_dataset is not None
            and getattr(raw_dataset, "_polys_by_scene", None) is not None
        ):

            batch_start = batch_idx * data_loader.batch_size

            poly_metrics = compute_polygon_collision_counts(
                ego_traj=final_plan_traj,
                neighbor_pred=final_prediction,
                neighbors=neighbors,
                raw_dataset=raw_dataset,
                batch_start=batch_start,
            )

            ego_obs_collision_steps += (
                poly_metrics["ego_obstacle_collision_steps"]
            )

            ego_obs_total_steps += (
                poly_metrics["ego_obstacle_total_steps"]
            )

            ego_obs_collision_trajs += (
                poly_metrics["ego_obstacle_collision_trajectories"]
            )

            ego_obs_total_trajs += (
                poly_metrics["ego_obstacle_total_trajectories"]
            )

            ped_obs_collision_steps += (
                poly_metrics["ped_obstacle_collision_steps"]
            )

            ped_obs_total_steps += (
                poly_metrics["ped_obstacle_total_steps"]
            )

            ped_obs_collision_trajs += (
                poly_metrics["ped_obstacle_collision_trajectories"]
            )

            ped_obs_total_trajs += (
                poly_metrics["ped_obstacle_total_trajectories"]
            )

        neighbor_valid_mask = neighbors[:, :, -1, 6] > 0
        eff = compute_efficiency_metrics(
            ego_traj=final_plan_traj,
            control=final_control,
            neighbor_pred=final_prediction,
            neighbor_valid_mask=neighbor_valid_mask,
            safety_distance=0.5,
            dt=0.4,
        )
        eff_accs.append(eff["acceleration"])
        eff_jerks.append(eff["jerk"])
        eff_omegas.append(eff["omega"])
        eff_omega_changes.append(eff["omega_change"])
        eff_ped_min_distances.append(
            eff["ego_ped_mean_min_distance"]
        )

        eff_ped_safety_violations.append(
            eff["ego_ped_safety_violation"]
        )

        eff_ped_timestep_collision_rates.append(
            eff["ego_ped_timestep_collision_rate"]
        )

        eff_ped_trajectory_collision_rates.append(
            eff["ego_ped_trajectory_collision_rate"]
        )

        # 4) Metrics - ego
        ego_gt = ground_truth[:, 0, :, :2]
        ego_pred = final_plan_traj[:, :, :2]
        ade, fde = compute_ade_fde(ego_pred, ego_gt)
        ego_ades.append(ade)
        ego_fdes.append(fde)

        # 5) Metrics - neighbors
        neighbor_gt = ground_truth[:, 1:, :, :2]
        neighbor_pred = prediction_for_metrics[..., :2]
        valid_mask = torch.sum(torch.abs(neighbor_gt), dim=(2, 3)) > 0

        for bb in range(neighbor_gt.shape[0]):
            for n in range(neighbor_gt.shape[1]):
                if valid_mask[bb, n]:
                    ade, fde = compute_ade_fde(
                        neighbor_pred[bb, n:n+1],
                        neighbor_gt[bb, n:n+1]
                    )
                    neighbor_ades.append(ade)
                    neighbor_fdes.append(fde)

        # 6) Visualizations
        if save_vis:

            batch_start = batch_idx * data_loader.batch_size

            for bb in range(ego.shape[0]):

                final_count = sum(item.get("kind") == "vae_final" for item in vis_samples)
                multi_count = sum(item.get("kind") == "vae_multi" for item in vis_samples)
                final_done = vae_vis_mode not in ("final", "both") or final_count >= num_vis_samples
                multi_done = vae_vis_mode not in ("multi", "both") or multi_count >= num_vis_samples
                if final_done and multi_done:
                    break

                global_idx = batch_start + bb

                if global_idx not in vis_candidate_indices:
                    continue
                
                # =====================================================
                # NUEVO: planner usando todas las muestras
                # =====================================================
                if planner_all_samples:

                    ego_hist = ego[bb, :, :2].cpu().numpy()
                    ego_gt = ground_truth[bb, 0, :, :2].cpu().numpy()

                    nb_hist = neighbors[bb, :, :, :2].cpu().numpy()
                    nb_gt = ground_truth[bb, 1:, :, :2].cpu().numpy()

                    neigh_valid = (
                        neighbors[bb, :, -1, 6] > 0
                    ).cpu().numpy()

                    ego_pred = (
                        final_plan_traj[bb, :, :2]
                        .cpu()
                        .numpy()
                    )

                    neighbor_samples = (
                        aux_vis["predictions_all"][bb, :, :, :, :2]
                        .cpu()
                        .numpy()
                    )  # (K,N,T,2)

                    scene_id = None

                    if raw_dataset is not None:

                        raw_idx = batch_start + bb

                        if (
                            hasattr(raw_dataset, "scene_id")
                            and raw_dataset.scene_id is not None
                        ):
                            scene_id = int(
                                raw_dataset.scene_id[raw_idx]
                            )

                        denorm_xy = denorm_xy_factory(
                            raw_dataset,
                            raw_idx
                        )

                        ego_hist = denorm_xy(ego_hist)
                        ego_gt = denorm_xy(ego_gt)
                        nb_hist = denorm_xy(nb_hist)
                        nb_gt = denorm_xy(nb_gt)
                        ego_pred = denorm_xy(ego_pred)

                        neighbor_samples = np.stack(
                            [
                                denorm_xy(neighbor_samples[k])
                                for k in range(
                                    neighbor_samples.shape[0]
                                )
                            ],
                            axis=0
                        )

                    sample_all = {
                        "kind": "vae_all_samples",

                        "ego_hist": ego_hist,
                        "ego_gt": ego_gt,
                        "ego_pred": ego_pred,

                        "neighbors_hist": nb_hist,
                        "neighbors_gt": nb_gt,
                        "neighbors_valid": neigh_valid,

                        "neighbor_samples_preds": neighbor_samples,

                        "ego_center": ego_hist[-1].copy(),
                    }

                    if scene_id is not None:
                        sample_all["scene_id"] = scene_id

                    # =========================
                    # mapa
                    # =========================
                    if map_segments is not None and map_mask is not None:

                        if (
                            raw_dataset is not None
                            and ego_center_batch is not None
                            and heading_batch is not None
                        ):

                            seg_ego = (
                                map_segments[bb]
                                .detach()
                                .cpu()
                                .numpy()
                                .astype(np.float32)
                            )

                            ego_center_world = (
                                ego_center_batch[bb]
                                .detach()
                                .cpu()
                                .numpy()
                                .astype(np.float32)
                            )

                            heading = float(
                                heading_batch[bb]
                                .detach()
                                .cpu()
                                .item()
                            )

                            seg_world = segs_ego_to_world(
                                seg_ego,
                                ego_center_world,
                                heading,
                            )

                            sample_all["map_segments"] = seg_world
                            sample_all["map_mask"] = (
                                map_mask[bb]
                                .detach()
                                .cpu()
                                .numpy()
                            )

                        else:

                            sample_all["map_segments"] = (
                                map_segments[bb]
                                .detach()
                                .cpu()
                                .numpy()
                            )

                            sample_all["map_mask"] = (
                                map_mask[bb]
                                .detach()
                                .cpu()
                                .numpy()
                            )

                    # =========================
                    # atención
                    # =========================
                    attn_w = model_out.get("attn_w", None)

                    if attn_w is not None:

                        aw = attn_w[bb]
                        aw = aw.mean(dim=0)
                        aw = aw.mean(dim=0)

                        attn_ego = aw[0]
                        attn_ego = (
                            attn_ego /
                            (attn_ego.max() + 1e-8)
                        )

                        sample_all["attn_ego"] = (
                            attn_ego
                            .detach()
                            .cpu()
                            .numpy()
                        )

                    vis_samples.append(sample_all)

                    continue
                # =====================================================
                # FINAL
                # =====================================================
                if vae_vis_mode in ("final", "both") and final_count < num_vis_samples:

                    sample_final = pack_vis_sample_vae_final_only(
                        b=bb,
                        batch_start=batch_start,
                        ego=ego,
                        neighbors=neighbors,
                        ground_truth=ground_truth,
                        final_plan_traj=final_plan_traj,
                        final_prediction=prediction_for_vis,
                        raw_dataset=raw_dataset,
                    )

                    sample_final["vae_select_mode"] = vae_select_mode

                    # mapa
                    if map_segments is not None and map_mask is not None:

                        if (
                            raw_dataset is not None
                            and ego_center_batch is not None
                            and heading_batch is not None
                        ):

                            seg_ego = (
                                map_segments[bb]
                                .detach()
                                .cpu()
                                .numpy()
                                .astype(np.float32)
                            )

                            ego_center_world = (
                                ego_center_batch[bb]
                                .detach()
                                .cpu()
                                .numpy()
                                .astype(np.float32)
                            )

                            heading = float(
                                heading_batch[bb]
                                .detach()
                                .cpu()
                                .item()
                            )

                            seg_world = segs_ego_to_world(
                                seg_ego,
                                ego_center_world,
                                heading,
                            )

                            sample_final["map_segments"] = seg_world
                            sample_final["map_mask"] = (
                                map_mask[bb].detach().cpu().numpy()
                            )

                        else:
                            sample_final["map_segments"] = (
                                map_segments[bb].detach().cpu().numpy()
                            )
                            sample_final["map_mask"] = (
                                map_mask[bb].detach().cpu().numpy()
                            )
                    # ---- Adjuntar atención (solo ego) ----
                    attn_w = model_out.get("attn_w", None)

                    if attn_w is not None:
                        aw = attn_w[bb]               # (modes, heads, A, M)
                        aw = aw.mean(dim=0)           # (heads, A, M)
                        aw = aw.mean(dim=0)           # (A, M)

                        attn_ego = aw[0]              # (M,)
                        attn_ego = attn_ego / (attn_ego.max() + 1e-8)

                        sample_final["attn_ego"] = (
                            attn_ego.detach().cpu().numpy()
                        )
                    vis_samples.append(sample_final)

                # =====================================================
                # MULTI
                # =====================================================
                if vae_vis_mode in ("multi", "both") and multi_count < num_vis_samples:

                    sample_multi = pack_vis_sample_vae_multi_optional(
                        b=bb,
                        batch_start=batch_start,
                        ego=ego,
                        neighbors=neighbors,
                        ground_truth=ground_truth,
                        plan_trajs_all=aux_vis["plan_trajs_all"],
                        predictions_all=aux_vis["predictions_all"],
                        selected_idx=aux_vis["selected_idx"],
                        raw_dataset=raw_dataset,
                    )

                    sample_multi["vae_select_mode"] = vae_select_mode

                    if map_segments is not None and map_mask is not None:

                        if (
                            raw_dataset is not None
                            and ego_center_batch is not None
                            and heading_batch is not None
                        ):

                            seg_ego = (
                                map_segments[bb]
                                .detach()
                                .cpu()
                                .numpy()
                                .astype(np.float32)
                            )

                            ego_center_world = (
                                ego_center_batch[bb]
                                .detach()
                                .cpu()
                                .numpy()
                                .astype(np.float32)
                            )

                            heading = float(
                                heading_batch[bb]
                                .detach()
                                .cpu()
                                .item()
                            )

                            seg_world = segs_ego_to_world(
                                seg_ego,
                                ego_center_world,
                                heading,
                            )

                            sample_multi["map_segments"] = seg_world
                            sample_multi["map_mask"] = (
                                map_mask[bb].detach().cpu().numpy()
                            )

                        else:
                            sample_multi["map_segments"] = (
                                map_segments[bb].detach().cpu().numpy()
                            )
                            sample_multi["map_mask"] = (
                                map_mask[bb].detach().cpu().numpy()
                            )

                    # atención
                    attn_w = model_out.get("attn_w", None)

                    if attn_w is not None:
                        aw = attn_w[bb].mean(dim=0).mean(dim=0)
                        attn_ego = aw[0]
                        attn_ego = attn_ego / (attn_ego.max() + 1e-8)

                        sample_multi["attn_ego"] = (
                            attn_ego.detach().cpu().numpy()
                        )

                    vis_samples.append(sample_multi)

    ego_obstacle_timestep_collision_rate = (
        ego_obs_collision_steps /
        max(ego_obs_total_steps, 1)
    )

    ego_obstacle_trajectory_collision_rate = (
        ego_obs_collision_trajs /
        max(ego_obs_total_trajs, 1)
    )

    ped_obstacle_timestep_collision_rate = (
        ped_obs_collision_steps /
        max(ped_obs_total_steps, 1)
    )

    ped_obstacle_trajectory_collision_rate = (
        ped_obs_collision_trajs /
        max(ped_obs_total_trajs, 1)
    )

    return {
        "predictor_type": "vae",
        "num_prediction_modes": num_prediction_modes,
        "ego_ADE": np.mean(ego_ades) if ego_ades else 0.0,
        "ego_FDE": np.mean(ego_fdes) if ego_fdes else 0.0,
        "neighbor_ADE": np.mean(neighbor_ades) if neighbor_ades else 0.0,
        "neighbor_FDE": np.mean(neighbor_fdes) if neighbor_fdes else 0.0,
                "neighbor_minADE":
            np.mean(neighbor_minades)
            if neighbor_minades else 0.0,

        "neighbor_minFDE":
            np.mean(neighbor_minfdes)
            if neighbor_minfdes else 0.0,

        "neighbor_JADE":
            np.mean(neighbor_jades)
            if neighbor_jades else 0.0,

        "neighbor_JFDE":
            np.mean(neighbor_jfdes)
            if neighbor_jfdes else 0.0,

        "neighbor_CR_JADE":
            np.mean(neighbor_cr_jades)
            if neighbor_cr_jades else 0.0,
        "neighbor_CR_mean":
            np.mean(neighbor_cr_means)
            if neighbor_cr_means else 0.0,
        "acceleration": np.mean(eff_accs) if eff_accs else 0.0,
        "jerk": np.mean(eff_jerks) if eff_jerks else 0.0,
        "omega": np.mean(eff_omegas) if eff_omegas else 0.0,
        "omega_change": np.mean(eff_omega_changes) if eff_omega_changes else 0.0,
        "ego_ped_mean_min_distance":
            np.mean(eff_ped_min_distances)
            if eff_ped_min_distances else 0.0,

        "ego_ped_safety_violation":
            np.mean(eff_ped_safety_violations)
            if eff_ped_safety_violations else 0.0,

        "ego_ped_timestep_collision_rate":
            np.mean(eff_ped_timestep_collision_rates)
            if eff_ped_timestep_collision_rates else 0.0,

        "ego_ped_trajectory_collision_rate":
            np.mean(eff_ped_trajectory_collision_rates)
            if eff_ped_trajectory_collision_rates else 0.0,

        "ego_obstacle_timestep_collision_rate":
            ego_obstacle_timestep_collision_rate,

        "ego_obstacle_trajectory_collision_rate":
            ego_obstacle_trajectory_collision_rate,

        "ped_obstacle_timestep_collision_rate":
            ped_obstacle_timestep_collision_rate,

        "ped_obstacle_trajectory_collision_rate":
            ped_obstacle_trajectory_collision_rate,
        "num_samples": len(data_loader.dataset),
        "num_neighbors_evaluated": len(neighbor_ades),
        "vis_samples": vis_samples,
        "cost_weights": cost_weights_logged,
    }


# =========================================================
# Main
# =========================================================

def main():
    parser = argparse.ArgumentParser(description="Test ETH/UCY")
    # Checkpoint and dataset
    parser.add_argument( "--model_path", type=str, required=True, help=( "Checkpoint .pth; con --all_scenes también puede ser la carpeta " "raíz creada por train.py, que contiene el manifiesto de checkpoints." ), )
    parser.add_argument("--test_set", type=str, required=True)
    parser.add_argument("--name", type=str, default="test_result")
    # Runtime and model
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--use_planning", action="store_true")
    parser.add_argument( "--planning_weights_mode", choices=["learned", "fixed"], default="learned", help="Pesos de Theseus: aprendidos por la red (predeterminado) o constantes.", )
    parser.add_argument( "--fixed_cost_weights", type=float, nargs="+", default=None, metavar="W", help=( "Pesos fijos en orden acc jerk omega omega_change collision " "speed_limit endpoint_goal [obstacle con --use_map]." ), )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num_vis_samples", type=int, default=10)
    parser.add_argument("--min_neighbors", type=int, default=5)
    parser.add_argument("--predictor", type=str, default="Predictor", choices=["Predictor", "PredictorVAE"])
    parser.add_argument("--num_modes", type=int, default=20, help="Número de hipótesis de Predictor; debe coincidir con el checkpoint.")
    parser.add_argument("--save_vis", action="store_true", help="Guardar imágenes de visualización")
    parser.add_argument("--max_speed", type=float, default=1.5, help="Velocidad maxima permitida para el ego en m/s")
    parser.add_argument("--kinematic_model", type=str, default="ddr", choices=["ddr", "bicycle"], help="Modelo cinemático del ego: ddr o bicycle")
    parser.add_argument( "--contextual_cost_weights", action="store_true", help="Generar los pesos de costo a partir del contexto de cada muestra." )
    parser.add_argument( "--vis_show_radius", action="store_true", help="Mostrar la circunferencia de alcance del mapa sobre el video ETH-UCY.", )
    parser.add_argument( "--ped_collision_threshold", type=float, default=0.4, help=( "Distancia entre centros para considerar " "colisión peatón-peatón en CR@minJADE." ) )

    # PredictorVAE inference
    parser.add_argument("--vae_num_samples", type=int, default=10, help="Número de muestras z para PredictorVAE en inferencia")
    parser.add_argument("--vae_select_mode", type=str, default="mean_of_k", choices=["first", "best_of_k", "mean_of_k"], help="Selección de muestra para PredictorVAE (default: mean_of_k).")
    parser.add_argument("--vae_vis_mode", type=str, default="both", choices=["final", "multi", "both"], help="VAE: guardar la escena seleccionada, las muestras múltiples, o ambas (10 escenas de cada tipo por defecto).")
    parser.add_argument("--vae_prior", type=str, default="fixed", choices=["fixed", "learned"], help="fixed: z~N(0,I). learned: z~p(z|past) aprendida.")
    parser.add_argument( "--planner_all_samples", action="store_true", help=( "Solo PredictorVAE: el planner considera conjuntamente " "las K muestras futuras del VAE en lugar de seleccionar una." ) )
    
    # Map and obstacle handling
    parser.add_argument("--use_map", action="store_true", help="Usar mapa (segmentos locales)")
    parser.add_argument("--map_root", type=str, default="mapa")
    parser.add_argument("--map_radius", type=float, default=7.0)
    parser.add_argument("--map_max_segments", type=int, default=25)
    parser.add_argument("--map_prefilter_margin", type=float, default=1.0)
    parser.add_argument( "--obstacle_margin", type=float, default=0.35, help="Distancia mínima deseada contra obstáculos del mapa en el planner." )

    parser.add_argument( "--dataset", type=str, default="eth_ucy", choices=["eth_ucy", "thor_magni"], help="Dataset usado para mapear scene_id a nombres de carpetas de mapa." )

    # Interpretation
    parser.add_argument("--save_attn", action="store_true", help="Guardar/usar pesos de atención agente->segmento (solo ego) para visualización.")

    parser.add_argument( "--task", type=str, default="joint", choices=["joint", "prediction", "vanilla"] )
    # Visualization

    parser.add_argument( "--vis_mode", type=str, choices=[ "none", "trajectories", "eth_ucy", "both", ], default="none", help="Tipo de visualizaciones a generar." )

    parser.add_argument( "--vis_catalog", type=str, default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "config", "thesis_samples_candidates.csv"), help="CSV con las muestras seleccionadas." )

    parser.add_argument( "--vis_scene", type=str, choices=[ "eth-hotel", "eth-univ", "ucy-zara01", "ucy-zara02", "ucy-univ", ], default=None, help="Escena que se está evaluando." )

    parser.add_argument( "--vis_scene_root", type=str, default=None, help="Directorio que contiene los recursos originales ETH-UCY." )
    parser.add_argument( "--all_scenes", action="store_true", help=( "Evalúa el checkpoint en los cinco splits ETH/UCY leave-one-out " "y THOR-MAGNI datathor/step1_radius7." ), )

    args = parser.parse_args()
    args.vis_show_radius = args.vis_show_radius or args.use_map

    if args.planning_weights_mode == "fixed":
        expected_weights = len(get_cost_weight_names(args.use_map))
        if args.fixed_cost_weights is None or len(args.fixed_cost_weights) != expected_weights:
            actual_weights = 0 if args.fixed_cost_weights is None else len(args.fixed_cost_weights)
            raise ValueError(
                f"--planning_weights_mode fixed requiere {expected_weights} "
                f"pesos ({'con obstacle' if args.use_map else 'sin obstacle'}); "
                f"recibidos: {actual_weights}."
            )
        if not all(math.isfinite(value) for value in args.fixed_cost_weights):
            raise ValueError("--fixed_cost_weights solo admite valores finitos.")

    if args.task == "vanilla" and args.predictor == "PredictorVAE":
        if args.planner_all_samples:
            raise ValueError(
                "Vanilla optimiza una hipótesis seleccionada; "
                "no admite --planner_all_samples."
            )

    if args.all_scenes:
        checkpoint_manifest = None
        manifest_root = None
        if os.path.isdir(args.model_path):
            manifest_path = os.path.join(
                args.model_path, "all_scenes_manifest.json"
            )
            if not os.path.isfile(manifest_path):
                raise FileNotFoundError(
                    "La carpeta de modelos no contiene "
                    f"all_scenes_manifest.json: {args.model_path}"
                )
            manifest_root = args.model_path
            with open(manifest_path, encoding="utf-8") as manifest_file:
                checkpoint_manifest = json.load(manifest_file)
        elif args.model_path.lower().endswith(".json"):
            with open(args.model_path, encoding="utf-8") as manifest_file:
                checkpoint_manifest = json.load(manifest_file)
            manifest_root = os.path.dirname(os.path.abspath(args.model_path))

        step_root = os.path.abspath(
            os.path.join(os.path.dirname(args.test_set), "..", "..")
        )
        eth_runs = [
            (scene, os.path.join(step_root, scene, "test", "data.npz"), "eth_ucy")
            for scene in [
                "eth-hotel", "eth-univ", "ucy-zara01", "ucy-zara02", "ucy-univ"
            ]
        ]
        thor_runs = []
        if args.task != "prediction":
            thor_test = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "data", "datathor", "step1_radius7", "test", "data.npz",
            )
            thor_runs.append(
                ("thor_magni_step1_radius7", thor_test, "thor_magni")
            )
        runs = eth_runs + thor_runs
        if not runs:
            raise ValueError("No hay escenas disponibles para esta tarea y dataset.")

        def replace_option(command_args, option, value):
            result = list(command_args)
            if option in result:
                index = result.index(option)
                result[index:index + 2] = [option, value]
            else:
                result.extend([option, value])
            return result

        base_name = args.name
        all_tests_name = f"{base_name}_all_scenes"
        all_tests_root = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "testing_log",
            all_tests_name,
        )
        raw_args = [item for item in sys.argv[1:] if item != "--all_scenes"]
        summary_rows = []
        for split_name, test_path, dataset_name in runs:
            if not os.path.isfile(test_path):
                raise FileNotFoundError(
                    f"No existe el test set para {split_name}: {test_path}"
                )
            command_args = replace_option(raw_args, "--test_set", test_path)
            command_args = replace_option(
                command_args, "--dataset", dataset_name
            )
            command_args = replace_option(
                command_args,
                "--name",
                os.path.join(all_tests_name, split_name),
            )
            if checkpoint_manifest is not None:
                checkpoint_entry = checkpoint_manifest.get(
                    "checkpoints", {}
                ).get(split_name)
                if not checkpoint_entry:
                    raise KeyError(
                        f"El manifiesto no tiene checkpoint para {split_name}."
                    )
                checkpoint_path = os.path.abspath(
                    os.path.join(manifest_root, checkpoint_entry)
                )
                if not os.path.isfile(checkpoint_path):
                    raise FileNotFoundError(
                        f"No existe el checkpoint de {split_name}: "
                        f"{checkpoint_path}"
                    )
                command_args = replace_option(
                    command_args, "--model_path", checkpoint_path
                )
            if dataset_name == "eth_ucy":
                command_args = replace_option(
                    command_args, "--vis_scene", split_name
                )
            elif "--vis_scene" in command_args:
                index = command_args.index("--vis_scene")
                del command_args[index:index + 2]
            command = [sys.executable, os.path.abspath(__file__)] + command_args
            logging.info("Evaluando split %s", split_name)
            subprocess.run(
                command,
                check=True,
                cwd=os.path.dirname(os.path.abspath(__file__))
            )

            metrics_path = os.path.join(
                all_tests_root, split_name, "metrics.json"
            )
            if not os.path.isfile(metrics_path):
                raise FileNotFoundError(
                    f"No se generó metrics.json para {split_name}: "
                    f"{metrics_path}"
                )
            with open(metrics_path, encoding="utf-8") as metrics_file:
                payload = json.load(metrics_file)
            summary_rows.append({
                "scene": split_name,
                "dataset": dataset_name,
                "task": payload.get("task", args.task),
                "model": payload.get("model", args.predictor),
                "num_samples": payload.get("num_samples"),
                "metrics": payload.get("metrics", {}),
            })

        if args.task == "vanilla":
            summary_fields = [
                "scene", "dataset", "task", "model", "planning",
                "selection_mode", "num_samples", "num_modes", "minADE",
                "minFDE", "ADE", "FDE", "CR_robot", "Dmin_robot",
                "num_collision_samples",
            ]
        else:
            metric_names = []
            for row in summary_rows:
                for metric_name in row["metrics"]:
                    if metric_name not in (
                        "scene", "dataset", "task", "model", "num_samples"
                    ) and metric_name not in metric_names:
                        metric_names.append(metric_name)
            summary_fields = [
                "scene", "dataset", "task", "model", "num_samples"
            ] + metric_names

        os.makedirs(all_tests_root, exist_ok=True)
        csv_path = os.path.join(all_tests_root, "summary.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as summary_file:
            writer = csv.DictWriter(summary_file, fieldnames=summary_fields)
            writer.writeheader()
            for row in summary_rows:
                if args.task == "vanilla":
                    metrics = row["metrics"]
                    flat_row = {
                        "scene": row["scene"],
                        "dataset": row["dataset"],
                        "task": row["task"],
                        "model": row["model"],
                        "planning": bool(args.use_planning),
                        "selection_mode": (
                            "first" if args.predictor == "PredictorVAE"
                            else "argmax_scores"
                        ),
                        "num_samples": row["num_samples"],
                        "num_modes": metrics.get("num_prediction_modes"),
                        "minADE": metrics.get("ego_minADE"),
                        "minFDE": metrics.get("ego_minFDE"),
                        "ADE": metrics.get("ego_ADE"),
                        "FDE": metrics.get("ego_FDE"),
                        "CR_robot": metrics.get("CR_robot"),
                        "Dmin_robot": metrics.get("Dmin_robot"),
                        "num_collision_samples": metrics.get("num_collision_samples"),
                    }
                else:
                    flat_row = {
                        key: row[key]
                        for key in ("scene", "dataset", "task", "model", "num_samples")
                    }
                    for metric_name, value in row["metrics"].items():
                        flat_row[metric_name] = (
                            json.dumps(value, ensure_ascii=False)
                            if isinstance(value, (list, dict))
                            else value
                        )
                writer.writerow(flat_row)

        markdown_path = os.path.join(all_tests_root, "summary.md")
        with open(markdown_path, "w", encoding="utf-8") as summary_file:
            summary_file.write(f"# Resultados: {all_tests_name}\n\n")
            summary_file.write("| " + " | ".join(summary_fields) + " |\n")
            summary_file.write(
                "| " + " | ".join(["---"] * len(summary_fields)) + " |\n"
            )
            for row in summary_rows:
                if args.task == "vanilla":
                    metrics = row["metrics"]
                    values = {
                        "scene": row["scene"],
                        "dataset": row["dataset"],
                        "task": row["task"],
                        "model": row["model"],
                        "planning": bool(args.use_planning),
                        "selection_mode": (
                            "first" if args.predictor == "PredictorVAE"
                            else "argmax_scores"
                        ),
                        "num_samples": row["num_samples"],
                        "num_modes": metrics.get("num_prediction_modes"),
                        "minADE": metrics.get("ego_minADE"),
                        "minFDE": metrics.get("ego_minFDE"),
                        "ADE": metrics.get("ego_ADE"),
                        "FDE": metrics.get("ego_FDE"),
                        "CR_robot": metrics.get("CR_robot"),
                        "Dmin_robot": metrics.get("Dmin_robot"),
                        "num_collision_samples": metrics.get("num_collision_samples"),
                    }
                else:
                    values = {
                        key: row[key]
                        for key in ("scene", "dataset", "task", "model", "num_samples")
                    }
                    values.update(row["metrics"])
                cells = []
                for field in summary_fields:
                    value = values.get(field)
                    if value is None:
                        cell = "—"
                    elif isinstance(value, (list, dict)):
                        cell = json.dumps(value, ensure_ascii=False)
                    elif isinstance(value, float):
                        cell = f"{value:.4f}"
                    else:
                        cell = str(value)
                    cells.append(cell.replace("|", "\\|"))
                summary_file.write("| " + " | ".join(cells) + " |\n")

        json_path = os.path.join(all_tests_root, "summary.json")
        with open(json_path, "w", encoding="utf-8") as summary_file:
            json.dump(summary_rows, summary_file, indent=2, ensure_ascii=False)

        print(f"Resumen CSV: {csv_path}")
        print(f"Resumen Markdown: {markdown_path}")
        return

    # =========================================================
    # UNIFIED VISUALIZATION CONFIGURATION
    # =========================================================

    if args.task == "vanilla":

        # Compatibilidad con --save_vis
        if args.save_vis and args.vis_mode == "none":
            args.vis_mode = "trajectories"

        save_vanilla_vis = args.vis_mode != "none"

    else:
        save_vanilla_vis = args.save_vis
    if args.planner_all_samples and args.predictor != "PredictorVAE":
        raise ValueError(
            "--planner_all_samples solo tiene sentido con PredictorVAE."
        )
    
    global kinematic_model

    if args.kinematic_model == "ddr":
        kinematic_model = ddr_model
    elif args.kinematic_model == "bicycle":
        kinematic_model = bicycle_model
    else:
        raise ValueError(
            f"Modelo cinemático no soportado: {args.kinematic_model}"
        )

    log_path = f"./testing_log/{args.name}/"
    os.makedirs(log_path, exist_ok=True)
    # Guardar configuración del experimento
    config_path = os.path.join(log_path, "config.json")

    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(
            vars(args),
            f,
            indent=4,
            ensure_ascii=False,
        )
    logging.basicConfig(
        level=logging.INFO,
        format='[%(levelname)s %(asctime)s] %(message)s',
        handlers=[
            logging.FileHandler(f"{log_path}/test.log"),
            logging.StreamHandler()
        ]
    )

    logging.info("=" * 60)
    logging.info(f"Testing: {args.name}")
    logging.info(f"Model: {args.model_path}")
    logging.info(f"Test set: {args.test_set}")
    logging.info(f"Use planning: {args.use_planning}")
    logging.info(f"Planning weights mode: {args.planning_weights_mode}")
    if args.planning_weights_mode == "fixed":
        fixed_names = get_cost_weight_names(args.use_map)
        logging.info(
            "Fixed planning weights: %s",
            ", ".join(
                f"{name}={value:.6g}"
                for name, value in zip(fixed_names, args.fixed_cost_weights)
            ),
        )
    elif args.use_planning:
        logging.info("Planning weights: learned from network outputs (per sample).")
    logging.info(f"Predictor: {args.predictor}")
    logging.info(f"Device: {args.device}")
    if args.predictor == "PredictorVAE":
        logging.info(f"VAE num samples: {args.vae_num_samples}")
        logging.info(f"VAE select mode: {args.vae_select_mode}")
        logging.info(f"VAE vis mode: {args.vae_vis_mode}")
    logging.info("=" * 60)

    if args.predictor == "PredictorVAE":
        logging.info(f"VAE prior: {args.vae_prior}")
        logging.info(f"Use map in model: {args.use_map}")

        model = PredictorVAE(
            12,
            use_map=args.use_map,
            use_prior=(args.vae_prior == "learned"),
            contextual_cost_weights=args.contextual_cost_weights,
            task=args.task,
        ).to(args.device)

    else:
        model = Predictor(
            12,
            num_modes=args.num_modes,
            use_map=args.use_map,
            contextual_cost_weights=args.contextual_cost_weights,
            task=args.task,
        ).to(args.device)

    logging.info("Loading model...")
    state_dict = torch.load(
    args.model_path,
    map_location=args.device,
    weights_only=True
)

    model.load_state_dict(state_dict)
    model.eval()
    logging.info("Model loaded successfully!")

    planner = None
    if args.use_planning:
        logging.info("Setting up planner...")
        # IMPORTANT: usa dt=0.4 para ETH/UCY (tu dataset)
        planner = MotionPlanner(12, args.device, test=True, dt=0.4, safety_distance=0.5, max_speed=args.max_speed, use_map=args.use_map,
                    map_max_segments=args.map_max_segments,
                    obstacle_margin=args.obstacle_margin,
                    kinematic_model=args.kinematic_model,
                    planner_all_samples=args.planner_all_samples,
                    num_prediction_samples=args.vae_num_samples,
                    use_pedestrian_cost=(
                        args.task != "vanilla"
                    ),
                )

        logging.info("Planner ready!")

    logging.info("Loading test data...")
    logging.info("Loading test data...")

    if args.task == "prediction":

        test_set = PredictionData(
            args.test_set
        )

    else:

        test_set = DrivingData(
            args.test_set,
            ego_frame=True,
            use_map=args.use_map,
            map_root=args.map_root,
            map_radius=args.map_radius,
            map_max_segments=args.map_max_segments,
            prefilter_margin=args.map_prefilter_margin,
            dataset=args.dataset,
        )

    test_loader = DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
    )
    vis_rows = []
    vis_indices = set()

    # El catálogo CSV actual corresponde a escenas ETH-UCY.
    # THÖR-MAGNI utiliza la selección automática de muestras.
    if args.vis_mode != "none" and args.dataset == "eth_ucy":

        if args.vis_scene is None:
            inferred_scene = os.path.basename(
                os.path.dirname(os.path.dirname(os.path.abspath(args.test_set)))
            )
            eth_ucy_scenes = {
                "eth-hotel", "eth-univ", "ucy-zara01", "ucy-zara02", "ucy-univ"
            }
            if inferred_scene in eth_ucy_scenes:
                args.vis_scene = inferred_scene
                logging.info("Inferred visualization scene from test set: %s", args.vis_scene)
            else:
                raise ValueError(
                    "No se pudo inferir la escena ETH/UCY desde --test_set. "
                    "Pasa --vis_scene explícitamente."
                )

        # Aquí conservas SIN MODIFICAR el resto del bloque:
        # load_visualization_samples(...)
        # vis_indices = {...}
        # samples_used.csv

        vis_rows = load_visualization_samples(
            catalog_path=args.vis_catalog,
            scene=args.vis_scene,
            test_set_path=args.test_set,
            task=args.task,
            num_vis_samples=args.num_vis_samples,
            min_neighbors=args.min_neighbors,
        )

        vis_indices = {
            row["test_sample_idx"]
            for row in vis_rows
        }

        samples_file = os.path.join(
            log_path,
            "samples_used.csv",
        )

        with open(
            samples_file,
            "w",
            newline="",
            encoding="utf-8",
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=list(vis_rows[0].keys()),
            )

            writer.writeheader()
            writer.writerows(vis_rows)

        logging.info(
            f"Visualization samples: {len(vis_indices)}"
        )
    logging.info(f"Test set: {len(test_set)} samples")
    logging.info(f"Test set: {len(test_set)} samples")

    logging.info("=" * 60)
    logging.info("Starting evaluation...")
    logging.info("=" * 60)

    if args.task == "prediction":

        results = evaluate_prediction_only(
            model=model,
            data_loader=test_loader,
            device=args.device,
            predictor_type=args.predictor,
            num_samples=args.vae_num_samples,
            vae_prior=args.vae_prior,

            save_vis=(
                args.vis_mode != "none"
            ),

            num_vis_samples=args.num_vis_samples,
            collision_threshold=args.ped_collision_threshold,

            vis_indices=vis_indices,
        )

    elif args.task == "vanilla":

        if args.predictor == "PredictorVAE":

            # La agregaremos después de validar Standard
            results = evaluate_vanilla_vae(
                model=model,
                data_loader=test_loader,
                device=args.device,
                use_planning=args.use_planning,
                planner=planner,
                save_vis=save_vanilla_vis,
                num_vis_samples=args.num_vis_samples,
                min_neighbors=args.min_neighbors,
                raw_dataset=test_set,
                vae_prior=args.vae_prior,
                vae_num_samples=args.vae_num_samples,
                vae_select_mode=args.vae_select_mode,
                vae_vis_mode=args.vae_vis_mode,
                vis_indices=(
                    vis_indices
                    if args.vis_mode != "none"
                    and args.dataset == "eth_ucy"
                    else None
                ),
            )

        else:

            results = evaluate_vanilla_standard(
                model=model,
                data_loader=test_loader,
                device=args.device,
                use_planning=args.use_planning,
                planner=planner,
                save_vis=save_vanilla_vis,
                num_vis_samples=args.num_vis_samples,
                min_neighbors=args.min_neighbors,
                raw_dataset=test_set,
                save_attn=args.save_attn,
                vis_indices=(
                    vis_indices
                    if args.vis_mode != "none"
                    else None
                ),
            )

    else:

        if args.predictor == "PredictorVAE":

            results = evaluate_model_vae(
                model=model,
                data_loader=test_loader,
                device=args.device,
                use_planning=args.use_planning,
                planner=planner,
                save_vis=args.save_vis,
                num_vis_samples=args.num_vis_samples,
                min_neighbors=args.min_neighbors,
                raw_dataset=test_set,
                vae_prior=args.vae_prior,
                vae_num_samples=args.vae_num_samples,
                vae_select_mode=args.vae_select_mode,
                vae_vis_mode=args.vae_vis_mode,
                save_attn=args.save_attn,
                planner_all_samples=args.planner_all_samples,
                ped_collision_threshold=args.ped_collision_threshold,
                planning_weights_mode=args.planning_weights_mode,
                fixed_cost_weights=args.fixed_cost_weights,
            )

        else:

            results = evaluate_model_standard(
                model=model,
                data_loader=test_loader,
                device=args.device,
                use_planning=args.use_planning,
                planner=planner,
                save_vis=args.save_vis,
                num_vis_samples=args.num_vis_samples,
                min_neighbors=args.min_neighbors,
                raw_dataset=test_set,
                save_attn=args.save_attn,
                ped_collision_threshold=args.ped_collision_threshold,
                planning_weights_mode=args.planning_weights_mode,
                fixed_cost_weights=args.fixed_cost_weights,
            )

    logging.info("=" * 60)
    logging.info("RESULTS")
    logging.info("=" * 60)

    if args.task == "prediction":

        K = results["num_modes"]

        logging.info("Prediction-only:")
        logging.info(
            f"  Test samples: "
            f"{results['num_samples']}"
        )

        logging.info(
            f"  Agents evaluated: "
            f"{results['num_agents']}"
        )

        if args.predictor == "Predictor":
            logging.info(
                f"  Selected ADE: "
                f"{results['ADE']:.4f} m"
            )

            logging.info(
                f"  Selected FDE: "
                f"{results['FDE']:.4f} m"
            )

        logging.info(
            f"  minADE@{K}: "
            f"{results['minADE']:.4f} m"
        )

        logging.info(
            f"  minFDE@{K}: "
            f"{results['minFDE']:.4f} m"
        )

        logging.info(
            f"  JADE@{K}: "
            f"{results['JADE']:.4f} m"
        )

        logging.info(
            f"  JFDE@{K}: "
            f"{results['JFDE']:.4f} m"
        )

        logging.info(
            f"  CR@minJADE: "
            f"{results['CR_JADE']:.4f} "
            f"({100.0 * results['CR_JADE']:.2f}%)"
        )
        logging.info(
            f"  CR_mean: {results['CR_mean']:.4f} "
            f"({100.0 * results['CR_mean']:.2f}%)"
        )

        logging.info("=" * 60)

    elif args.task == "vanilla":

        logging.info("Vanilla ego planning:")
        logging.info(
            f"  ADE: "
            f"{results['ego_ADE']:.4f} m"
        )
        logging.info(
            f"  FDE: "
            f"{results['ego_FDE']:.4f} m"
        )

        K = results["num_prediction_modes"]

        logging.info("")
        logging.info(
            f"Multimodal ego metrics @ {K}:"
        )

        logging.info(
            f"  minADE@{K}: "
            f"{results['ego_minADE']:.4f} m"
        )

        logging.info(
            f"  minFDE@{K}: "
            f"{results['ego_minFDE']:.4f} m"
        )
        logging.info(f"  CR_robot (<0.4 m): {results['CR_robot']}")
        logging.info(f"  Dmin_robot: {results['Dmin_robot']} m")
        logging.info(
            f"  Social samples evaluated: "
            f"{results['num_social_samples_evaluated']} "
            f"(collisions: {results['num_collision_samples']})"
        )

        logging.info("")
        logging.info("Statistics:")
        logging.info(
            f"  Total samples: "
            f"{results['num_samples']}"
        )

        logging.info("=" * 60)
        logging.info(
            "Efficiency / Comfort / Safety:"
        )

        logging.info(
            f"  Acceleration: "
            f"{results['acceleration']:.4f}"
        )

        logging.info(
            f"  Jerk: "
            f"{results['jerk']:.4f}"
        )

        logging.info(
            f"  Angular velocity: "
            f"{results['omega']:.4f} rad/s"
        )

        logging.info(
            f"  Angular velocity change: "
            f"{results['omega_change']:.4f} rad/s²"
        )

        logging.info("Safety metrics:")

        logging.info(
            "  Ego <-> Pedestrian GT:"
        )

        logging.info(
            f"    Mean minimum distance: "
            f"{results['ego_ped_mean_min_distance']:.4f} m"
        )

        logging.info(
            f"    Safety violation: "
            f"{results['ego_ped_safety_violation']:.4f} m"
        )

        logging.info(
            f"    Timestep collision rate: "
            f"{results['ego_ped_timestep_collision_rate']:.4f}"
        )

        logging.info(
            f"    Trajectory collision rate: "
            f"{results['ego_ped_trajectory_collision_rate']:.4f}"
        )

        logging.info(
            "  Ego <-> Obstacle:"
        )

        logging.info(
            f"    Timestep collision rate: "
            f"{results['ego_obstacle_timestep_collision_rate']:.4f}"
        )

        logging.info(
            f"    Trajectory collision rate: "
            f"{results['ego_obstacle_trajectory_collision_rate']:.4f}"
        )

        if (
            args.use_planning
            and results.get(
                "cost_weights",
                None,
            ) is not None
        ):
            logging.info("=" * 60)
            logging.info(
                "FINAL COST WEIGHTS"
            )

            weight_names = get_cost_weight_names(
                args.use_map
            )

            for name, value in zip(
                weight_names,
                results["cost_weights"],
            ):
                if name == "collision":
                    logging.info(
                        f"  {name:15s}: "
                        f"{value:.6f} "
                        f"(unused in Vanilla)"
                    )
                else:
                    logging.info(
                        f"  {name:15s}: "
                        f"{value:.6f}"
                    )

            logging.info("=" * 60)

    else:

        logging.info("Ego Agent:")
        logging.info(f"  ADE: {results['ego_ADE']:.4f} m")
        logging.info(f"  FDE: {results['ego_FDE']:.4f} m")

        logging.info("Neighbor Agents:")

        logging.info(
            f"  Selected ADE: "
            f"{results['neighbor_ADE']:.4f} m"
        )

        logging.info(
            f"  Selected FDE: "
            f"{results['neighbor_FDE']:.4f} m"
        )

        logging.info("")

        K = results["num_prediction_modes"]

        logging.info(
            f"Multimodal prediction metrics @ {K}:"
        )

        logging.info(
            f"  minADE@{K}: "
            f"{results['neighbor_minADE']:.4f} m"
        )

        logging.info(
            f"  minFDE@{K}: "
            f"{results['neighbor_minFDE']:.4f} m"
        )

        logging.info(
            f"  JADE@{K}: "
            f"{results['neighbor_JADE']:.4f} m"
        )

        logging.info(
            f"  JFDE@{K}: "
            f"{results['neighbor_JFDE']:.4f} m"
        )

        logging.info(
            f"  CR@minJADE: "
            f"{results['neighbor_CR_JADE']:.4f}"
        )
        logging.info(
            f"  Neighbor CR_mean: {results['neighbor_CR_mean']:.4f}"
        )

        logging.info("Statistics:")
        logging.info(
            f"  Total samples: "
            f"{results['num_samples']}"
        )

        logging.info(
            f"  Neighbors evaluated: "
            f"{results['num_neighbors_evaluated']}"
        )

        logging.info("=" * 60)
        logging.info("Efficiency / Comfort / Safety:")

        logging.info(
            f"  Acceleration: "
            f"{results['acceleration']:.4f}"
        )

        logging.info(
            f"  Jerk: "
            f"{results['jerk']:.4f}"
        )

        logging.info(
            f"  Angular velocity: "
            f"{results['omega']:.4f} rad/s"
        )

        logging.info(
            f"  Angular velocity change: "
            f"{results['omega_change']:.4f} rad/s²"
        )

        logging.info("Safety metrics:")

        logging.info("  Ego <-> Pedestrian:")

        logging.info(
            f"    Mean minimum distance: "
            f"{results['ego_ped_mean_min_distance']:.4f} m"
        )

        logging.info(
            f"    Safety violation: "
            f"{results['ego_ped_safety_violation']:.4f} m"
        )

        logging.info(
            f"    Timestep collision rate: "
            f"{results['ego_ped_timestep_collision_rate']:.4f}"
        )

        logging.info(
            f"    Trajectory collision rate: "
            f"{results['ego_ped_trajectory_collision_rate']:.4f}"
        )

        logging.info("  Ego <-> Obstacle:")

        logging.info(
            f"    Timestep collision rate: "
            f"{results['ego_obstacle_timestep_collision_rate']:.4f}"
        )

        logging.info(
            f"    Trajectory collision rate: "
            f"{results['ego_obstacle_trajectory_collision_rate']:.4f}"
        )

        logging.info("  Pedestrian <-> Obstacle:")

        logging.info(
            f"    Timestep collision rate: "
            f"{results['ped_obstacle_timestep_collision_rate']:.4f}"
        )

        logging.info(
            f"    Trajectory collision rate: "
            f"{results['ped_obstacle_trajectory_collision_rate']:.4f}"
        )

        if (
            args.use_planning
            and results.get("cost_weights", None) is not None
        ):
            logging.info("=" * 60)
            logging.info("FINAL COST WEIGHTS")

            logging.info(
                f"Contextual cost weights: "
                f"{args.contextual_cost_weights}"
            )

            weight_names = get_cost_weight_names(
                args.use_map
            )

            for name, value in zip(
                weight_names,
                results["cost_weights"]
            ):
                logging.info(
                    f"  {name:15s}: "
                    f"{value:.6f}"
                )

            logging.info("=" * 60)

        elif args.use_planning:
            logging.warning(
                "No cost_weights found in results."
            )

    results_file = f"{log_path}/results.txt"

    with open(results_file, "w") as f:

        f.write(f"Model: {args.model_path}\n")
        f.write(f"Test set: {args.test_set}\n")
        f.write(f"Task: {args.task}\n")
        f.write(f"Predictor: {args.predictor}\n")

        # =====================================================
        # PREDICTION ONLY
        # =====================================================
        if args.task == "prediction":

            K = results["num_modes"]

            f.write("\n")
            f.write("Prediction-only results\n")
            f.write("=" * 40 + "\n")

            if args.predictor == "PredictorVAE":
                f.write(f"VAE prior: {args.vae_prior}\n")
                f.write(f"VAE num samples: {K}\n")

            f.write(
                f"Test samples: "
                f"{results['num_samples']}\n"
            )

            f.write(
                f"Agents evaluated: "
                f"{results['num_agents']}\n"
            )

            if args.predictor == "Predictor":

                f.write(
                    f"Selected ADE: "
                    f"{results['ADE']:.4f} m\n"
                )

                f.write(
                    f"Selected FDE: "
                    f"{results['FDE']:.4f} m\n"
                )

            f.write(
                f"minADE@{K}: "
                f"{results['minADE']:.4f} m\n"
            )

            f.write(
                f"minFDE@{K}: "
                f"{results['minFDE']:.4f} m\n"
            )

            f.write(
                f"JADE@{K}: "
                f"{results['JADE']:.4f} m\n"
            )

            f.write(
                f"JFDE@{K}: "
                f"{results['JFDE']:.4f} m\n"
            )

            f.write(
                f"CR@minJADE: "
                f"{results['CR_JADE']:.4f} "
                f"({100.0 * results['CR_JADE']:.2f}%)\n"
            )
            f.write(
                f"CR_mean: {results['CR_mean']:.4f} "
                f"({100.0 * results['CR_mean']:.2f}%)\n"
            )

            f.write(
                f"Collision threshold: "
                f"{args.ped_collision_threshold:.3f} m\n"
            )

            f.write(
                f"Joint scenes evaluated: "
                f"{results['num_joint_scenes']}\n"
            )

            f.write(
                f"Collision scenes evaluated: "
                f"{results['num_collision_scenes']}\n"
            )

        
        elif args.task == "vanilla":

            f.write(
                f"Use planning: "
                f"{args.use_planning}\n"
            )

            f.write(
                f"Dataset: "
                f"{args.dataset}\n"
            )

            f.write(
                f"Use map: "
                f"{args.use_map}\n"
            )

            f.write(
                f"Map root: "
                f"{args.map_root}\n"
            )

            if args.predictor == "PredictorVAE":
                f.write(
                    f"VAE prior: "
                    f"{args.vae_prior}\n"
                )

                f.write(
                    f"VAE num samples: "
                    f"{args.vae_num_samples}\n"
                )

                f.write(
                    f"VAE select mode: "
                    f"{args.vae_select_mode}\n"
                )

            K = results[
                "num_prediction_modes"
            ]

            f.write("\n")
            f.write(
                "Vanilla ego planning results\n"
            )
            f.write(
                "=" * 40 + "\n"
            )

            f.write(
                f"Ego ADE: "
                f"{results['ego_ADE']:.4f} m\n"
            )

            f.write(
                f"Ego FDE: "
                f"{results['ego_FDE']:.4f} m\n"
            )

            f.write(
                f"minADE@{K}: "
                f"{results['ego_minADE']:.4f} m\n"
            )

            f.write(
                f"minFDE@{K}: "
                f"{results['ego_minFDE']:.4f} m\n"
            )
            f.write(f"CR_robot (<0.4 m): {results['CR_robot']}\n")
            f.write(f"Dmin_robot: {results['Dmin_robot']} m\n")
            f.write(
                f"Social samples evaluated: "
                f"{results['num_social_samples_evaluated']}\n"
            )
            f.write(
                f"Collision samples: "
                f"{results['num_collision_samples']}\n"
            )

            f.write(
                f"Total samples: "
                f"{results['num_samples']}\n"
            )

            f.write("\n")
            f.write(
                f"Acceleration: "
                f"{results['acceleration']:.4f}\n"
            )

            f.write(
                f"Jerk: "
                f"{results['jerk']:.4f}\n"
            )

            f.write(
                f"Angular velocity: "
                f"{results['omega']:.4f} rad/s\n"
            )

            f.write(
                f"Angular velocity change: "
                f"{results['omega_change']:.4f} rad/s²\n"
            )

            f.write(
                "\nSafety metrics:\n"
            )

            f.write(
                "Ego <-> Pedestrian GT:\n"
            )

            f.write(
                f"  Mean minimum distance: "
                f"{results['ego_ped_mean_min_distance']:.4f} m\n"
            )

            f.write(
                f"  Safety violation: "
                f"{results['ego_ped_safety_violation']:.4f} m\n"
            )

            f.write(
                f"  Timestep collision rate: "
                f"{results['ego_ped_timestep_collision_rate']:.4f}\n"
            )

            f.write(
                f"  Trajectory collision rate: "
                f"{results['ego_ped_trajectory_collision_rate']:.4f}\n"
            )

            f.write(
                "Ego <-> Obstacle:\n"
            )

            f.write(
                f"  Timestep collision rate: "
                f"{results['ego_obstacle_timestep_collision_rate']:.4f}\n"
            )

            f.write(
                f"  Trajectory collision rate: "
                f"{results['ego_obstacle_trajectory_collision_rate']:.4f}\n"
            )

            if results.get(
                "cost_weights",
                None,
            ) is not None:

                f.write("\nCost weights:\n")

                weight_names = (
                    get_cost_weight_names(
                        args.use_map
                    )
                )

                for name, value in zip(
                    weight_names,
                    results["cost_weights"],
                ):
                    if name == "collision":
                        f.write(
                            f"{name}: "
                            f"{value:.6f} "
                            f"(unused in Vanilla)\n"
                        )
                    else:
                        f.write(
                            f"{name}: "
                            f"{value:.6f}\n"
                        )

        # =====================================================
        # JOINT
        # =====================================================
        else:

            f.write(f"Use planning: {args.use_planning}\n")
            f.write(f"Dataset: {args.dataset}\n")
            f.write(f"Use map: {args.use_map}\n")
            f.write(f"Map root: {args.map_root}\n")

            if args.predictor == "PredictorVAE":
                f.write(f"VAE prior: {args.vae_prior}\n")
                f.write(
                    f"VAE num samples: "
                    f"{args.vae_num_samples}\n"
                )
                f.write(
                    f"VAE select mode: "
                    f"{args.vae_select_mode}\n"
                )
                f.write(
                    f"VAE vis mode: "
                    f"{args.vae_vis_mode}\n"
                )

            f.write("\n")

            f.write(
                f"Ego ADE: "
                f"{results['ego_ADE']:.4f} m\n"
            )

            f.write(
                f"Ego FDE: "
                f"{results['ego_FDE']:.4f} m\n"
            )

            f.write(
                f"Neighbor ADE: "
                f"{results['neighbor_ADE']:.4f} m\n"
            )

            f.write(
                f"Neighbor FDE: "
                f"{results['neighbor_FDE']:.4f} m\n"
            )

            K = results["num_prediction_modes"]

            f.write("\n")
            f.write(
                f"Multimodal prediction metrics @ {K}\n"
            )

            f.write(
                f"minADE@{K}: "
                f"{results['neighbor_minADE']:.4f} m\n"
            )

            f.write(
                f"minFDE@{K}: "
                f"{results['neighbor_minFDE']:.4f} m\n"
            )

            f.write(
                f"JADE@{K}: "
                f"{results['neighbor_JADE']:.4f} m\n"
            )

            f.write(
                f"JFDE@{K}: "
                f"{results['neighbor_JFDE']:.4f} m\n"
            )

            f.write(
                f"CR@minJADE: "
                f"{results['neighbor_CR_JADE']:.6f}\n"
            )
            f.write(
                f"Neighbor CR_mean: "
                f"{results['neighbor_CR_mean']:.6f}\n"
            )

            f.write(
                f"Pedestrian collision threshold: "
                f"{args.ped_collision_threshold:.3f} m\n"
            )

            f.write(
                f"Total samples: "
                f"{results['num_samples']}\n"
            )

            f.write(
                f"Neighbors evaluated: "
                f"{results['num_neighbors_evaluated']}\n"
            )

            f.write("\n")

            f.write(
                f"Acceleration: "
                f"{results['acceleration']:.4f}\n"
            )

            f.write(
                f"Jerk: "
                f"{results['jerk']:.4f}\n"
            )

            f.write(
                f"Angular velocity: "
                f"{results['omega']:.4f} rad/s\n"
            )

            f.write(
                f"Angular velocity change: "
                f"{results['omega_change']:.4f} rad/s²\n"
            )

            f.write("\nSafety metrics:\n")

            f.write("Ego <-> Pedestrian:\n")

            f.write(
                f"  Mean minimum distance: "
                f"{results['ego_ped_mean_min_distance']:.4f} m\n"
            )

            f.write(
                f"  Safety violation: "
                f"{results['ego_ped_safety_violation']:.4f} m\n"
            )

            f.write(
                f"  Timestep collision rate: "
                f"{results['ego_ped_timestep_collision_rate']:.4f}\n"
            )

            f.write(
                f"  Trajectory collision rate: "
                f"{results['ego_ped_trajectory_collision_rate']:.4f}\n"
            )

            f.write("Ego <-> Obstacle:\n")

            f.write(
                f"  Timestep collision rate: "
                f"{results['ego_obstacle_timestep_collision_rate']:.4f}\n"
            )

            f.write(
                f"  Trajectory collision rate: "
                f"{results['ego_obstacle_trajectory_collision_rate']:.4f}\n"
            )

            f.write("Pedestrian <-> Obstacle:\n")

            f.write(
                f"  Timestep collision rate: "
                f"{results['ped_obstacle_timestep_collision_rate']:.4f}\n"
            )

            f.write(
                f"  Trajectory collision rate: "
                f"{results['ped_obstacle_trajectory_collision_rate']:.4f}\n"
            )

            f.write(
                f"Contextual cost weights: "
                f"{args.contextual_cost_weights}\n"
            )

            if results.get("cost_weights", None) is not None:

                f.write("\nCost weights:\n")

                weight_names = get_cost_weight_names(
                    args.use_map
                )

                for name, value in zip(
                    weight_names,
                    results["cost_weights"]
                ):
                    f.write(
                        f"{name}: {value:.6f}\n"
                    )

    logging.info(f"Results saved to: {results_file}")

    # Persist machine-readable metrics without embedding visualization
    # payloads (which contain NumPy arrays and can be very large).
    metrics_path = os.path.join(log_path, "metrics.json")
    metrics_payload = {
        "task": args.task,
        "model": args.predictor,
        "vae_prior": args.vae_prior if args.predictor == "PredictorVAE" else None,
        "num_hypotheses": results.get("num_prediction_modes", results.get("num_modes")),
        "use_planning": bool(args.use_planning),
        "use_map": bool(args.use_map),
        "kinematic_model": args.kinematic_model,
        "num_samples": results.get("num_samples"),
        "safety_thresholds": {
            "pedestrian_collision_m": args.ped_collision_threshold,
            "robot_pedestrian_collision_m": 0.4 if args.task == "vanilla" else None,
            "obstacle_margin_m": args.obstacle_margin if args.use_map else None,
        },
        "metric_aggregation": {
            "Dmin_robot": "mean of each evaluable sample's minimum distance over valid pedestrians and future steps"
            if args.task == "vanilla" else None,
        },
        "metrics": {},
    }
    for key, value in results.items():
        if key in ("vis_samples", "predictor_type"):
            continue
        if isinstance(value, (int, float, np.number)):
            numeric_value = float(value)
            metrics_payload["metrics"][key] = (
                numeric_value if np.isfinite(numeric_value) else None
            )
        elif value is None:
            metrics_payload["metrics"][key] = None
        elif key == "cost_weights" and isinstance(value, (list, tuple)):
            metrics_payload["metrics"][key] = [float(item) for item in value]

    if args.task == "vanilla" and not args.use_map:
        metrics_payload["metrics"]["ego_obstacle_timestep_collision_rate"] = None
        metrics_payload["metrics"]["ego_obstacle_trajectory_collision_rate"] = None

    with open(metrics_path, "w", encoding="utf-8") as metrics_file:
        json.dump(metrics_payload, metrics_file, indent=2, ensure_ascii=False)

    if args.task == "vanilla":
        scene_name = args.vis_scene or os.path.basename(
            os.path.dirname(os.path.dirname(os.path.abspath(args.test_set)))
        )
        vanilla_csv_path = os.path.join(log_path, "vanilla_metrics.csv")
        vanilla_fields = [
            "scene", "dataset", "task", "model", "planning",
            "selection_mode", "num_samples", "num_modes", "minADE",
            "minFDE", "ADE", "FDE", "CR_robot", "Dmin_robot",
            "num_collision_samples",
        ]
        with open(vanilla_csv_path, "w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=vanilla_fields)
            writer.writeheader()
            writer.writerow({
                "scene": scene_name,
                "dataset": args.dataset,
                "task": args.task,
                "model": args.predictor,
                "planning": bool(args.use_planning),
                "selection_mode": (
                    args.vae_select_mode
                    if args.predictor == "PredictorVAE"
                    else "argmax_scores"
                ),
                "num_samples": results.get("num_samples"),
                "num_modes": results.get("num_prediction_modes"),
                "minADE": results.get("ego_minADE"),
                "minFDE": results.get("ego_minFDE"),
                "ADE": results.get("ego_ADE"),
                "FDE": results.get("ego_FDE"),
                "CR_robot": results.get("CR_robot"),
                "Dmin_robot": results.get("Dmin_robot"),
                "num_collision_samples": results.get("num_collision_samples"),
            })
        logging.info("Vanilla CSV saved to: %s", vanilla_csv_path)

    # =========================================================
    # AUTOMATIC VISUALIZATIONS
    # =========================================================

    if args.task == "prediction" and args.vis_mode != "none":

        vis_samples = results.get("vis_samples", [])

        if not vis_samples:

            logging.warning(
                "No se encontraron muestras para visualizar."
            )

        else:

            vis_root = os.path.join(
                log_path,
                "visualizations",
            )

            # -----------------------------------------
            # Trayectorias normales
            # -----------------------------------------

            if args.vis_mode in ("trajectories", "both"):

                trajectories_dir = os.path.join(
                    vis_root,
                    "trajectories",
                )

                save_visualizations_from_samples(
                    samples_data=vis_samples,
                    save_path=trajectories_dir,
                    predictor_type=results["predictor_type"],
                    map_root=args.map_root,
                    map_radius=args.map_radius,
                    dataset=args.dataset,
                )

                logging.info(
                    f"Trayectorias guardadas: {trajectories_dir}"
                )

            # -----------------------------------------
            # Visualizaciones sobre video ETH-UCY
            # -----------------------------------------

            if args.vis_mode in ("eth_ucy", "both"):

                video_dir = os.path.join(
                    vis_root,
                    "eth_ucy",
                )

                saved = save_prediction_video_visualizations(
                    vis_samples=vis_samples,
                    vis_rows=vis_rows,
                    test_set_path=args.test_set,
                    scene=args.vis_scene,
                    save_dir=video_dir,
                    predictor_type=args.predictor,
                    scene_root=args.vis_scene_root,
                )

                logging.info(
                    f"Visualizaciones ETH-UCY guardadas: {saved}"
                )

                logging.info(
                    f"Directorio: {video_dir}"
                )

    # =========================================================
    # VANILLA / JOINT VISUALIZATIONS
    # =========================================================

    elif (
        args.task in ("vanilla", "joint")
        and (
            args.save_vis
            or args.vis_mode != "none"
        )
    ):

        vis_samples = results.get(
            "vis_samples",
            [],
        )

        if not vis_samples:

            logging.warning(
                "No visualization samples available."
            )

        else:

            # =====================================
            # Standard trajectory visualizations
            # =====================================

            trajectories_dir = os.path.join(
                log_path,
                "visualizations",
                "trajectories",
            )

            os.makedirs(
                trajectories_dir,
                exist_ok=True,
            )

            save_visualizations_from_samples(
                samples_data=vis_samples,
                save_path=trajectories_dir,
                predictor_type=results["predictor_type"],
                map_root=args.map_root,
                map_radius=args.map_radius,
                dataset=args.dataset,
            )

            logging.info(
                f"Visualizations saved: {trajectories_dir}"
            )
            # =========================================================
            # VANILLA ETH-UCY VIDEO VISUALIZATIONS
            # =========================================================

            if (
                args.task == "vanilla"
                and args.dataset == "eth_ucy"
                and args.vis_mode in ("eth_ucy", "both")
            ):

                video_dir = os.path.join(
                    log_path,
                    "visualizations",
                    "eth_ucy",
                )

                saved = save_vanilla_video_visualizations(
                    vis_samples=vis_samples,
                    test_set_path=args.test_set,
                    scene=args.vis_scene,
                    save_dir=video_dir,
                    scene_root=args.vis_scene_root,
                    show_radius=args.vis_show_radius,
                    map_radius=args.map_radius,
                )

                logging.info(
                    f"Vanilla video visualizations saved: {saved}"
                )

                logging.info(
                    f"Directory: {video_dir}"
                )
            # =========================================================
            # JOINT - ETH/UCY VIDEO VISUALIZATIONS
            # =========================================================

            if (
                args.task == "joint"
                and args.dataset == "eth_ucy"
                and args.vis_mode in ("eth_ucy", "both")
            ):

                
            

                video_dir = os.path.join(
                    log_path,
                    "visualizations",
                    "eth_ucy",
                )

                os.makedirs(video_dir, exist_ok=True)

                # Mismas muestras seleccionadas mediante el CSV
                sample_indices = sorted({
                    int(row["test_sample_idx"])
                    for row in vis_rows
                })

                if not sample_indices:
                    raise ValueError(
                        "No hay muestras del CSV para visualizar en Joint."
                    )

                video_script = os.path.join(
                    os.path.dirname(os.path.abspath(__file__)),
                    "utils",
                    "test_utils",
                    "plot_eth_ucy_video.py",
                )

                output_path = os.path.join(
                    video_dir,
                    "joint.pdf",
                )

                cmd = [
                    sys.executable,
                    "-m",
                    "utils.test_utils.plot_eth_ucy_video",

                    "--task", "joint",
                    "--predictor", args.predictor,

                    "--model_path", args.model_path,
                    "--test_set", args.test_set,

                    "--scene", args.vis_scene,

                    "--kinematic_model", args.kinematic_model,

                    "--map_root", args.map_root,
                    "--map_radius", str(args.map_radius),
                    "--map_max_segments", str(args.map_max_segments),

                    "--obstacle_margin", str(args.obstacle_margin),

                    "--device", args.device,

                    "--output", output_path,

                    "--sample_indices",
                    *[str(idx) for idx in sample_indices],
                ]

                if args.use_planning:
                    cmd.append("--use_planning")

                if args.use_map:
                    cmd.extend([
                        "--use_map",
                        "--show_map_segments",
                    ])

                if args.contextual_cost_weights:
                    cmd.append("--contextual_cost_weights")

                if args.vis_show_radius:
                    cmd.append("--show_radius")

                if args.vis_scene_root:
                    cmd.extend([
                        "--scene_root",
                        args.vis_scene_root,
                    ])

                logging.info(
                    f"Generating {len(sample_indices)} Joint ETH-UCY visualizations"
                )

                subprocess.run(
                    cmd,
                    check=True,
                    cwd=os.path.dirname(os.path.abspath(__file__))
                )

                logging.info(
                    f"Joint ETH-UCY visualizations saved: {video_dir}"
                )

if __name__ == "__main__":
    main()
