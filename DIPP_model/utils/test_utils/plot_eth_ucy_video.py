import os
import sys
import argparse
# ============================================================
# PROJECT ROOT
# ============================================================

SCRIPT_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

PROJECT_ROOT = os.path.abspath(
    os.path.join(SCRIPT_DIR, "..", "..")
)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# ============================================================
# Ahora sí imports del proyecto
# ============================================================

import utils.train_utils as train_utils_module

print(
    "[DEBUG] train_utils usado:",
    train_utils_module.__file__
)

from utils.train_utils import *

import cv2

import numpy as np

import torch

import matplotlib.pyplot as plt

from model.predictor import Predictor

from model.predictorvae import PredictorVAE
from model.planner import MotionPlanner

from utils.train_utils import (

    DrivingData,

    PredictionData,

    ddr_model,

    bicycle_model,

    estimate_heading_from_ego_history,

)

# ============================================================

# ETH / UCY

# ============================================================

SCENE_NAMES = [

    "eth-hotel",

    "eth-univ",

    "ucy-zara01",

    "ucy-zara02",

    "ucy-univ",

]
SCENE_CONFIG = {

    "eth-hotel": {
        "scene_id": 0,
        "video_offset": -1,
    },

    "eth-univ": {
        "scene_id": 1,
        "video_offset": -1,
    },

    "ucy-zara01": {
        "scene_id": 2,
        "video_offset": -1,
    },

    "ucy-zara02": {
        "scene_id": 3,
        "video_offset": -1,
    },

    "ucy-univ": {
        "scene_id": 4,
        "video_offset": -1,
    },
}
# ============================================================

# HOMOGRAPHY

# ============================================================

def load_homography(path):

    H = np.loadtxt(path, dtype=np.float64)

    if H.shape != (3, 3):

        raise ValueError(

            f"H debe ser 3x3. Shape encontrado: {H.shape}"

        )

    return H

def load_scene_homography(scene_root, video_info):
    """
    Obtiene una homografía WORLD -> PIXEL.

    Prioridad:
    1) H_world_to_pixel_fitted.txt
    2) H.txt, probando automáticamente:
       - H directa / H inversa
       - pixel normal / pixel swapped
    """

    # =====================================================
    # 1. Homografía fitted
    # =====================================================

    fitted_path = os.path.join(
        scene_root,
        "H_world_to_pixel_fitted.txt"
    )

    if os.path.isfile(fitted_path):

        print(
            "[H] Usando homografía fitted WORLD -> PIXEL:",
            fitted_path
        )

        return load_homography(fitted_path)

    # =====================================================
    # 2. H.txt
    # =====================================================

    h_path = os.path.join(
        scene_root,
        "H.txt"
    )

    if not os.path.isfile(h_path):

        raise FileNotFoundError(
            f"No existe H.txt ni "
            f"H_world_to_pixel_fitted.txt en {scene_root}"
        )

    H_raw = load_homography(
        h_path
    )

    H_inv = np.linalg.inv(
        H_raw
    )

    # =====================================================
    # Correspondencias WORLD / PIXEL
    # =====================================================

    world_csv = os.path.join(
        scene_root,
        "mundo",
        "mun_pos.csv"
    )

    pixel_csv = os.path.join(
        scene_root,
        "pixel_pos.csv"
    )

    if not (
        os.path.isfile(world_csv)
        and os.path.isfile(pixel_csv)
    ):

        raise RuntimeError(
            "No puedo determinar automáticamente "
            "la homografía porque faltan "
            "mundo/mun_pos.csv o pixel_pos.csv."
        )

    world = np.loadtxt(
        world_csv,
        delimiter=","
    )

    pixel = np.loadtxt(
        pixel_csv,
        delimiter=","
    )

    # =====================================================
    # Match por frame + pedestrian ID
    # =====================================================

    world_dict = {
        (int(row[0]), int(row[1])): row[2:4]
        for row in world
    }

    pairs_world = []
    pairs_pixel = []

    for row in pixel:

        key = (
            int(row[0]),
            int(row[1])
        )

        if key not in world_dict:
            continue

        pairs_world.append(
            world_dict[key]
        )

        pairs_pixel.append(
            row[2:4]
        )

    # IMPORTANTE:
    # esto va FUERA del for
    world_xy = np.asarray(
        pairs_world,
        dtype=np.float64
    )

    pixel_raw = np.asarray(
        pairs_pixel,
        dtype=np.float64
    )

    if len(world_xy) < 4:

        raise RuntimeError(
            "No hay suficientes correspondencias "
            "world/pixel para determinar la homografía."
        )

    # =====================================================
    # Convenciones de pixel_pos.csv
    # =====================================================

    W = video_info["width"]
    H_img = video_info["height"]

    if np.max(
        np.abs(pixel_raw)
    ) <= 2.0:

        # ---------------------------------------------
        # NORMAL
        #
        # x_norm -> width
        # y_norm -> height
        # ---------------------------------------------

        pixel_normal = (
            pixel_raw.copy()
        )

        pixel_normal[:, 0] *= W
        pixel_normal[:, 1] *= H_img

        # ---------------------------------------------
        # SWAPPED
        #
        # x_norm -> eje vertical
        # y_norm -> eje horizontal
        # ---------------------------------------------

        pixel_swapped = (
            np.empty_like(pixel_raw)
        )

        pixel_swapped[:, 0] = (
            pixel_raw[:, 1]
            * H_img
        )

        pixel_swapped[:, 1] = (
            pixel_raw[:, 0]
            * W
        )

    else:

        pixel_normal = (
            pixel_raw.copy()
        )

        pixel_swapped = (
            pixel_raw[:, [1, 0]]
            .copy()
        )

    # =====================================================
    # Reducir puntos si hay demasiados
    # =====================================================

    if len(world_xy) > 1000:

        ids = np.linspace(
            0,
            len(world_xy) - 1,
            1000
        ).astype(int)

        world_xy = world_xy[ids]

        pixel_normal = (
            pixel_normal[ids]
        )

        pixel_swapped = (
            pixel_swapped[ids]
        )

    # =====================================================
    # Proyecciones
    # =====================================================

    pred_direct = apply_homography(
        world_xy,
        H_raw
    )

    pred_inverse = apply_homography(
        world_xy,
        H_inv
    )

    # =====================================================
    # Cuatro hipótesis
    # =====================================================

    err_H_normal = float(
        np.linalg.norm(
            pred_direct
            - pixel_normal,
            axis=1
        ).mean()
    )

    err_Hinv_normal = float(
        np.linalg.norm(
            pred_inverse
            - pixel_normal,
            axis=1
        ).mean()
    )

    err_H_swapped = float(
        np.linalg.norm(
            pred_direct
            - pixel_swapped,
            axis=1
        ).mean()
    )

    err_Hinv_swapped = float(
        np.linalg.norm(
            pred_inverse
            - pixel_swapped,
            axis=1
        ).mean()
    )

    # =====================================================
    # Debug
    # =====================================================

    print("\n========================================")
    print("HOMOGRAPHY AUTO CHECK")
    print("========================================")

    print(
        f"H       + normal  : "
        f"{err_H_normal:.4f} px"
    )

    print(
        f"H^-1    + normal  : "
        f"{err_Hinv_normal:.4f} px"
    )

    print(
        f"H       + swapped : "
        f"{err_H_swapped:.4f} px"
    )

    print(
        f"H^-1    + swapped : "
        f"{err_Hinv_swapped:.4f} px"
    )

    # =====================================================
    # Elegir solamente la DIRECCIÓN de la homografía
    # =====================================================
    #
    # El swapped sirve para entender pixel_pos.csv.
    # NO debemos intercambiar las coordenadas de salida
    # del visualizador.
    # =====================================================

    best_direct = min(
        err_H_normal,
        err_H_swapped
    )

    best_inverse = min(
        err_Hinv_normal,
        err_Hinv_swapped
    )

    if best_direct <= best_inverse:

        print(
            "[H] Dirección detectada: "
            "WORLD -> PIXEL"
        )

        if err_H_swapped < err_H_normal:
            print(
                "[H] pixel_pos.csv usa "
                "convención SWAPPED"
            )
        else:
            print(
                "[H] pixel_pos.csv usa "
                "convención NORMAL"
            )

        return H_raw

    else:

        print(
            "[H] Dirección detectada: "
            "PIXEL -> WORLD"
        )

        print(
            "[H] Se utilizará inv(H.txt)"
        )

        if (
            err_Hinv_swapped
            < err_Hinv_normal
        ):
            print(
                "[H] pixel_pos.csv usa "
                "convención SWAPPED"
            )
        else:
            print(
                "[H] pixel_pos.csv usa "
                "convención NORMAL"
            )

        return H_inv

def apply_homography(points, H):

    """

    points:

        (..., 2)

    return:

        (..., 2)

    """

    points = np.asarray(points, dtype=np.float64)

    original_shape = points.shape

    pts = points.reshape(-1, 2)

    ones = np.ones(

        (pts.shape[0], 1),

        dtype=np.float64

    )

    pts_h = np.concatenate(

        [pts, ones],

        axis=1

    )

    proj = (H @ pts_h.T).T

    proj = proj[:, :2] / proj[:, 2:3]

    return proj.reshape(

        *original_shape[:-1],

        2

    )

def world_to_image(points_world, H):

    points_world = np.asarray(

        points_world,

        dtype=np.float64

    )

    original_shape = points_world.shape

    pts = points_world.reshape(

        -1, 1, 2

    ).astype(np.float32)

    pixels = cv2.perspectiveTransform(

        pts,

        H.astype(np.float64)

    )

    return pixels.reshape(

        *original_shape[:-1],

        2

    )

# ============================================================

# LOCAL EGO FRAME -> WORLD

# ============================================================

def ego_to_world(

    xy_local,

    ego_center_world,

    heading

):

    """

    Inversa de la transformación usada por DrivingData.

    """

    xy_local = np.asarray(

        xy_local,

        dtype=np.float32

    )

    c = np.cos(heading)

    s = np.sin(heading)

    x = xy_local[..., 0]

    y = xy_local[..., 1]

    xw = x * c - y * s

    yw = x * s + y * c

    result = np.stack(

        [xw, yw],

        axis=-1

    )

    result += np.asarray(

        ego_center_world,

        dtype=np.float32

    )

    return result

# ============================================================

# VIDEO

# ============================================================

def get_video_info(video_path):

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():

        raise RuntimeError(

            f"No se pudo abrir {video_path}"

        )

    fps = cap.get(cv2.CAP_PROP_FPS)

    n_frames = int(

        cap.get(cv2.CAP_PROP_FRAME_COUNT)

    )

    width = int(

        cap.get(cv2.CAP_PROP_FRAME_WIDTH)

    )

    height = int(

        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)

    )

    cap.release()

    duration = (

        n_frames / fps

        if fps > 0

        else 0

    )

    return {

        "fps": fps,

        "n_frames": n_frames,

        "width": width,

        "height": height,

        "duration": duration,

    }

def get_video_frame(

    video_path,

    annotation_frame,

    offset=-1

):

    """

    ETH-Hotel:

    CSV:

        1, 11, 21, 31, ...

    Video:

        25 FPS

    Los números del CSV corresponden a frames del video

    original.

    OpenCV empieza en 0, por eso:

        OpenCV index = annotation_frame - 1

    """

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():

        raise RuntimeError(

            f"No se pudo abrir {video_path}"

        )

    fps = cap.get(cv2.CAP_PROP_FPS)

    total_frames = int(

        cap.get(cv2.CAP_PROP_FRAME_COUNT)

    )

    video_idx = int(

        annotation_frame + offset

    )

    if video_idx < 0:

        cap.release()

        raise ValueError(

            f"video_idx inválido: {video_idx}"

        )

    if video_idx >= total_frames:

        cap.release()

        raise ValueError(

            f"Frame solicitado {video_idx}, "

            f"pero el video solo tiene {total_frames}"

        )

    # ========================================================

    # IMPORTANTE:

    # NO dividir annotation_frame entre 10.

    # ========================================================

    cap.set(

        cv2.CAP_PROP_POS_FRAMES,

        video_idx

    )

    ok, frame = cap.read()

    cap.release()

    if not ok:

        raise RuntimeError(

            f"No se pudo leer frame {video_idx}"

        )

    frame = cv2.cvtColor(

        frame,

        cv2.COLOR_BGR2RGB

    )

    time_seconds = (

        video_idx / fps

        if fps > 0

        else 0

    )

    return (

        frame,

        video_idx,

        time_seconds,

    )

# ============================================================

# KINEMATIC MODEL

# ============================================================

def controls_to_trajectory(

    controls,

    current_state,

    model_name

):

    if model_name == "ddr":

        return ddr_model(

            controls,

            current_state,

            dt=0.4

        )

    elif model_name == "bicycle":

        return bicycle_model(

            controls,

            current_state,

            dt=0.4

        )

    raise ValueError(

        f"Modelo cinemático inválido: {model_name}"

    )

# ============================================================
# PLANNER / MAP HELPERS
# ============================================================

def make_current_state(ego, neighbors):
    """Último estado de ego + vecinos, sin la bandera de presencia."""
    return torch.cat([ego.unsqueeze(1), neighbors[..., :-1]], dim=1)[:, :, -1]


def segs_ego_to_world(segs_ego, ego_center_world, heading):
    """Segmentos (M,4) [x1,y1,x2,y2] de ego-frame a world-frame."""
    segs_ego = np.asarray(segs_ego, dtype=np.float32)
    if segs_ego.ndim != 2 or segs_ego.shape[1] != 4:
        raise ValueError(f"map_segments debe tener shape (M,4), recibido {segs_ego.shape}")
    c = np.cos(heading)
    ss = np.sin(heading)
    R = np.array([[c, -ss], [ss, c]], dtype=np.float32)
    a = segs_ego[:, 0:2] @ R.T + ego_center_world
    b = segs_ego[:, 2:4] @ R.T + ego_center_world
    return np.concatenate([a, b], axis=1)


def map_segments_world_to_image(segments_world, H):
    """Convierte segmentos world (M,4) a píxel (M,4)."""
    segments_world = np.asarray(segments_world, dtype=np.float32)
    if segments_world.ndim != 2 or segments_world.shape[1] != 4:
        raise ValueError(f"segments_world debe tener shape (M,4), recibido {segments_world.shape}")
    p1 = world_to_image(segments_world[:, 0:2], H)
    p2 = world_to_image(segments_world[:, 2:4], H)
    return np.concatenate([p1, p2], axis=1)




def build_radius_circle_world(center_world, radius=7.0, num_points=240):
    """Construye una circunferencia en world-frame alrededor del ego."""
    center_world = np.asarray(center_world, dtype=np.float32).reshape(2)
    theta = np.linspace(0.0, 2.0 * np.pi, num_points, endpoint=True)
    circle = np.stack([
        center_world[0] + radius * np.cos(theta),
        center_world[1] + radius * np.sin(theta),
    ], axis=1).astype(np.float32)
    return circle


def draw_radius_circle_image(
    ax,
    center_world,
    radius,
    H,
    linewidth=2.0
):
    """
    Construye una circunferencia en WORLD y la proyecta
    punto por punto al video mediante la homografía.

    Devuelve:
        circle_img: (N, 2) coordenadas pixel.
    """

    if center_world is None:
        return None

    circle_world = build_radius_circle_world(
        center_world=center_world,
        radius=radius,
        num_points=360,
    )

    # WORLD -> PIXEL
    circle_img = world_to_image(
        circle_world,
        H
    )

    # Eliminar posibles puntos no válidos
    valid = np.isfinite(
        circle_img
    ).all(axis=1)

    circle_img = circle_img[
        valid
    ]

    if len(circle_img) < 3:
        return None

    ax.plot(
        circle_img[:, 0],
        circle_img[:, 1],
        linewidth=linewidth,
        alpha=0.85,
        linestyle="--",
        zorder=8,
    )

    return circle_img

def darken_outside_projected_circle(
    ax,
    frame_shape,
    circle_img,
    alpha=0.35
):
    """
    Oscurece todo el frame excepto el interior de la
    circunferencia proyectada.

    circle_img:
        (N, 2) puntos [u, v] en coordenadas de imagen.
    """

    if circle_img is None:
        return

    height, width = frame_shape[:2]

    if len(circle_img) < 3:
        return

    # ========================================================
    # Máscara:
    # 1 = oscurecer
    # 0 = dejar visible
    # ========================================================

    mask = np.ones(
        (height, width),
        dtype=np.float32
    )

    polygon = np.round(
        circle_img
    ).astype(np.int32)

    # Evitar valores absurdamente grandes
    polygon[:, 0] = np.clip(
        polygon[:, 0],
        -width * 10,
        width * 10
    )

    polygon[:, 1] = np.clip(
        polygon[:, 1],
        -height * 10,
        height * 10
    )

    # Interior del radio = transparente
    cv2.fillPoly(
        mask,
        [polygon],
        0.0
    )

    # Overlay negro
    overlay = np.zeros(
        (height, width, 4),
        dtype=np.float32
    )

    overlay[..., 3] = (
        mask * alpha
    )

    ax.imshow(
        overlay,
        extent=[
            0,
            width,
            height,
            0
        ],
        zorder=3,
    )

def project_radius_circle_to_image(
    center_world,
    radius,
    H,
    num_points=360
):
    if center_world is None:
        return None

    circle_world = build_radius_circle_world(
        center_world=center_world,
        radius=radius,
        num_points=num_points,
    )

    circle_img = world_to_image(
        circle_world,
        H
    )

    valid = np.isfinite(
        circle_img
    ).all(axis=1)

    circle_img = circle_img[
        valid
    ]

    if len(circle_img) < 3:
        return None

    return circle_img

def extract_ego_attention(attn_w):
    """Reduce atención del modelo a un vector (M,) para el ego."""
    if attn_w is None:
        return None
    aw = attn_w
    if isinstance(aw, np.ndarray):
        aw = torch.from_numpy(aw)
    if not torch.is_tensor(aw):
        return None
    if aw.ndim >= 1:
        aw = aw[0]                 # batch
    if aw.ndim == 4:
        aw = aw.mean(dim=0)        # modes
    if aw.ndim == 3:
        aw = aw.mean(dim=0)        # heads
    if aw.ndim == 2:
        aw = aw[0]                 # ego agent
    if aw.ndim != 1:
        return None
    return aw.detach().cpu().float().numpy()


def draw_segments_heatmap_image(ax, map_segments_img, map_mask, attn_ego=None,
                                cmap_name="inferno", add_colorbar=True):
    """Dibuja los segmentos del mapa sobre el frame; con atención, usa heatmap."""
    if map_segments_img is None or map_mask is None:
        return
    segs = np.asarray(map_segments_img, dtype=np.float32)
    mask = np.asarray(map_mask).astype(bool).reshape(-1)
    if segs.ndim != 2 or segs.shape[1] != 4:
        return
    M = min(segs.shape[0], mask.shape[0])
    segs, mask = segs[:M], mask[:M]

    if attn_ego is None:
        for i in range(M):
            if not mask[i]:
                continue
            x1, y1, x2, y2 = segs[i]
            ax.plot([x1, x2], [y1, y2], color="cyan", linewidth=5.0,
                    alpha=0.16, solid_capstyle="round", zorder=5)
            ax.plot([x1, x2], [y1, y2], color="cyan", linewidth=2.0,
                    alpha=0.88, solid_capstyle="round", zorder=6)
        return

    attn = np.asarray(attn_ego, dtype=np.float32).reshape(-1)
    M = min(M, attn.shape[0])
    segs, mask, attn = segs[:M], mask[:M], attn[:M]
    valid_attn = attn[mask]
    if valid_attn.size == 0:
        return
    a_min, a_max = float(valid_attn.min()), float(valid_attn.max())
    if abs(a_max - a_min) < 1e-8:
        attn_norm = np.zeros_like(attn, dtype=np.float32)
    else:
        attn_norm = (attn - a_min) / (a_max - a_min + 1e-8)
    cmap = plt.get_cmap(cmap_name)

    for i in range(M):
        if not mask[i]:
            continue
        score = float(attn_norm[i])
        color = cmap(score)
        x1, y1, x2, y2 = segs[i]
        main_lw = 1.4 + 4.6 * score
        glow_lw = main_lw + 5.5
        ax.plot([x1, x2], [y1, y2], color=color, linewidth=glow_lw,
                alpha=0.10 + 0.25 * score, solid_capstyle="round", zorder=5)
        ax.plot([x1, x2], [y1, y2], color=color, linewidth=main_lw,
                alpha=0.50 + 0.50 * score, solid_capstyle="round", zorder=6)
        ax.plot([x1, x2], [y1, y2], color="white",
                linewidth=max(0.5, main_lw * 0.18), alpha=0.20 + 0.35 * score,
                solid_capstyle="round", zorder=7)

    if add_colorbar:
        import matplotlib as mpl
        norm = mpl.colors.Normalize(vmin=0.0, vmax=1.0)
        sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
        cbar.set_label("Importancia del segmento", fontsize=9)


def compute_joint_scene_error(plan_trajs, predictions_all, ground_truth):
    """Error conjunto ego + vecinos válidos para best-of-K offline."""
    ego_gt = ground_truth[:, 0, :, :2]
    nei_gt = ground_truth[:, 1:, :, :2]
    valid_mask = torch.sum(torch.abs(nei_gt), dim=(2, 3)) > 0
    all_joint_err = []
    for k in range(plan_trajs.shape[1]):
        ego_err = torch.norm(plan_trajs[:, k, :, :2] - ego_gt, dim=-1).mean(dim=-1)
        nei_disp = torch.norm(predictions_all[:, k, :, :, :2] - nei_gt, dim=-1)
        nei_ade = nei_disp.mean(dim=-1)
        nei_ade = torch.where(valid_mask, nei_ade, torch.zeros_like(nei_ade))
        counts = valid_mask.sum(dim=1).clamp(min=1)
        nei_err = nei_ade.sum(dim=1) / counts
        all_joint_err.append(ego_err + nei_err)
    return torch.stack(all_joint_err, dim=1)


def select_weights_for_mode(weights, mode_idx=None):
    """Normaliza pesos de costo a (B,C)."""
    if weights is None:
        return None
    if weights.dim() == 2:
        return weights
    if weights.dim() == 3:
        if mode_idx is None:
            return weights.mean(dim=1)
        if torch.is_tensor(mode_idx):
            batch = torch.arange(weights.shape[0], device=weights.device)
            return weights[batch, mode_idx]
        return weights[:, int(mode_idx)]
    raise ValueError(f"Shape inesperado para cost weights: {tuple(weights.shape)}")


@torch.no_grad()
def apply_planning_single(plan_control_init, prediction_init, cost_function_weights_init,
                          ego, current_state, planner, ground_truth,
                          kinematic_model_name, T=12, map_segments=None, map_mask=None):
    """Ejecuta Theseus una sola vez y produce una trayectoria final del ego."""
    if cost_function_weights_init is None:
        raise ValueError("El planner requiere cost_function_weights del modelo.")
    B = plan_control_init.shape[0]
    planner_inputs = {
        "control_variables": plan_control_init.reshape(B, -1),
        "predictions": prediction_init,
        "current_state": current_state,
        "gt_trajectory": ground_truth[:, 0, :, :2],
        "w_acc": cost_function_weights_init[:, 0].unsqueeze(1),
        "w_jerk": cost_function_weights_init[:, 1].unsqueeze(1),
        "w_omega": cost_function_weights_init[:, 2].unsqueeze(1),
        "w_omega_change": cost_function_weights_init[:, 3].unsqueeze(1),
        "w_collision": cost_function_weights_init[:, 4].unsqueeze(1),
        "w_speed_limit": cost_function_weights_init[:, 5].unsqueeze(1),
        "w_endpoint_goal": cost_function_weights_init[:, 6].unsqueeze(1),
    }
    if getattr(planner, "use_map", False):
        if map_segments is None or map_mask is None:
            raise ValueError("planner.use_map=True requiere map_segments y map_mask")
        if cost_function_weights_init.shape[1] < 8:
            raise ValueError(
                f"El planner con mapa requiere 8 pesos, recibió {cost_function_weights_init.shape[1]}."
            )
        planner_inputs["map_segments"] = map_segments
        planner_inputs["map_mask"] = map_mask.float()
        planner_inputs["w_obstacle"] = cost_function_weights_init[:, 7].unsqueeze(1)

    print("[PLANNER DEBUG]", "predictions:", tuple(prediction_init.shape),
          "controls:", tuple(plan_control_init.shape),
          "weights:", tuple(cost_function_weights_init.shape))
    final_values, _ = planner.layer.forward(planner_inputs)
    refined_control = final_values["control_variables"].reshape(B, T, 2)
    refined_plan_traj = controls_to_trajectory(
        refined_control, ego[:, -1], kinematic_model_name
    )[:, :, :3]
    return refined_plan_traj, refined_control

# ============================================================
# LOAD MODEL
# ============================================================

def load_model(args, device):
    """
    Carga el modelo usando exactamente la tarea con la que fue entrenado.

    task:
        joint
        vanilla
        prediction
    """

    common = dict(
        future_steps=12,
        predict_positions=args.predict_positions,
        use_map=args.use_map,
        contextual_cost_weights=args.contextual_cost_weights,
        task=args.task,
    )

    if args.predictor == "Predictor":

        model = Predictor(
            num_modes=args.num_modes,
            **common,
        )

    elif args.predictor == "PredictorVAE":

        model = PredictorVAE(
            use_prior=(
                args.vae_prior == "learned"
            ),
            **common,
        )

    else:

        raise ValueError(
            args.predictor
        )

    checkpoint = torch.load(
        args.model_path,
        map_location=device,
        weights_only=True,
    )

    # Compatibilidad con checkpoints que guardan:
    # {"state_dict": ...}
    if (
        isinstance(checkpoint, dict)
        and "state_dict" in checkpoint
    ):
        checkpoint = checkpoint[
            "state_dict"
        ]

    model.load_state_dict(
        checkpoint
    )

    model.to(
        device
    )

    model.eval()

    return model


# ============================================================
# SELECTION HELPERS
# ============================================================

def select_best_prediction_sample(
    predictions_all,
    future,
    agent_mask,
):
    """
    Selección offline best-of-K para prediction-only.

    predictions_all:
        (B,K,A,T,2)

    future:
        (B,A,T,F)

    agent_mask:
        (B,A)

    Devuelve:
        (B,) índice de la muestra K con menor ADE medio
        entre agentes válidos.

    IMPORTANTE:
        usa GT, por lo que es SOLO análisis/visualización offline.
    """

    gt = future[
        ...,
        :2
    ]

    valid = (
        agent_mask.bool()
    )

    disp = torch.norm(
        predictions_all[
            ...,
            :2
        ]
        - gt[
            :,
            None,
            :,
            :,
            :
        ],
        dim=-1,
    )
    # (B,K,A,T)

    ade_agent = (
        disp.mean(
            dim=-1
        )
    )
    # (B,K,A)

    ade_agent = (
        ade_agent.masked_fill(
            ~valid[
                :,
                None,
                :
            ],
            0.0,
        )
    )

    denom = (
        valid.sum(
            dim=1
        )
        .clamp(
            min=1
        )
        .float()
    )

    scene_ade = (
        ade_agent.sum(
            dim=-1
        )
        / denom[
            :,
            None
        ]
    )
    # (B,K)

    return torch.argmin(
        scene_ade,
        dim=1,
    )


def select_best_vanilla_sample(
    all_ego,
    ground_truth,
):
    """
    all_ego:
        (B,K,T,2)

    ground_truth:
        (B,1+N,T,F)

    Selección offline best-of-K por ADE del ego.
    """

    gt_ego = (
        ground_truth[
            :,
            0,
            :,
            :2
        ]
    )

    disp = torch.norm(
        all_ego
        - gt_ego[
            :,
            None,
            :,
            :
        ],
        dim=-1,
    )

    ade = disp.mean(
        dim=-1
    )

    return torch.argmin(
        ade,
        dim=1,
    )


# ============================================================
# STANDARD INFERENCE - JOINT / VANILLA
# ============================================================

@torch.no_grad()
def inference_standard(
    model,
    ego,
    neighbors,
    map_segments,
    map_mask,
    kinematic_model,
    task="joint",
    return_attn=False,
):

    if task not in {
        "joint",
        "vanilla",
    }:
        raise ValueError(
            "inference_standard solo acepta "
            "task='joint' o task='vanilla'."
        )

    attn_w = None

    # ========================================================
    # Forward
    # ========================================================

    if return_attn:

        if (
            map_segments is not None
            and map_mask is not None
        ):

            out = model(
                ego,
                neighbors,
                map_segments,
                map_mask,
                return_attn=True,
            )

        else:

            out = model(
                ego,
                neighbors,
                return_attn=True,
            )

    else:

        if (
            map_segments is not None
            and map_mask is not None
        ):

            out = model(
                ego,
                neighbors,
                map_segments,
                map_mask,
            )

        else:

            out = model(
                ego,
                neighbors,
            )

    if not isinstance(
        out,
        (tuple, list),
    ):

        raise ValueError(
            f"Salida inesperada de Predictor: "
            f"{type(out)}"
        )

    # ========================================================
    # JOINT
    # ========================================================

    if task == "joint":

        if return_attn:

            if len(out) != 5:

                raise ValueError(
                    "Joint Predictor con atención "
                    f"esperaba 5 salidas, recibió {len(out)}."
                )

            (
                plans,
                predictions,
                scores,
                cost_weights,
                attn_w,
            ) = out

        else:

            if len(out) != 4:

                raise ValueError(
                    "Joint Predictor esperaba 4 salidas, "
                    f"recibió {len(out)}."
                )

            (
                plans,
                predictions,
                scores,
                cost_weights,
            ) = out

    # ========================================================
    # VANILLA
    # ========================================================

    else:

        if return_attn:

            if len(out) != 4:

                raise ValueError(
                    "Vanilla Predictor con atención "
                    f"esperaba 4 salidas, recibió {len(out)}."
                )

            (
                plans,
                scores,
                cost_weights,
                attn_w,
            ) = out

        else:

            if len(out) != 3:

                raise ValueError(
                    "Vanilla Predictor esperaba 3 salidas, "
                    f"recibió {len(out)}."
                )

            (
                plans,
                scores,
                cost_weights,
            ) = out

        predictions = None

    # ========================================================
    # Selección del modo por Score head
    # ========================================================

    best_idx = torch.argmax(
        scores,
        dim=1,
    )

    batch_idx = torch.arange(
        ego.shape[0],
        device=ego.device,
    )

    controls = plans[
        batch_idx,
        best_idx,
    ]

    ego_pred = (
        controls_to_trajectory(
            controls,
            ego[
                :,
                -1
            ],
            kinematic_model,
        )
    )

    weights_selected = (
        select_weights_for_mode(
            cost_weights,
            best_idx,
        )
    )

    neighbor_pred = None

    if predictions is not None:

        neighbor_pred = (
            predictions[
                batch_idx,
                best_idx,
            ]
        )

    return {

        "ego_prediction":
            ego_pred[
                ...,
                :2
            ],

        "neighbor_prediction":
            (
                neighbor_pred[
                    ...,
                    :2
                ]
                if neighbor_pred is not None
                else None
            ),

        "all_ego_predictions":
            None,

        "all_neighbor_predictions":
            None,

        "selected_idx":
            int(
                best_idx[0]
            ),

        "selected_idx_tensor":
            best_idx,

        "selected_controls":
            controls,

        "plans":
            plans,

        "predictions_all":
            predictions,

        "scores":
            scores,

        "cost_weights":
            cost_weights,

        "selected_weights":
            weights_selected,

        "attn_w":
            attn_w,
    }


# ============================================================
# VAE INFERENCE - JOINT / VANILLA
# ============================================================

@torch.no_grad()
def inference_vae(
    model,
    ego,
    neighbors,
    ground_truth,
    map_segments,
    map_mask,
    kinematic_model,
    num_samples,
    prior,
    selection,
    task="joint",
    return_attn=False,
):

    # ========================================================
    # JOINT VAE
    # ========================================================

    if task == "joint":

        outputs = model.inference(
            ego,
            neighbors,
            map_segments=map_segments,
            map_mask=map_mask,
            num_samples=num_samples,
            prior=prior,
            return_attn=return_attn,
        )

        if not isinstance(
            outputs,
            (tuple, list),
        ):

            raise ValueError(
                "Salida inesperada de "
                f"PredictorVAE.inference: {type(outputs)}"
            )

        z = None
        attn_w = None

        if (
            return_attn
            and len(outputs) == 5
        ):

            (
                plans,
                predictions,
                cost_weights,
                z,
                attn_w,
            ) = outputs

        elif len(outputs) == 4:

            (
                plans,
                predictions,
                cost_weights,
                z,
            ) = outputs

        elif len(outputs) == 3:

            (
                plans,
                predictions,
                cost_weights,
            ) = outputs

        else:

            raise ValueError(
                "Salida inesperada Joint VAE: "
                f"len={len(outputs)}"
            )

        all_ego_list = []

        for k in range(
            plans.shape[1]
        ):

            traj = (
                controls_to_trajectory(
                    plans[
                        :,
                        k
                    ],
                    ego[
                        :,
                        -1
                    ],
                    kinematic_model,
                )
            )

            all_ego_list.append(
                traj[
                    ...,
                    :2
                ]
            )

        all_ego = torch.stack(
            all_ego_list,
            dim=1,
        )

        B = ego.shape[0]

        batch_idx = torch.arange(
            B,
            device=ego.device,
        )

        selected_idx_tensor = None

        # ----------------------------------------------------
        # first
        # ----------------------------------------------------

        if selection == "first":

            selected_idx_tensor = (
                torch.zeros(
                    B,
                    dtype=torch.long,
                    device=ego.device,
                )
            )

            selected_controls = (
                plans[
                    :,
                    0
                ]
            )

            ego_selected = (
                all_ego[
                    :,
                    0
                ]
            )

            neigh_selected = (
                predictions[
                    :,
                    0
                ]
            )

            weights_selected = (
                select_weights_for_mode(
                    cost_weights,
                    selected_idx_tensor,
                )
            )

        # ----------------------------------------------------
        # mean_of_k
        # ----------------------------------------------------

        elif selection == "mean_of_k":

            selected_controls = (
                plans.mean(
                    dim=1
                )
            )

            ego_selected = (
                controls_to_trajectory(
                    selected_controls,
                    ego[
                        :,
                        -1
                    ],
                    kinematic_model,
                )[
                    ...,
                    :2
                ]
            )

            neigh_selected = (
                predictions.mean(
                    dim=1
                )
            )

            weights_selected = (
                select_weights_for_mode(
                    cost_weights,
                    None,
                )
            )

        # ----------------------------------------------------
        # best_of_k
        # ----------------------------------------------------

        elif selection == "best_of_k":

            # SOLO análisis offline:
            # usa GT conjunto ego + vecinos.
            plan_trajs = torch.cat(
                [
                    all_ego,
                    torch.zeros_like(
                        all_ego[
                            ...,
                            :1
                        ]
                    ),
                ],
                dim=-1,
            )

            joint_err = (
                compute_joint_scene_error(
                    plan_trajs,
                    predictions,
                    ground_truth,
                )
            )

            selected_idx_tensor = (
                torch.argmin(
                    joint_err,
                    dim=1,
                )
            )

            selected_controls = (
                plans[
                    batch_idx,
                    selected_idx_tensor,
                ]
            )

            ego_selected = (
                all_ego[
                    batch_idx,
                    selected_idx_tensor,
                ]
            )

            neigh_selected = (
                predictions[
                    batch_idx,
                    selected_idx_tensor,
                ]
            )

            weights_selected = (
                select_weights_for_mode(
                    cost_weights,
                    selected_idx_tensor,
                )
            )

        else:

            raise ValueError(
                selection
            )

        selected_idx = (
            int(
                selected_idx_tensor[0]
            )
            if selected_idx_tensor is not None
            else None
        )

        return {

            "ego_prediction":
                ego_selected,

            "neighbor_prediction":
                neigh_selected,

            "all_ego_predictions":
                all_ego,

            "all_neighbor_predictions":
                predictions,

            "selected_idx":
                selected_idx,

            "selected_idx_tensor":
                selected_idx_tensor,

            "selected_controls":
                selected_controls,

            "plans":
                plans,

            "predictions_all":
                predictions,

            "cost_weights":
                cost_weights,

            "selected_weights":
                weights_selected,

            "z":
                z,

            "attn_w":
                attn_w,
        }

    # ========================================================
    # VANILLA VAE
    # ========================================================

    elif task == "vanilla":

        outputs = model.inference_vanilla(
            ego,
            neighbors,
            map_segments=map_segments,
            map_mask=map_mask,
            num_samples=num_samples,
            prior=prior,
            return_attn=return_attn,
        )

        if not isinstance(
            outputs,
            (tuple, list),
        ):

            raise ValueError(
                "Salida inesperada de "
                f"inference_vanilla: {type(outputs)}"
            )

        z = None
        attn_w = None

        if (
            return_attn
            and len(outputs) == 4
        ):

            (
                plans,
                cost_weights,
                z,
                attn_w,
            ) = outputs

        elif len(outputs) == 3:

            (
                plans,
                cost_weights,
                z,
            ) = outputs

        elif len(outputs) == 2:

            (
                plans,
                cost_weights,
            ) = outputs

        else:

            raise ValueError(
                "Salida inesperada Vanilla VAE: "
                f"len={len(outputs)}"
            )

        all_ego_list = []

        for k in range(
            plans.shape[1]
        ):

            traj = (
                controls_to_trajectory(
                    plans[
                        :,
                        k
                    ],
                    ego[
                        :,
                        -1
                    ],
                    kinematic_model,
                )
            )

            all_ego_list.append(
                traj[
                    ...,
                    :2
                ]
            )

        all_ego = torch.stack(
            all_ego_list,
            dim=1,
        )

        B = ego.shape[0]

        batch_idx = torch.arange(
            B,
            device=ego.device,
        )

        selected_idx_tensor = None

        if selection == "first":

            selected_idx_tensor = (
                torch.zeros(
                    B,
                    dtype=torch.long,
                    device=ego.device,
                )
            )

            selected_controls = (
                plans[
                    :,
                    0
                ]
            )

            ego_selected = (
                all_ego[
                    :,
                    0
                ]
            )

            weights_selected = (
                select_weights_for_mode(
                    cost_weights,
                    selected_idx_tensor,
                )
            )

        elif selection == "mean_of_k":

            selected_controls = (
                plans.mean(
                    dim=1
                )
            )

            ego_selected = (
                controls_to_trajectory(
                    selected_controls,
                    ego[
                        :,
                        -1
                    ],
                    kinematic_model,
                )[
                    ...,
                    :2
                ]
            )

            weights_selected = (
                select_weights_for_mode(
                    cost_weights,
                    None,
                )
            )

        elif selection == "best_of_k":

            # SOLO análisis offline:
            # usa GT del ego.
            selected_idx_tensor = (
                select_best_vanilla_sample(
                    all_ego,
                    ground_truth,
                )
            )

            selected_controls = (
                plans[
                    batch_idx,
                    selected_idx_tensor,
                ]
            )

            ego_selected = (
                all_ego[
                    batch_idx,
                    selected_idx_tensor,
                ]
            )

            weights_selected = (
                select_weights_for_mode(
                    cost_weights,
                    selected_idx_tensor,
                )
            )

        else:

            raise ValueError(
                selection
            )

        selected_idx = (
            int(
                selected_idx_tensor[0]
            )
            if selected_idx_tensor is not None
            else None
        )

        return {

            "ego_prediction":
                ego_selected,

            "neighbor_prediction":
                None,

            "all_ego_predictions":
                all_ego,

            "all_neighbor_predictions":
                None,

            "selected_idx":
                selected_idx,

            "selected_idx_tensor":
                selected_idx_tensor,

            "selected_controls":
                selected_controls,

            "plans":
                plans,

            "predictions_all":
                None,

            "cost_weights":
                cost_weights,

            "selected_weights":
                weights_selected,

            "z":
                z,

            "attn_w":
                attn_w,
        }

    else:

        raise ValueError(
            f"task VAE no soportada: {task}"
        )


# ============================================================
# PREDICTION-ONLY - STANDARD
# ============================================================

@torch.no_grad()
def inference_prediction_standard(
    model,
    agents,
    agent_mask,
):

    predictions, scores = model(
        agents,
        agent_mask=agent_mask,
    )

    # predictions:
    #   (B,M,A,T,2)
    #
    # scores:
    #   (B,M)

    selected_idx = (
        torch.argmax(
            scores,
            dim=1,
        )
    )

    batch_idx = torch.arange(
        agents.shape[0],
        device=agents.device,
    )

    selected = predictions[
        batch_idx,
        selected_idx,
    ]

    return {

        "selected_prediction":
            selected[
                ...,
                :2
            ],

        "all_predictions":
            predictions[
                ...,
                :2
            ],

        "scores":
            scores,

        "selected_idx_tensor":
            selected_idx,

        "selected_idx":
            int(
                selected_idx[0]
            ),
    }


# ============================================================
# PREDICTION-ONLY - VAE
# ============================================================

@torch.no_grad()
def inference_prediction_vae(
    model,
    agents,
    future,
    agent_mask,
    num_samples,
    prior,
    selection,
):

    predictions = (
        model.inference_prediction(
            agents,
            agent_mask,
            num_samples=num_samples,
            prior=prior,
        )
    )

    # predictions:
    #   (B,K,A,T,2)

    B = agents.shape[0]

    batch_idx = torch.arange(
        B,
        device=agents.device,
    )

    selected_idx_tensor = None

    # --------------------------------------------------------
    # first
    # --------------------------------------------------------

    if selection == "first":

        selected_idx_tensor = (
            torch.zeros(
                B,
                dtype=torch.long,
                device=agents.device,
            )
        )

        selected = (
            predictions[
                :,
                0
            ]
        )

    # --------------------------------------------------------
    # mean_of_k
    # --------------------------------------------------------

    elif selection == "mean_of_k":

        selected = (
            predictions.mean(
                dim=1
            )
        )

    # --------------------------------------------------------
    # best_of_k
    # --------------------------------------------------------

    elif selection == "best_of_k":

        # SOLO análisis offline:
        # usa GT para escoger la muestra a visualizar.
        selected_idx_tensor = (
            select_best_prediction_sample(
                predictions,
                future,
                agent_mask,
            )
        )

        selected = (
            predictions[
                batch_idx,
                selected_idx_tensor,
            ]
        )

    else:

        raise ValueError(
            selection
        )

    return {

        "selected_prediction":
            selected[
                ...,
                :2
            ],

        "all_predictions":
            predictions[
                ...,
                :2
            ],

        "scores":
            None,

        "selected_idx_tensor":
            selected_idx_tensor,

        "selected_idx":
            (
                int(
                    selected_idx_tensor[0]
                )
                if selected_idx_tensor is not None
                else None
            ),
    }


# ============================================================
# PLANNER - JOINT / VANILLA
# ============================================================

@torch.no_grad()
def apply_planning_single(
    plan_control_init,
    prediction_init,
    cost_function_weights_init,
    ego,
    current_state,
    planner,
    ground_truth,
    kinematic_model_name,
    task="joint",
    T=12,
    map_segments=None,
    map_mask=None,
):
    """
    Ejecuta Theseus una sola vez.

    joint:
        usa predicciones futuras de peatones
        y w_collision.

    vanilla:
        NO usa predicciones futuras de peatones
        ni w_collision.
    """

    if cost_function_weights_init is None:

        raise ValueError(
            "El planner requiere "
            "cost_function_weights del modelo."
        )

    B = plan_control_init.shape[0]

    planner_inputs = {

        "control_variables":
            plan_control_init.reshape(
                B,
                -1,
            ),

        "current_state":
            current_state,

        "gt_trajectory":
            ground_truth[
                :,
                0,
                :,
                :2
            ],

        "w_acc":
            cost_function_weights_init[
                :,
                0
            ].unsqueeze(
                1
            ),

        "w_jerk":
            cost_function_weights_init[
                :,
                1
            ].unsqueeze(
                1
            ),

        "w_omega":
            cost_function_weights_init[
                :,
                2
            ].unsqueeze(
                1
            ),

        "w_omega_change":
            cost_function_weights_init[
                :,
                3
            ].unsqueeze(
                1
            ),

        "w_speed_limit":
            cost_function_weights_init[
                :,
                5
            ].unsqueeze(
                1
            ),

        "w_endpoint_goal":
            cost_function_weights_init[
                :,
                6
            ].unsqueeze(
                1
            ),
    }

    # ========================================================
    # Collision cost ONLY Joint
    # ========================================================

    if task == "joint":

        if prediction_init is None:

            raise ValueError(
                "Joint planner requiere "
                "prediction_init."
            )

        planner_inputs[
            "predictions"
        ] = prediction_init

        planner_inputs[
            "w_collision"
        ] = (
            cost_function_weights_init[
                :,
                4
            ].unsqueeze(
                1
            )
        )

    elif task != "vanilla":

        raise ValueError(
            f"Planner no soporta task={task}"
        )

    # ========================================================
    # Map
    # ========================================================

    if getattr(
        planner,
        "use_map",
        False,
    ):

        if (
            map_segments is None
            or map_mask is None
        ):

            raise ValueError(
                "planner.use_map=True requiere "
                "map_segments y map_mask."
            )

        if (
            cost_function_weights_init.shape[1]
            < 8
        ):

            raise ValueError(
                "Planner con mapa requiere "
                "8 pesos de costo, recibió "
                f"{cost_function_weights_init.shape[1]}."
            )

        planner_inputs[
            "map_segments"
        ] = map_segments

        planner_inputs[
            "map_mask"
        ] = map_mask.float()

        planner_inputs[
            "w_obstacle"
        ] = (
            cost_function_weights_init[
                :,
                7
            ].unsqueeze(
                1
            )
        )

    print(
        "[PLANNER DEBUG]",
        "task:",
        task,
        "predictions:",
        (
            tuple(
                prediction_init.shape
            )
            if prediction_init is not None
            else None
        ),
        "controls:",
        tuple(
            plan_control_init.shape
        ),
        "weights:",
        tuple(
            cost_function_weights_init.shape
        ),
    )

    final_values, _ = (
        planner.layer.forward(
            planner_inputs
        )
    )

    refined_control = (
        final_values[
            "control_variables"
        ].reshape(
            B,
            T,
            2,
        )
    )

    refined_plan_traj = (
        controls_to_trajectory(
            refined_control,
            ego[
                :,
                -1
            ],
            kinematic_model_name,
        )[
            :,
            :,
            :3
        ]
    )

    return (
        refined_plan_traj,
        refined_control,
    )


# ============================================================
# PLOT HELPER
# ============================================================

def plot_line(
    ax,
    xy,
    color,
    label=None,
    linewidth=2,
    alpha=1,
    linestyle="-",
    marker=None,
    zorder=10,
):

    if xy is None:

        return

    xy = np.asarray(
        xy
    )

    if (
        xy.ndim != 2
        or xy.shape[0] == 0
    ):

        return

    ax.plot(

        xy[
            :,
            0
        ],

        xy[
            :,
            1
        ],

        color=color,

        linewidth=linewidth,

        alpha=alpha,

        linestyle=linestyle,

        marker=marker,

        markersize=4,

        label=label,

        zorder=zorder,
    )


# ============================================================
# JOINT / VANILLA VISUALIZATION
# ============================================================

def plot_sample(
    frame,
    H,
    ego_hist_world,
    ego_gt_world,
    neighbor_hist_world,
    neighbor_gt_world,
    neighbor_valid,
    ego_pred_world,
    neighbor_pred_world,
    task="joint",
    ego_samples_world=None,
    neighbor_samples_world=None,
    show_vae_samples=True,
    planner_all_samples=False,
    use_planning=False,
    map_segments_img=None,
    map_mask=None,
    attn_ego=None,
    map_center_world=None,
    map_radius=7.0,
    show_map_segments=False,
    show_attention=False,
    show_radius=False,
    title=None,
    save_path=None,
    show=False,
):

    fig, ax = plt.subplots(
        figsize=(
            12,
            9,
        )
    )

    ax.imshow(
        frame
    )

    # ========================================================
    # Radius
    # ========================================================

    if show_radius:

        circle_img = (
            project_radius_circle_to_image(
                center_world=(
                    ego_hist_world[
                        -1
                    ]
                ),
                radius=map_radius,
                H=H,
                num_points=360,
            )
        )

        darken_outside_projected_circle(
            ax=ax,
            frame_shape=(
                frame.shape
            ),
            circle_img=(
                circle_img
            ),
            alpha=0.35,
        )

        if circle_img is not None:

            ax.plot(
                circle_img[
                    :,
                    0
                ],
                circle_img[
                    :,
                    1
                ],
                linewidth=2.0,
                alpha=0.9,
                linestyle="--",
                zorder=8,
            )

    # ========================================================
    # Map / attention
    # ========================================================

    if (
        show_map_segments
        and map_segments_img is not None
        and map_mask is not None
    ):

        draw_segments_heatmap_image(

            ax,

            map_segments_img,

            map_mask,

            attn_ego=(
                attn_ego
                if show_attention
                else None
            ),

            cmap_name=
                "inferno",

            add_colorbar=bool(
                show_attention
                and attn_ego is not None
            ),
        )

    # ========================================================
    # VAE multimodal samples
    # ========================================================

    if show_vae_samples:

        # Joint VAE con planner_all_samples:
        # mostramos K futuros peatonales.
        if (
            planner_all_samples
            and neighbor_samples_world is not None
        ):

            K = (
                neighbor_samples_world.shape[
                    0
                ]
            )

            cmap = plt.cm.turbo

            for k in range(
                K
            ):

                color = cmap(
                    k
                    / max(
                        K - 1,
                        1,
                    )
                )

                for n in range(
                    neighbor_samples_world.shape[
                        1
                    ]
                ):

                    if not neighbor_valid[
                        n
                    ]:

                        continue

                    pred_kn = (
                        neighbor_samples_world[
                            k,
                            n
                        ]
                    )

                    if (
                        np.abs(
                            pred_kn
                        ).sum()
                        <= 1e-6
                    ):

                        continue

                    plot_line(

                        ax,

                        world_to_image(
                            pred_kn,
                            H,
                        ),

                        color=color,

                        linewidth=1.0,

                        alpha=0.35,

                        zorder=9,
                    )

        # Vanilla VAE / Joint VAE:
        # K futuros del ego.
        elif (
            ego_samples_world
            is not None
        ):

            K = (
                ego_samples_world.shape[
                    0
                ]
            )

            cmap = plt.cm.turbo

            for k in range(
                K
            ):

                color = cmap(
                    k
                    / max(
                        K - 1,
                        1,
                    )
                )

                plot_line(

                    ax,

                    world_to_image(
                        ego_samples_world[
                            k
                        ],
                        H,
                    ),

                    color=color,

                    linewidth=.85,

                    alpha=1.0,

                    zorder=8,
                )

    # ========================================================
    # Neighbors
    # ========================================================

    hist_label = True
    gt_label = True
    pred_label = True

    for n in range(
        neighbor_hist_world.shape[
            0
        ]
    ):

        if not neighbor_valid[
            n
        ]:

            continue

        hist_img = (
            world_to_image(
                neighbor_hist_world[
                    n
                ],
                H,
            )
        )

        current_neighbor = (
            hist_img[
                -1
            ]
        )

        ax.scatter(

            current_neighbor[
                0
            ],

            current_neighbor[
                1
            ],

            s=90,

            color="cyan",

            edgecolor=
                "black",

            linewidth=1.5,

            zorder=30,
        )

        ax.text(

            current_neighbor[
                0
            ] + 5,

            current_neighbor[
                1
            ] - 5,

            f"N{n}",

            color="cyan",

            fontsize=9,

            fontweight=
                "bold",

            zorder=31,
        )

        plot_line(

            ax,

            hist_img,

            color="white",

            linewidth=1.8,

            alpha=0.8,

            label=(
                "Historial vecinos"
                if hist_label
                else None
            ),

            zorder=10,
        )

        hist_label = False

        gt_n = (
            neighbor_gt_world[
                n
            ]
        )

        if (
            np.abs(
                gt_n
            ).sum()
            > 1e-6
        ):

            plot_line(

                ax,

                world_to_image(
                    gt_n,
                    H,
                ),

                color="lime",

                linewidth=1.8,

                alpha=0.85,

                linestyle="--",

                label=(
                    "GT vecinos"
                    if gt_label
                    else None
                ),

                zorder=11,
            )

            gt_label = False

        # Vanilla NO dibuja future prediction de peatones.
        if (
            task == "joint"
            and not planner_all_samples
            and neighbor_pred_world
                is not None
        ):

            pred_n = (
                neighbor_pred_world[
                    n
                ]
            )

            if (
                np.abs(
                    pred_n
                ).sum()
                > 1e-6
            ):

                plot_line(

                    ax,

                    world_to_image(
                        pred_n,
                        H,
                    ),

                    color="cyan",

                    linewidth=2,

                    alpha=0.9,

                    label=(
                        "Predicción vecinos"
                        if pred_label
                        else None
                    ),

                    zorder=12,
                )

                pred_label = False

    # ========================================================
    # Ego
    # ========================================================

    ego_hist_img = (
        world_to_image(
            ego_hist_world,
            H,
        )
    )

    plot_line(

        ax,

        ego_hist_img,

        color="white",

        linewidth=4,

        alpha=1,

        label="Historial ego",

        marker="o",

        zorder=20,
    )

    ego_gt_img = (
        world_to_image(
            ego_gt_world,
            H,
        )
    )

    plot_line(

        ax,

        ego_gt_img,

        color="lime",

        linewidth=3.5,

        alpha=1,

        linestyle="--",

        label="GT ego",

        marker="o",

        zorder=21,
    )

    ego_pred_img = (
        world_to_image(
            ego_pred_world,
            H,
        )
    )

    if use_planning:

        ego_label = (
            "Planner final"
        )

    elif task == "vanilla":

        ego_label = (
            "Plan seleccionado"
        )

    else:

        ego_label = (
            "Predicción seleccionada"
        )

    plot_line(

        ax,

        ego_pred_img,

        color="red",

        linewidth=4.0,

        alpha=1,

        label=ego_label,

        marker="o",

        zorder=30,
    )

    current = (
        ego_hist_img[
            -1
        ]
    )

    ax.scatter(

        current[
            0
        ],

        current[
            1
        ],

        s=180,

        color="yellow",

        edgecolor=
            "black",

        linewidth=2,

        marker="o",

        label="Posición actual",

        zorder=40,
    )

    height, width = (
        frame.shape[
            :2
        ]
    )

    ax.set_xlim(
        0,
        width,
    )

    ax.set_ylim(
        height,
        0,
    )

    ax.axis(
        "off"
    )

    if title:

        ax.set_title(
            title,
            fontsize=12,
        )

    ax.legend(
        loc="upper right",
        fontsize=9,
        framealpha=0.9,
    )

    plt.tight_layout()

    if save_path:

        directory = (
            os.path.dirname(
                save_path
            )
        )

        if directory:

            os.makedirs(
                directory,
                exist_ok=True,
            )

        plt.savefig(
            save_path,
            dpi=400,
            bbox_inches="tight",
            pad_inches=0.05,
        )

        print(
            f"\n[OK] Figura guardada:\n"
            f"{save_path}"
        )

    if show:

        plt.show()

    else:

        plt.close(
            fig
        )


# ============================================================
# PREDICTION-ONLY VISUALIZATION
# ============================================================

def plot_prediction_sample(
    frame,
    H,
    agents_world,
    future_world,
    agent_mask,
    selected_prediction_world,
    all_predictions_world=None,
    predictor_type="Predictor",
    prediction_vis="all",
    reference_agent_index=None,
    agent_ids=None,
    show_all_samples=True,
    title=None,
    save_path=None,
    show=False,
):
    """Visualiza predicción multiagente (sin ego) sobre un frame ETH/UCY.

    Todos los peatones se dibujan con el mismo estilo. El futuro seleccionado
    es una hipótesis para la escena completa, NO un peatón seleccionado.

    `prediction_vis` y `reference_agent_index` se mantienen solamente para
    conservar compatibilidad con las llamadas existentes; no resaltan agentes.
    """
    agents_world = np.asarray(agents_world)
    future_world = np.asarray(future_world)
    selected_prediction_world = np.asarray(selected_prediction_world)
    mask = np.asarray(agent_mask, dtype=bool).reshape(-1)
    valid_indices = np.flatnonzero(mask)

    if valid_indices.size == 0:
        raise ValueError("La muestra prediction-only no contiene agentes válidos.")

    num_agents = len(mask)
    for name, values in (
        ("agents_world", agents_world),
        ("future_world", future_world),
        ("selected_prediction_world", selected_prediction_world),
    ):
        if values.ndim != 3 or values.shape[0] != num_agents or values.shape[-1] < 2:
            raise ValueError(f"{name} tiene forma incompatible: {values.shape}")

    fig, ax = plt.subplots(figsize=(12, 9))
    ax.imshow(frame)

    # Mostrar todas las hipótesis del VAE como trazos secundarios, sin ego.
    if (
        predictor_type == "PredictorVAE"
        and show_all_samples
        and all_predictions_world is not None
    ):
        all_predictions_world = np.asarray(all_predictions_world)
        if all_predictions_world.ndim != 4 or all_predictions_world.shape[1] != num_agents:
            raise ValueError(
                "all_predictions_world debe tener forma (K, A, T, 2); "
                f"recibido {all_predictions_world.shape}"
            )
        K = all_predictions_world.shape[0]
        cmap = plt.cm.turbo
        for k in range(K):
            color = cmap(k / max(K - 1, 1))
            for a in valid_indices:
                pred = all_predictions_world[k, a, :, :2]
                if not np.isfinite(pred).all():
                    continue
                plot_line(
                    ax, world_to_image(pred, H), color=color,
                    linewidth=1.2, alpha=0.45, zorder=7,
                )

    # Una única leyenda para toda la escena: no hay ego ni agente REF.
    for n, a in enumerate(valid_indices):
        hist = agents_world[a, :, :2]
        gt = future_world[a, :, :2]
        pred = selected_prediction_world[a, :, :2]

        hist_img = world_to_image(hist, H)
        gt_img = world_to_image(gt, H)
        pred_img = world_to_image(pred, H)

        plot_line(
            ax, hist_img, color="white", linewidth=1.8, alpha=0.85,
            label="Historial observado" if n == 0 else None, zorder=10,
        )
        plot_line(
            ax, gt_img, color="lime", linewidth=1.8, alpha=0.9,
            linestyle="--", label="Trayectoria real (GT)" if n == 0 else None,
            zorder=11,
        )
        plot_line(
            ax, pred_img, color="cyan", linewidth=2.0, alpha=0.95,
            label="Predicción (modo seleccionado)" if n == 0 else None,
            zorder=12,
        )

        current = hist_img[-1]
        ax.scatter(
            current[0], current[1], s=70, color="cyan",
            edgecolor="black", linewidth=1.3, zorder=14,
        )
        text_label = (
            f"P{int(agent_ids[a])}" if agent_ids is not None else f"A{a}"
        )
        ax.text(
            current[0] + 5, current[1] - 5, text_label,
            color="cyan", fontsize=9, fontweight="bold", zorder=15,
        )

    height, width = frame.shape[:2]
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=12)
    ax.legend(loc="upper right", fontsize=9, framealpha=0.9)
    plt.tight_layout()

    if save_path:
        directory = os.path.dirname(save_path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight", pad_inches=0.05)
        print(f"\n[OK] Figura guardada:\n{save_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)

# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    # ========================================================
    # Files / model
    # ========================================================

    parser.add_argument(
        "--test_set",
        default=None,
    )

    parser.add_argument(
        "--scene_root",
        default=None,
    )

    parser.add_argument(
        "--scene",
        type=str,
        choices=SCENE_NAMES,
        default=None,
        help=(
            "Escena ETH-UCY. "
            "Si se especifica, scene_root "
            "se construye automáticamente."
        ),
    )

    parser.add_argument(
        "--model_path",
        required=True,
    )

    parser.add_argument(
        "--predictor",
        choices=[
            "Predictor",
            "PredictorVAE",
        ],
        required=True,
    )

    parser.add_argument(
        "--task",
        choices=[
            "joint",
            "vanilla",
            "prediction",
        ],
        default="joint",
    )

    parser.add_argument(
        "--num_modes",
        type=int,
        default=20,
        help=(
            "Número de modos del Predictor estándar. "
            "Debe coincidir con el checkpoint."
        ),
    )

    parser.add_argument(
        "--predict_positions",
        action="store_true",
    )
    parser.add_argument(
        "--output_name",
        type=str,
        default=None,
        help="Nombre base para la imagen guardada."
    )
    # ========================================================
    # Prediction-only visualization
    # ========================================================

    parser.add_argument(
        "--prediction_vis",
        choices=[
            "all",
            "ego",
        ],
        default="all",
        help=(
            "Solo task=prediction. "
            "'all': todos los agentes. "
            "'ego': resalta un agente de referencia."
        ),
    )

    parser.add_argument(
        "--prediction_reference_agent",
        type=int,
        default=None,
        help=(
            "Índice A del agente a resaltar. "
            "Si se omite se usa el primer agente válido."
        ),
    )

    parser.add_argument(
        "--prediction_reference_pid",
        type=int,
        default=None,
        help=(
            "PID real a resaltar si el NPZ incluye agent_ids. "
            "Tiene prioridad sobre prediction_reference_agent."
        ),
    )

    # ========================================================
    # Samples
    # ========================================================

    parser.add_argument(
        "--sample_idx",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--sample_indices",
        type=int,
        nargs="+",
        default=None,
    )

    parser.add_argument(
        "--device",
        default=(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        ),
    )

    parser.add_argument(
        "--kinematic_model",
        choices=[
            "ddr",
            "bicycle",
        ],
        default="ddr",
    )

    parser.add_argument(
        "--standard_topk",
        type=int,
        default=1,
        help=(
            "Solo Predictor estándar en task=prediction. "
            "Número de modos con mayor score a guardar en imágenes separadas."
        ),
    )

    # ========================================================
    # Planner
    # ========================================================

    parser.add_argument(
        "--use_planning",
        action="store_true",
    )

    parser.add_argument(
        "--planner_all_samples",
        action="store_true",
        help=(
            "Solo Joint + PredictorVAE."
        ),
    )

    parser.add_argument(
        "--max_speed",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--obstacle_margin",
        type=float,
        default=0.35,
    )

    # ========================================================
    # Map visualization
    # ========================================================

    parser.add_argument(
        "--show_map_segments",
        action="store_true",
    )

    parser.add_argument(
        "--show_radius",
        action="store_true",
    )

    parser.add_argument(
        "--show_attention",
        action="store_true",
    )

    # ========================================================
    # VAE
    # ========================================================

    parser.add_argument(
        "--vae_num_samples",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--vae_prior",
        choices=[
            "fixed",
            "learned",
        ],
        default="learned",
    )

    parser.add_argument(
        "--vae_select_mode",
        choices=[
            "first",
            "mean_of_k",
            "best_of_k",
        ],
        default="first",
    )

    parser.add_argument(
        "--hide_vae_samples",
        action="store_true",
    )

    # ========================================================
    # Map
    # ========================================================

    parser.add_argument(
        "--use_map",
        action="store_true",
    )

    parser.add_argument(
        "--map_root",
        default="mapa",
    )

    parser.add_argument(
        "--map_radius",
        type=float,
        default=7.0,
    )

    parser.add_argument(
        "--map_max_segments",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--map_prefilter_margin",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--contextual_cost_weights",
        action="store_true",
    )

    parser.add_argument(
        "--dataset",
        type=str,
        default="eth_ucy",
        choices=[
            "eth_ucy",
            "thor_magni",
        ],
    )

    # ========================================================
    # Video / output
    # ========================================================

    parser.add_argument(
        "--video_offset",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--save_raw_frame",
        action="store_true",
    )

    parser.add_argument(
        "--show",
        action="store_true",
    )

    parser.add_argument(
        "--output",
        default="result.pdf",
    )

    args = parser.parse_args()

    # ========================================================
    # Validate task options
    # ========================================================

    if args.task == "prediction":

        if args.use_planning:

            raise ValueError(
                "task=prediction no usa planner."
            )

        if args.use_map:

            raise ValueError(
                "task=prediction no usa mapa."
            )

        if args.show_attention:

            raise ValueError(
                "task=prediction no tiene "
                "atención de mapa."
            )

        if (
            args.show_map_segments
            or args.show_radius
        ):

            raise ValueError(
                "task=prediction no usa "
                "mapa/radio local."
            )

    if args.planner_all_samples:

        if (
            args.predictor
            != "PredictorVAE"
        ):

            raise ValueError(
                "--planner_all_samples "
                "requiere PredictorVAE."
            )

        if args.task != "joint":

            raise ValueError(
                "--planner_all_samples "
                "solo está definido para Joint."
            )

        # if not args.use_planning:

        #     raise ValueError(
        #         "--planner_all_samples "
        #         "requiere --use_planning."
        #     )

    if (
        args.show_attention
        and not args.use_map
    ):

        raise ValueError(
            "--show_attention requiere --use_map."
        )

    if (
        args.show_map_segments
        and not args.use_map
    ):

        raise ValueError(
            "--show_map_segments requiere --use_map."
        )

    if args.show_attention:

        args.show_map_segments = True

    # ========================================================
    # Scene paths
    # ========================================================

    if args.scene is not None:

        expected_scene_id = (
            SCENE_CONFIG[
                args.scene
            ]["scene_id"]
        )

        if args.scene_root is None:

            args.scene_root = (
                os.path.abspath(
                    os.path.join(
                        PROJECT_ROOT,
                        "..",
                        "datasets",
                        args.scene,
                    )
                )
            )

        if args.test_set is None:

            # Para Joint/Vanilla esta es tu ruta tradicional.
            #
            # Para Prediction, como el NPZ scene-centric
            # puede estar en otro directorio, es preferible
            # pasar --test_set explícitamente.
            args.test_set = (
                os.path.join(
                    PROJECT_ROOT,
                    "data",
                    args.scene,
                    "test",
                    "data.npz",
                )
            )

        if args.video_offset is None:

            args.video_offset = (
                SCENE_CONFIG[
                    args.scene
                ]["video_offset"]
            )

    else:

        expected_scene_id = None

        if args.test_set is None:

            raise ValueError(
                "Debes proporcionar "
                "--scene o --test_set."
            )

        if args.scene_root is None:

            raise ValueError(
                "Debes proporcionar "
                "--scene o --scene_root."
            )

    if args.video_offset is None:

        args.video_offset = -1

    # ========================================================
    # Samples
    # ========================================================

    if args.sample_indices is not None:

        sample_indices = (
            args.sample_indices
        )

    elif args.sample_idx is not None:

        sample_indices = [
            args.sample_idx
        ]

    else:

        raise ValueError(
            "Debes proporcionar "
            "--sample_idx o --sample_indices."
        )

    print(
        "\n========================================"
    )

    print(
        "CONFIGURACIÓN"
    )

    print(
        "========================================"
    )

    print(
        "task      :",
        args.task,
    )

    print(
        "predictor :",
        args.predictor,
    )

    print(
        "samples   :",
        sample_indices,
    )

    device = torch.device(
        args.device
    )

    # ========================================================
    # Load NPZ
    # ========================================================

    raw = np.load(
        args.test_set,
        allow_pickle=False,
    )

    print(
        "\n========================================"
    )

    print(
        "NPZ"
    )

    print(
        "========================================"
    )

    print(
        "keys:",
        raw.files,
    )

    # --------------------------------------------------------
    # PredictionData structure
    # --------------------------------------------------------

    if args.task == "prediction":

        required = [

            "agents",

            "future_agents",

            "agent_mask",

            "scene_id",

            "center_frame",
        ]

        for key in required:

            if key not in raw.files:

                raise KeyError(
                    "task=prediction requiere "
                    f"'{key}' para video. "
                    f"Keys encontradas: {raw.files}"
                )

        num_samples_total = (
            raw[
                "agents"
            ].shape[
                0
            ]
        )

    # --------------------------------------------------------
    # DrivingData structure
    # --------------------------------------------------------

    else:

        required = [

            "ego",

            "neighbors",

            "gt_future_states",

            "scene_id",

            "center_frame",
        ]

        for key in required:

            if key not in raw.files:

                raise KeyError(
                    f"task={args.task} requiere "
                    f"'{key}'. Keys: {raw.files}"
                )

        num_samples_total = (
            raw[
                "ego"
            ].shape[
                0
            ]
        )

    print(
        "N samples:",
        num_samples_total,
    )

    # ========================================================
    # Scene check
    # ========================================================

    if expected_scene_id is not None:

        scene_ids_present = (
            np.unique(
                raw[
                    "scene_id"
                ]
            )
        )

        print(
            "scene_id encontrados:",
            scene_ids_present,
        )

        if not np.all(
            scene_ids_present
            == expected_scene_id
        ):

            raise ValueError(
                f"El archivo para {args.scene} "
                "debería contener "
                f"scene_id={expected_scene_id}, "
                f"pero contiene {scene_ids_present}."
            )

    # ========================================================
    # Video / H
    # ========================================================

    video_path = (
        os.path.join(
            args.scene_root,
            "video.avi",
        )
    )

    info = get_video_info(
        video_path
    )

    print(
        "\n========================================"
    )

    print(
        "VIDEO"
    )

    print(
        "========================================"
    )

    print(
        f"FPS        : {info['fps']}"
    )

    print(
        f"Frames     : {info['n_frames']}"
    )

    print(
        f"Duration   : {info['duration']:.3f} s"
    )

    print(
        f"Resolution : "
        f"{info['width']} x {info['height']}"
    )

    H = load_scene_homography(
        args.scene_root,
        info,
    )

    # ========================================================
    # Dataset
    # ========================================================

    if args.task == "prediction":

        dataset = PredictionData(
            args.test_set
        )

    else:

        dataset = DrivingData(

            args.test_set,

            ego_frame=True,

            use_map=args.use_map,

            map_root=args.map_root,

            map_radius=
                args.map_radius,

            map_max_segments=
                args.map_max_segments,

            prefilter_margin=
                args.map_prefilter_margin,

            dataset=
                args.dataset,
        )

    # ========================================================
    # Model
    # ========================================================

    model = load_model(
        args,
        device,
    )

    # ========================================================
    # Planner
    # ========================================================

    planner = None

    if (
        args.use_planning
        and args.task
        in {
            "joint",
            "vanilla",
        }
    ):

        planner = MotionPlanner(

            trajectory_len=12,

            device=
                args.device,

            test=True,

            dt=0.4,

            safety_distance=0.5,

            max_speed=
                args.max_speed,

            use_map=
                args.use_map,

            map_max_segments=
                args.map_max_segments,

            obstacle_margin=
                args.obstacle_margin,

            kinematic_model=
                args.kinematic_model,

            planner_all_samples=
                args.planner_all_samples,

            num_prediction_samples=
                args.vae_num_samples,

            use_pedestrian_cost=(
                args.task
                == "joint"
            ),
        )

    # ========================================================
    # Output
    # ========================================================

    if args.output_name is not None:

        output_base = args.output_name
        output_ext = ".pdf"

    else:

        output_base, output_ext = (
            os.path.splitext(
                args.output
            )
        )

        if output_ext == "":
            output_ext = ".pdf"

    # ========================================================
    # Process samples
    # ========================================================

    for idx in (
        sample_indices
    ):

        print(
            "\n"
        )

        print(
            "=" * 70
        )

        print(
            f"PROCESSING SAMPLE {idx}"
        )

        print(
            "=" * 70
        )

        if not (
            0
            <= idx
            < num_samples_total
        ):

            print(
                f"[WARN] sample_idx={idx} "
                "fuera de rango. "
                f"N={num_samples_total}"
            )

            continue

        # ====================================================
        # Shared metadata
        # ====================================================

        scene_id = int(
            raw[
                "scene_id"
            ][
                idx
            ]
        )

        center_frame = int(
            raw[
                "center_frame"
            ][
                idx
            ]
        )

        scene_name = (
            SCENE_NAMES[
                scene_id
            ]
        )

        print(
            f"scene_name   : "
            f"{scene_name}"
        )

        print(
            f"center_frame : "
            f"{center_frame}"
        )

        # ====================================================
        # Video frame
        # ====================================================

        (
            frame,
            video_idx,
            time_seconds,
        ) = get_video_frame(

            video_path,

            center_frame,

            offset=
                args.video_offset,
        )

        print(
            f"OpenCV frame : "
            f"{video_idx}"
        )

        print(
            f"Video time   : "
            f"{time_seconds:.2f}s"
        )

        sample_output = (
            f"{output_base}"
            f"_sample_{idx}"
            f"{output_ext}"
        )

        raw_frame_path = (
            f"{output_base}"
            f"_sample_{idx}"
            f"_raw_frame.png"
        )

        if args.save_raw_frame:

            raw_dir = (
                os.path.dirname(
                    raw_frame_path
                )
            )

            if raw_dir:

                os.makedirs(
                    raw_dir,
                    exist_ok=True,
                )

            cv2.imwrite(

                raw_frame_path,

                cv2.cvtColor(
                    frame,
                    cv2.COLOR_RGB2BGR,
                ),
            )

        # ====================================================
        # PREDICTION-ONLY
        # ====================================================

        if args.task == "prediction":

            # -----------------------------------------------
            # World arrays from raw NPZ
            # -----------------------------------------------

            agents_world = (

                raw[
                    "agents"
                ][
                    idx,
                    ...,
                    :6
                ]

                .astype(
                    np.float32
                )
            )

            future_world = (

                raw[
                    "future_agents"
                ][
                    idx
                ]

                .astype(
                    np.float32
                )
            )

            agent_mask_np = (

                raw[
                    "agent_mask"
                ][
                    idx
                ]

                .astype(
                    bool
                )
            )

            agent_ids = (

                raw[
                    "agent_ids"
                ][
                    idx
                ]

                if (
                    "agent_ids"
                    in raw.files
                )

                else None
            )

            # -----------------------------------------------
            # Model tensors
            # -----------------------------------------------

            sample = (
                dataset[
                    idx
                ]
            )
            if args.use_map:

                print("\n========== MAP INPUT DEBUG ==========")

                print("Map root:", args.map_root)

                print("Map file:", os.path.join(
                    args.map_root,
                    scene_name,
                    "obstacles.txt"
                ))

                print("Map file exists:", os.path.isfile(
                    os.path.join(
                        args.map_root,
                        scene_name,
                        "obstacles.txt"
                    )
                ))

                print("Segments shape:", tuple(sample[3].shape))
                print("Valid segments:", int(sample[4].sum().item()))

                print("=====================================\n")

            agents = (

                sample[
                    0
                ]

                .unsqueeze(
                    0
                )

                .to(
                    device
                )
            )

            future = (

                sample[
                    1
                ]

                .unsqueeze(
                    0
                )

                .to(
                    device
                )
            )

            agent_mask = (

                sample[
                    2
                ]

                .unsqueeze(
                    0
                )

                .to(
                    device
                )
            )

            # -----------------------------------------------
            # Inference
            # -----------------------------------------------

            if (
                args.predictor
                == "Predictor"
            ):

                result = (
                    inference_prediction_standard(
                        model,
                        agents,
                        agent_mask,
                    )
                )

            else:

                result = (
                    inference_prediction_vae(
                        model,
                        agents,
                        future,
                        agent_mask,
                        num_samples=(
                            args.vae_num_samples
                        ),
                        prior=(
                            args.vae_prior
                        ),
                        selection=(
                            args.vae_select_mode
                        ),
                    )
                )

            selected_prediction_world = (

                result[
                    "selected_prediction"
                ][
                    0
                ]

                .detach()

                .cpu()

                .numpy()
            )

            all_predictions_world = (

                result[
                    "all_predictions"
                ][
                    0
                ]

                .detach()

                .cpu()

                .numpy()
            )

            # -----------------------------------------------
            # Reference agent
            # -----------------------------------------------

            reference_agent_index = (
                args.prediction_reference_agent
            )

            # PID has priority.
            if (
                args.prediction_reference_pid
                is not None
            ):

                if agent_ids is None:

                    raise ValueError(
                        "--prediction_reference_pid "
                        "requiere agent_ids en el NPZ."
                    )

                matches = (
                    np.where(
                        np.asarray(
                            agent_ids
                        )
                        == (
                            args.prediction_reference_pid
                        )
                    )[
                        0
                    ]
                )

                matches = [

                    int(
                        m
                    )

                    for m in matches

                    if (
                        agent_mask_np[
                            int(
                                m
                            )
                        ]
                    )
                ]

                if not matches:

                    raise ValueError(
                        "PID "
                        f"{args.prediction_reference_pid} "
                        "no aparece como agente válido "
                        f"en sample {idx}."
                    )

                reference_agent_index = (
                    matches[
                        0
                    ]
                )

            if (
                reference_agent_index
                is None
            ):

                valid_idx = (
                    np.flatnonzero(
                        agent_mask_np
                    )
                )

                if (
                    valid_idx.size
                    == 0
                ):

                    raise ValueError(
                        "No hay agentes válidos "
                        "en la muestra."
                    )

                reference_agent_index = (
                    int(
                        valid_idx[
                            0
                        ]
                    )
                )

            if not (
                0
                <= reference_agent_index
                < len(
                    agent_mask_np
                )
            ):

                raise ValueError(
                    "prediction_reference_agent "
                    "fuera de rango."
                )

            if not agent_mask_np[
                reference_agent_index
            ]:

                raise ValueError(
                    "El agente de referencia "
                    "corresponde a padding."
                )

            print(
                "\n--- Prediction-only ---"
            )

            print(
                "valid agents        :",
                int(
                    agent_mask_np.sum()
                ),
            )

            print(
                "selected mode/sample:",
                result[
                    "selected_idx"
                ],
            )

            print(
                "reference agent idx :",
                reference_agent_index,
            )

            if agent_ids is not None:

                print(
                    "reference PID       :",
                    int(
                        agent_ids[
                            reference_agent_index
                        ]
                    ),
                )

            title = (

                f"{scene_name} | "

                f"prediction | "

                f"{args.predictor} | "

                f"sample={idx} | "

                f"agents="
                f"{int(agent_mask_np.sum())} | "

                f"frame={center_frame} | "

                f"t={time_seconds:.2f}s"
            )

            # ============================================================
            # STANDARD PREDICTOR: TOP-K MODES EN FIGURAS SEPARADAS
            # ============================================================

            if (
                args.predictor == "Predictor"
                and args.standard_topk > 1
            ):

                scores = (
                    result["scores"][0]
                    .detach()
                    .cpu()
                )
                probabilities = torch.softmax(
                    scores,
                    dim=0,
                )

                all_predictions = (
                    result["all_predictions"][0]
                    .detach()
                    .cpu()
                    .numpy()
                )
                # (M, A, T, 2)

                k = min(
                    args.standard_topk,
                    len(scores),
                )

                topk_scores, topk_indices = torch.topk(
                    scores,
                    k=k,
                    largest=True,
                    sorted=True,
                )

                topk_probabilities = probabilities[
                    topk_indices
                ]

                print("\n--- STANDARD TOP-K ---")

                for rank in range(k):

                    mode_idx = int(
                        topk_indices[rank].item()
                    )
                    mode_probability = float(
                        topk_probabilities[rank].item()
                    )

                    mode_score = float(
                        topk_scores[rank].item()
                    )

                    print(
                        f"Top-{rank + 1}: "
                        f"mode={mode_idx}, "
                        f"score={mode_score:.6f}, "
                        f"prob={mode_probability:.4f}"
                    )

                    # Predicción correspondiente a ESTE modo
                    prediction_mode_world = (
                        all_predictions[
                            mode_idx
                        ]
                    )
                    # (A,T,2)

                    # Nombre distinto para cada imagen
                    rank_output = (
                        f"{output_base}"
                        f"_sample_{idx}"
                        f"_top{rank + 1}"
                        f"_mode{mode_idx}"
                        f"{output_ext}"
                    )

                    rank_title = (
                        f"{scene_name} | "
                        f"prediction | "
                        f"Predictor | "
                        f"sample={idx} | "
                        f"Top-{rank + 1} | "
                        f"mode={mode_idx} | "
                        f"prob={mode_probability * 100:.1f}% | "
                        f"agents={int(agent_mask_np.sum())} | "
                        f"frame={center_frame} | "
                        f"t={time_seconds:.2f}s"
                    )

                    plot_prediction_sample(
                        frame=frame,
                        H=H,

                        agents_world=
                            agents_world,

                        future_world=
                            future_world,

                        agent_mask=
                            agent_mask_np,

                        selected_prediction_world=
                            prediction_mode_world,

                        # IMPORTANTE:
                        # No mostrar todos los modos juntos.
                        all_predictions_world=None,

                        predictor_type=
                            args.predictor,

                        prediction_vis=
                            args.prediction_vis,

                        reference_agent_index=
                            reference_agent_index,

                        agent_ids=
                            agent_ids,

                        show_all_samples=False,

                        title=
                            rank_title,

                        save_path=
                            rank_output,

                        show=
                            args.show,
                    )

            # ============================================================
            # VAE o Standard normal (Top-1 solamente)
            # ============================================================

            else:

                plot_prediction_sample(

                    frame=
                        frame,

                    H=
                        H,

                    agents_world=
                        agents_world,

                    future_world=
                        future_world,

                    agent_mask=
                        agent_mask_np,

                    selected_prediction_world=
                        selected_prediction_world,

                    all_predictions_world=
                        all_predictions_world,

                    predictor_type=
                        args.predictor,

                    prediction_vis=
                        args.prediction_vis,

                    reference_agent_index=
                        reference_agent_index,

                    agent_ids=
                        agent_ids,

                    show_all_samples=(
                        not args.hide_vae_samples
                    ),

                    title=
                        title,

                    save_path=
                        sample_output,

                    show=
                        args.show,
                )

            print(
                f"[OK] Sample {idx} terminado."
            )

            continue

        # ====================================================
        # JOINT / VANILLA raw world coordinates
        # ====================================================

        ego_pid = (

            int(
                raw[
                    "ego_pid"
                ][
                    idx
                ]
            )

            if (
                "ego_pid"
                in raw.files
            )

            else -1
        )

        ego_hist_world = (

            raw[
                "ego"
            ][
                idx,
                :,
                :2
            ]

            .astype(
                np.float32
            )
        )

        ego_gt_world = (

            raw[
                "gt_future_states"
            ][
                idx,
                0,
                :,
                :2
            ]

            .astype(
                np.float32
            )
        )

        neighbor_hist_world = (

            raw[
                "neighbors"
            ][
                idx,
                :,
                :,
                :2
            ]

            .astype(
                np.float32
            )
        )

        neighbor_gt_world = (

            raw[
                "gt_future_states"
            ][
                idx,
                1:,
                :,
                :2
            ]

            .astype(
                np.float32
            )
        )

        neighbor_valid = (

            raw[
                "neighbors"
            ][
                idx,
                :,
                -1,
                6
            ]

            > 0
        )

        ego_center_world = (
            ego_hist_world[
                -1
            ].copy()
        )

        heading = (
            estimate_heading_from_ego_history(
                ego_hist_world
            )
        )

        # ====================================================
        # Homography debug
        # ====================================================

        current_pixel = (
            world_to_image(
                ego_center_world[
                    None
                ],
                H,
            )[
                0
            ]
        )

        print(
            "\n--- Homography ego ---"
        )

        print(
            "World :",
            ego_center_world,
        )

        print(
            "Pixel :",
            current_pixel,
        )

        # ====================================================
        # DrivingData
        # ====================================================

        sample = (
            dataset[
                idx
            ]
        )

        ego = (

            sample[
                0
            ]

            .unsqueeze(
                0
            )

            .to(
                device
            )
        )

        neighbors = (

            sample[
                1
            ]

            .unsqueeze(
                0
            )

            .to(
                device
            )
        )

        gt = (

            sample[
                2
            ]

            .unsqueeze(
                0
            )

            .to(
                device
            )
        )

        map_segments = None
        map_mask = None
        map_ego_center_world = None
        map_heading = None

        if args.use_map:

            map_segments = (

                sample[
                    3
                ]

                .unsqueeze(
                    0
                )

                .to(
                    device
                )
            )

            map_mask = (

                sample[
                    4
                ]

                .unsqueeze(
                    0
                )

                .to(
                    device
                )
            )

            map_ego_center_world = (

                sample[
                    5
                ]

                .detach()

                .cpu()

                .numpy()

                .astype(
                    np.float32
                )
            )

            map_heading = float(

                sample[
                    6
                ]

                .detach()

                .cpu()

                .reshape(
                    -1
                )[
                    0
                ]

                .item()
            )

        # ====================================================
        # Inference
        # ====================================================

        return_attn = bool(
            args.show_attention
        )

        if (
            args.predictor
            == "Predictor"
        ):

            result = (
                inference_standard(

                    model,

                    ego,

                    neighbors,

                    map_segments,

                    map_mask,

                    args.kinematic_model,

                    task=
                        args.task,

                    return_attn=
                        return_attn,
                )
            )

        else:

            result = (
                inference_vae(

                    model,

                    ego,

                    neighbors,

                    gt,

                    map_segments,

                    map_mask,

                    args.kinematic_model,

                    args.vae_num_samples,

                    args.vae_prior,

                    args.vae_select_mode,

                    task=
                        args.task,

                    return_attn=
                        return_attn,
                )
            )

        print(
            "\n--- Model ---"
        )

        print(
            f"Task                : "
            f"{args.task}"
        )

        print(
            f"Predictor           : "
            f"{args.predictor}"
        )

        print(
            f"Selected mode       : "
            f"{result['selected_idx']}"
        )

        print(
            f"Use planning        : "
            f"{args.use_planning}"
        )

        print(
            f"Planner all samples : "
            f"{args.planner_all_samples}"
        )

        print(
            f"Use map             : "
            f"{args.use_map}"
        )

        # ====================================================
        # Planner init
        # ====================================================

        current_state = (
            make_current_state(
                ego,
                neighbors,
            )
        )

        if args.planner_all_samples:

            plans_all = (
                result[
                    "plans"
                ]
            )

            predictions_all = (
                result[
                    "predictions_all"
                ]
            )

            weights_all = (
                result[
                    "cost_weights"
                ]
            )

            plan_control_init = (
                plans_all.mean(
                    dim=1
                )
            )

            prediction_init = (
                predictions_all
            )

            weights_init = (

                weights_all[
                    :,
                    0
                ]

                if (
                    weights_all.dim()
                    == 3
                )

                else weights_all
            )

        else:

            plan_control_init = (
                result[
                    "selected_controls"
                ]
            )

            prediction_init = (
                result[
                    "neighbor_prediction"
                ]
            )

            weights_init = (
                result[
                    "selected_weights"
                ]
            )

        # ====================================================
        # Planning
        # ====================================================

        if args.use_planning:

            (
                final_plan_traj,
                final_control,
            ) = apply_planning_single(

                plan_control_init=
                    plan_control_init,

                prediction_init=
                    prediction_init,

                cost_function_weights_init=
                    weights_init,

                ego=
                    ego,

                current_state=
                    current_state,

                planner=
                    planner,

                ground_truth=
                    gt,

                kinematic_model_name=
                    args.kinematic_model,

                task=
                    args.task,

                T=12,

                map_segments=
                    map_segments,

                map_mask=
                    map_mask,
            )

            ego_pred_local = (

                final_plan_traj[
                    0,
                    :,
                    :2
                ]

                .detach()

                .cpu()

                .numpy()
            )

        else:

            ego_pred_local = (

                result[
                    "ego_prediction"
                ][
                    0
                ]

                .detach()

                .cpu()

                .numpy()
            )

        # ====================================================
        # Neighbor predictions
        # ====================================================

        neighbor_pred_local = None

        if args.task == "joint":

            if args.planner_all_samples:

                neighbor_pred_local = (

                    result[
                        "predictions_all"
                    ][
                        0
                    ]

                    .mean(
                        dim=0
                    )

                    .detach()

                    .cpu()

                    .numpy()
                )

            elif (
                result[
                    "neighbor_prediction"
                ]
                is not None
            ):

                neighbor_pred_local = (

                    result[
                        "neighbor_prediction"
                    ][
                        0
                    ]

                    .detach()

                    .cpu()

                    .numpy()
                )

        # ====================================================
        # Ego-frame -> world
        # ====================================================

        ego_pred_world = (
            ego_to_world(
                ego_pred_local,
                ego_center_world,
                heading,
            )
        )

        neighbor_pred_world = None

        if (
            neighbor_pred_local
            is not None
        ):

            neighbor_pred_world = (
                ego_to_world(
                    neighbor_pred_local,
                    ego_center_world,
                    heading,
                )
            )

        ego_samples_world = None
        neighbor_samples_world = None

        if (
            result[
                "all_ego_predictions"
            ]
            is not None
        ):

            local = (

                result[
                    "all_ego_predictions"
                ][
                    0
                ]

                .detach()

                .cpu()

                .numpy()
            )

            ego_samples_world = (
                ego_to_world(
                    local,
                    ego_center_world,
                    heading,
                )
            )

            print(
                "VAE ego samples       :",
                ego_samples_world.shape[
                    0
                ],
            )

        if (
            result[
                "all_neighbor_predictions"
            ]
            is not None
        ):

            local = (

                result[
                    "all_neighbor_predictions"
                ][
                    0
                ]

                .detach()

                .cpu()

                .numpy()
            )

            neighbor_samples_world = (
                ego_to_world(
                    local,
                    ego_center_world,
                    heading,
                )
            )

            print(
                "VAE neighbor samples  :",
                neighbor_samples_world.shape,
            )

        # ====================================================
        # Map / heatmap
        # ====================================================

        map_segments_img = None
        map_mask_np = None
        attn_ego = None

        if (
            args.use_map
            and map_segments is not None
            and map_mask is not None
        ):

            seg_ego = (

                map_segments[
                    0
                ]

                .detach()

                .cpu()

                .numpy()

                .astype(
                    np.float32
                )
            )

            map_mask_np = (

                map_mask[
                    0
                ]

                .detach()

                .cpu()

                .numpy()

                .astype(
                    bool
                )
            )

            seg_world = (
                segs_ego_to_world(
                    seg_ego,
                    map_ego_center_world,
                    map_heading,
                )
            )

            map_segments_img = (
                map_segments_world_to_image(
                    seg_world,
                    H,
                )
            )

            print(
                "\n--- MAP DEBUG ---"
            )

            print(
                "valid segments:",
                int(
                    map_mask_np.sum()
                ),
            )

            if args.show_attention:

                attn_ego = (
                    extract_ego_attention(
                        result.get(
                            "attn_w",
                            None,
                        )
                    )
                )

                if (
                    attn_ego
                    is None
                ):

                    print(
                        "[WARN] No se obtuvo "
                        "atención compatible; "
                        "se dibujarán segmentos "
                        "sin heatmap."
                    )

        # ====================================================
        # Cost weights
        # ====================================================

        if weights_init is not None:

            w0 = (

                weights_init[
                    0
                ]

                .detach()

                .cpu()

                .numpy()
            )

            names = [

                "acc",

                "jerk",

                "omega",

                "omega_change",

                "collision",

                "speed_limit",

                "endpoint_goal",
            ]

            if (
                args.use_map
                and len(
                    w0
                )
                >= 8
            ):

                names.append(
                    "obstacle"
                )

            print(
                "\n--- Cost weights usados ---"
            )

            for (
                name,
                value,
            ) in zip(
                names,
                w0,
            ):

                suffix_name = (

                    " (unused Vanilla)"

                    if (
                        args.task
                        == "vanilla"
                        and name
                        == "collision"
                    )

                    else ""
                )

                print(
                    f"{name:15s}: "
                    f"{float(value):.6f}"
                    f"{suffix_name}"
                )

        # ====================================================
        # Title + plot
        # ====================================================

        title = (

            f"{scene_name} | "

            f"{args.task} | "

            f"{args.predictor} | "

            f"sample={idx} | "

            f"ped={ego_pid} | "

            f"neighbors="
            f"{int(neighbor_valid.sum())} | "

            f"frame={center_frame} | "

            f"t={time_seconds:.2f}s"
        )

        plot_sample(

            frame=
                frame,

            H=
                H,

            ego_hist_world=
                ego_hist_world,

            ego_gt_world=
                ego_gt_world,

            neighbor_hist_world=
                neighbor_hist_world,

            neighbor_gt_world=
                neighbor_gt_world,

            neighbor_valid=
                neighbor_valid,

            ego_pred_world=
                ego_pred_world,

            neighbor_pred_world=
                neighbor_pred_world,

            task=
                args.task,

            ego_samples_world=
                ego_samples_world,

            neighbor_samples_world=
                neighbor_samples_world,

            show_vae_samples=(
                not args.hide_vae_samples
            ),

            planner_all_samples=
                args.planner_all_samples,

            use_planning=
                args.use_planning,

            map_segments_img=
                map_segments_img,

            map_mask=
                map_mask_np,

            attn_ego=
                attn_ego,

            map_center_world=
                map_ego_center_world,

            map_radius=
                args.map_radius,

            show_map_segments=
                args.show_map_segments,

            show_attention=
                args.show_attention,

            show_radius=
                args.show_radius,

            title=
                title,

            save_path=
                sample_output,

            show=
                args.show,
        )

        print(
            f"[OK] Sample {idx} terminado."
        )

    print(
        "\n"
    )

    print(
        "=" * 70
    )

    print(
        "FIN"
    )

    print(
        "=" * 70
    )

    print(
        f"Se procesaron "
        f"{len(sample_indices)} "
        f"sample(s)."
    )


if __name__ == "__main__":

    main()
