import os
import argparse
import csv
from typing import Optional, Dict, List, Any

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

ETH_UCY_DATASETS = ["eth-hotel", "eth-univ", "ucy-zara01", "ucy-zara02", "ucy-univ"]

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

def print_npz_info(path: str):
    data = np.load(path, allow_pickle=False)
    print("Keys:", list(data.keys()))
    for k in data.files:
        arr = data[k]
        print(f"{k:20s} shape={arr.shape} dtype={arr.dtype}")
    return data
def detect_format(data):
    if "ego" in data and "neighbors" in data and "gt_future_states" in data:
        return "ego"

    if "agents" in data and "future_agents" in data and "agent_mask" in data:
        return "prediction"

    raise ValueError(
        "Formato NPZ no reconocido. "
        f"Keys encontradas: {list(data.keys())}"
    )

def rotation_matrix(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s],
                     [s,  c]], dtype=np.float32)


def to_ego_frame(xy: np.ndarray, origin: np.ndarray, R: Optional[np.ndarray]) -> np.ndarray:
    xy = np.asarray(xy, dtype=np.float32)
    origin = np.asarray(origin, dtype=np.float32)
    out = xy - origin
    if R is not None:
        out = out @ R.T
    return out


# ---------- Obstacles: exact parser + cache ----------

def load_obstacles_file(path: str) -> List[np.ndarray]:
    """
    Formato:
      - líneas: x y (float)
      - línea vacía separa obstáculos
    """
    if path is None or (not os.path.exists(path)):
        return []

    obstacles: List[np.ndarray] = []
    cur: List[List[float]] = []

    def flush():
        nonlocal cur
        if len(cur) >= 2:
            obstacles.append(np.asarray(cur, dtype=np.float32))
        cur = []

    with open(path, "r") as f:
        for raw in f:
            s = raw.strip()
            if s == "":
                flush()
                continue

            parts = s.replace(",", " ").split()
            if len(parts) < 2:
                flush()
                continue

            try:
                x = float(parts[0])
                y = float(parts[1])
            except ValueError:
                flush()
                continue

            cur.append([x, y])

    flush()
    return obstacles


def build_obstacle_cache(map_root: str, dataset: str = "eth_ucy") -> Dict[int, Dict[str, Any]]:
    cache: Dict[int, Dict[str, Any]] = {}

    scene_names = get_scene_names(dataset)

    for sid, scene_name in enumerate(scene_names):
        path = os.path.join(map_root, scene_name, "obstacles.txt")
        obs_list = load_obstacles_file(path)
        sizes = [o.shape[0] for o in obs_list]

        if len(obs_list) > 0:
            all_pts = np.concatenate(obs_list, axis=0).astype(np.float32)
            xmin, ymin = all_pts.min(axis=0)
            xmax, ymax = all_pts.max(axis=0)
            bbox = (float(xmin), float(xmax), float(ymin), float(ymax))
        else:
            bbox = None

        cache[sid] = {
            "scene_name": scene_name,
            "obstacles": obs_list,
            "bbox": bbox,
        }

        print(
            f"[obstacles] Scene {sid} ({scene_name}): "
            f"obstacles={len(obs_list)} sizes={sizes} bbox={bbox}"
        )

    return cache


def draw_obstacles(ax, obstacles_list: List[np.ndarray], origin, R, ego_frame: bool,
                   fill_black: bool = True, fill_alpha: float = 1.0):
    if not obstacles_list:
        return

    for poly in obstacles_list:
        pts = np.asarray(poly, dtype=np.float32)
        
        if ego_frame:
            pts = to_ego_frame(pts, origin, R)

        # cierre visual
        if pts.shape[0] >= 3 and np.linalg.norm(pts[0] - pts[-1]) > 1e-9:
            pts = np.vstack([pts, pts[0]])

        if fill_black and pts.shape[0] >= 3:
            ax.fill(pts[:, 0], pts[:, 1], color="black", alpha=fill_alpha, zorder=2)
            ax.plot(pts[:, 0], pts[:, 1], color="black", lw=1.2, alpha=1.0, zorder=2)
        else:
            ax.plot(pts[:, 0], pts[:, 1], color="black", lw=2.0, alpha=0.9, zorder=2)


# ---------- Plot sample ----------

def plot_sample(
    data,
    i: int,
    title: str = "",
    ego_frame: bool = True,
    rotate: bool = False,
    show_obstacles: bool = False,
    obstacle_cache: Optional[Dict[int, Dict[str, Any]]] = None,
    view_all_obstacles: bool = True,
    fig_w: float = 24.0,
    fig_h: float = 24.0,
    dpi: int = 160,
    save_path: Optional[str] = None,
    scene_names: Optional[List[str]] = None,
):
    ego       = data["ego"][i]
    neighbors = data["neighbors"][i]
    gt        = data["gt_future_states"][i]

    K       = neighbors.shape[0]
    obs_len = ego.shape[0]
    c       = obs_len - 1

    ego_obs_xy = ego[:, 0:2].astype(np.float32)
    ego_gt_xy  = gt[0, :, 0:2].astype(np.float32)

    neigh_valid  = neighbors[:, :, 6].sum(axis=1) > 0
    neigh_obs_xy = neighbors[:, :, 0:2].astype(np.float32)
    neigh_gt_xy  = gt[1:, :, 0:2].astype(np.float32)

    origin = ego_obs_xy[c].copy()
    R = None

    if ego_frame and rotate:
        if c >= 1:
            v = ego_obs_xy[c] - ego_obs_xy[c - 1]
        else:
            v = ego_gt_xy[0] - ego_obs_xy[c]
        norm = np.linalg.norm(v)
        if norm > 1e-6:
            v = v / norm
            theta = -np.arctan2(v[1], v[0])
            R = rotation_matrix(theta)

    if ego_frame:
        ego_obs_xy   = to_ego_frame(ego_obs_xy, origin, R)
        ego_gt_xy    = to_ego_frame(ego_gt_xy, origin, R)
        neigh_obs_xy = to_ego_frame(neigh_obs_xy, origin, R)
        neigh_gt_xy  = to_ego_frame(neigh_gt_xy, origin, R)

    plt.figure(figsize=(fig_w, fig_h), dpi=dpi)
    ax = plt.gca()
    # Iterar sobre los 4 bordes (arriba, abajo, izquierda, derecha)
    for spine in ax.spines.values():
        spine.set_linewidth(5.0)  # Cambia 2.0 por el grosor deseado
    # Obstáculos
    if show_obstacles and obstacle_cache is not None and "scene_id" in data:
        sid = int(data["scene_id"][i])
        entry = obstacle_cache.get(sid, {"obstacles": [], "bbox": None})
        obs = entry["obstacles"]
        draw_obstacles(ax, obs, origin=origin, R=R, ego_frame=ego_frame)

        if view_all_obstacles:
            ax.relim()
            ax.autoscale_view()
            ax.margins(0.05)

    ax.set_title(title or f"Sample {i}" + (" (ego-frame)" if ego_frame else ""))

    s_pt = 25
    s_center = 130
    lw = 4.0
    alpha_neigh = 0.6

    # Radio
    radius_m = 7.0
    center_xy = np.array([0.0, 0.0], dtype=np.float32) if ego_frame else ego_obs_xy[c]
    circle = Circle((float(center_xy[0]), float(center_xy[1])),
                    radius=radius_m, edgecolor="yellow", facecolor="yellow",
                    alpha=0.25, linewidth=1.5, zorder = 1)
    ax.add_patch(circle)

    # Vecinos
    for k in range(K):
        if not neigh_valid[k]:
            continue
        xy_obs = neigh_obs_xy[k]
        xy_gt = neigh_gt_xy[k]

        ax.scatter(xy_obs[:, 0], xy_obs[:, 1], s=s_pt, c="gray", alpha=alpha_neigh, zorder=5)
        ax.scatter(xy_gt[:, 0],  xy_gt[:, 1],  s=s_pt, c="blue", alpha=alpha_neigh, zorder=5)

        ax.plot(xy_obs[:, 0], xy_obs[:, 1], c="gray", linewidth=lw, alpha=0.35, zorder=5)
        ax.plot(xy_gt[:, 0],  xy_gt[:, 1],  c="blue", linewidth=lw, alpha=0.35, zorder=5)

        ax.plot([xy_obs[-1, 0], xy_gt[0, 0]],
                [xy_obs[-1, 1], xy_gt[0, 1]],
                c="blue", linewidth=lw, alpha=0.4, zorder=5)

        ax.scatter([xy_obs[c, 0]], [xy_obs[c, 1]], s=s_center, c="gray", alpha=1.0, zorder=6)

    # Ego
    ax.scatter(ego_obs_xy[:, 0], ego_obs_xy[:, 1], s=s_pt, c="red", label="ego past", zorder=7)
    ax.scatter(ego_gt_xy[:, 0],  ego_gt_xy[:, 1],  s=s_pt, c="green", label="ego future", zorder=7)

    ax.plot(ego_obs_xy[:, 0], ego_obs_xy[:, 1], c="red", linewidth=lw, zorder=7)
    ax.plot(ego_gt_xy[:, 0],  ego_gt_xy[:, 1],  c="green", linewidth=lw, zorder=7)

    ax.plot([ego_obs_xy[-1, 0], ego_gt_xy[0, 0]],
            [ego_obs_xy[-1, 1], ego_gt_xy[0, 1]],
            c="green", linewidth=lw, zorder=7)

    ax.scatter([ego_obs_xy[c, 0]], [ego_obs_xy[c, 1]], s=s_center, c="red", alpha=1.0, zorder=8)

    if ego_frame:
        ax.scatter([0.0], [0.0], s=150, marker="*", label="center (ego)", zorder=9)

    if "scene_id" in data:
        sid = int(data["scene_id"][i])
        if scene_names is not None and 0 <= sid < len(scene_names):
             scene_name = scene_names[sid]
        else:
             scene_name = f"scene_id={sid}"
        ax.text(0.01, 0.99, f"scene: {scene_name} (id={sid})",
                transform=ax.transAxes, va="top", ha="left",
                fontsize=12, bbox=dict(facecolor="white", alpha=0.75, edgecolor="none"))

    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.1)
    ax.legend()
    plt.tight_layout()

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
        return
    else:
        plt.show()
        plt.close()
def plot_prediction_sample(
    data,
    i: int,
    title: str = "",
    show_obstacles: bool = False,
    obstacle_cache=None,
    fig_w: float = 14.0,
    fig_h: float = 14.0,
    dpi: int = 160,
    save_path: Optional[str] = None,
    scene_names: Optional[List[str]] = None,
):
    """
    Visualiza una muestra scene-centric del dataset prediction-only.

    agents:
        (N, A, obs_len, 7)

    future_agents:
        (N, A, pred_len, 6)

    agent_mask:
        (N, A)
    """

    agents = data["agents"][i]
    future = data["future_agents"][i]
    mask = data["agent_mask"][i].astype(bool)

    valid_idx = np.where(mask)[0]

    plt.figure(figsize=(fig_w, fig_h), dpi=dpi)
    ax = plt.gca()

    # =============================================
    # Obstáculos
    # =============================================
    if (
        show_obstacles
        and obstacle_cache is not None
        and "scene_id" in data
    ):
        sid = int(data["scene_id"][i])

        entry = obstacle_cache.get(
            sid,
            {"obstacles": []}
        )

        draw_obstacles(
            ax,
            entry["obstacles"],
            origin=np.array([0.0, 0.0], dtype=np.float32),
            R=None,
            ego_frame=False,
        )

    # =============================================
    # Agentes
    # =============================================
    first_obs = True
    first_future = True

    for a in valid_idx:

        obs_xy = agents[a, :, :2]
        fut_xy = future[a, :, :2]

        # pasado
        ax.plot(
            obs_xy[:, 0],
            obs_xy[:, 1],
            linewidth=2.0,
            alpha=0.75,
            label="Observed" if first_obs else None,
        )

        ax.scatter(
            obs_xy[:, 0],
            obs_xy[:, 1],
            s=20,
            alpha=0.75,
        )

        # futuro
        ax.plot(
            fut_xy[:, 0],
            fut_xy[:, 1],
            linewidth=2.0,
            linestyle="--",
            alpha=0.75,
            label="Future GT" if first_future else None,
        )

        ax.scatter(
            fut_xy[:, 0],
            fut_xy[:, 1],
            s=20,
            alpha=0.75,
        )

        # conexión obs -> future
        ax.plot(
            [obs_xy[-1, 0], fut_xy[0, 0]],
            [obs_xy[-1, 1], fut_xy[0, 1]],
            linewidth=1.5,
            alpha=0.5,
        )

        # último punto observado
        ax.scatter(
            obs_xy[-1, 0],
            obs_xy[-1, 1],
            s=70,
            marker="o",
        )

        first_obs = False
        first_future = False

    # =============================================
    # Información
    # =============================================

    if "scene_id" in data:

        sid = int(data["scene_id"][i])

        if (
            scene_names is not None
            and 0 <= sid < len(scene_names)
        ):
            scene_name = scene_names[sid]
        else:
            scene_name = f"scene_id={sid}"

        ax.text(
            0.01,
            0.99,
            f"scene: {scene_name}\nagents: {len(valid_idx)}",
            transform=ax.transAxes,
            va="top",
            ha="left",
            bbox=dict(
                facecolor="white",
                alpha=0.75,
                edgecolor="none",
            ),
        )

    if "center_frame" in data:
        center = int(data["center_frame"][i])
    else:
        center = -1

    ax.set_title(
        title
        or f"Prediction sample {i} | frame={center}"
    )

    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.2)

    if len(valid_idx) > 0:
        ax.legend()

    plt.tight_layout()

    if save_path is not None:

        os.makedirs(
            os.path.dirname(save_path),
            exist_ok=True,
        )

        plt.savefig(
            save_path,
            bbox_inches="tight",
        )

        plt.close()

    else:

        plt.show()
        plt.close()

def print_agent_histogram(
    data,
    scene_names=None,
    save_path="agent_histogram.png",
    dataset_name="",
):
    """
    Histograma del número total de agentes
    válidos por ventana para prediction-only.
    """

    if "agent_mask" not in data:
        print("[ERROR] El .npz no tiene key 'agent_mask'.")
        return

    mask = data["agent_mask"].astype(bool)

    num_agents = mask.sum(axis=1).astype(np.int64)

    values, counts = np.unique(
        num_agents,
        return_counts=True,
    )

    print("\n================================")
    print("Histograma global de agentes")
    print("================================")

    print(f"Total muestras: {len(num_agents)}")
    print(f"Min agentes:    {num_agents.min()}")
    print(f"Max agentes:    {num_agents.max()}")
    print(f"Promedio:       {num_agents.mean():.3f}")
    print(f"Mediana:        {np.median(num_agents):.3f}")

    print()

    for v, c in zip(values, counts):

        pct = 100.0 * c / len(num_agents)

        print(
            f"{int(v):2d} agentes: "
            f"{int(c):7d} muestras "
            f"({pct:6.2f}%)"
        )

    # =============================================
    # Gráfica
    # =============================================

    plt.figure(figsize=(10, 6))

    plt.bar(
        values,
        counts,
    )

    plt.xlabel("Número de agentes")
    plt.ylabel("Número de muestras")

    plt.title(
        f"Distribución de agentes por ventana\n"
        f"{dataset_name}"
    )

    plt.xticks(values)
    plt.grid(axis="y", alpha=0.2)

    for v, c in zip(values, counts):

        plt.text(
            v,
            c,
            str(int(c)),
            ha="center",
            va="bottom",
        )

    plt.tight_layout()

    os.makedirs(
        os.path.dirname(save_path) or ".",
        exist_ok=True,
    )

    plt.savefig(
        save_path,
        dpi=160,
        bbox_inches="tight",
    )

    plt.close()

    print(
        f"\nHistograma guardado en: {save_path}"
    )

    # =============================================
    # Estadísticas por escena
    # =============================================

    if "scene_id" not in data:
        return

    scene_ids = data["scene_id"].astype(np.int64)

    print("\n================================")
    print("Agentes por escena")
    print("================================")

    for sid in np.unique(scene_ids):

        idxs = np.where(scene_ids == sid)[0]

        nums = num_agents[idxs]

        if (
            scene_names is not None
            and 0 <= int(sid) < len(scene_names)
        ):
            scene_name = scene_names[int(sid)]
        else:
            scene_name = f"scene_id={sid}"

        print(
            f"\n--- {scene_name} | id={sid} ---"
        )

        print(f"Muestras: {len(nums)}")
        print(f"Min:      {nums.min()}")
        print(f"Max:      {nums.max()}")
        print(f"Promedio: {nums.mean():.3f}")
def plot_pedestrian_histogram_splits(
    train_data,
    val_data,
    test_data,
    save_path="agent_histogram_splits.png",
    dataset_name="Dataset",
):
    """
    Histograma comparativo para Train / Validation / Test.

    Soporta dos formatos:

    ego:
        neighbors -> número de vecinos válidos por muestra.

    prediction:
        agent_mask -> número de agentes válidos por muestra.
    """

    datasets = {
        "Train": train_data,
        "Validation": val_data,
        "Test": test_data,
    }

    all_counts = {}
    summary = {}

    detected_format = None

    for split_name, data in datasets.items():

        data_format = detect_format(data)

        if detected_format is None:
            detected_format = data_format

        elif data_format != detected_format:
            raise ValueError(
                "Los splits no tienen el mismo formato: "
                f"{detected_format} vs {data_format}"
            )

        # =====================================================
        # EGO
        # =====================================================

        if data_format == "ego":

            neighbors = data["neighbors"]

            if neighbors.ndim != 4 or neighbors.shape[-1] < 7:
                raise ValueError(
                    f"{split_name}: neighbors tiene forma "
                    f"inesperada {neighbors.shape}"
                )

            presence = neighbors[:, :, :, 6]

            valid_agents = (
                presence.sum(axis=2) > 0
            )

            counts = (
                valid_agents
                .sum(axis=1)
                .astype(np.int64)
            )

        # =====================================================
        # PREDICTION
        # =====================================================

        elif data_format == "prediction":

            mask = data["agent_mask"]

            if mask.ndim != 2:
                raise ValueError(
                    f"{split_name}: agent_mask tiene forma "
                    f"inesperada {mask.shape}"
                )

            counts = (
                mask.astype(bool)
                .sum(axis=1)
                .astype(np.int64)
            )

        else:

            raise ValueError(
                f"Formato no soportado: {data_format}"
            )

        all_counts[split_name] = counts

        summary[split_name] = {
            "samples": int(len(counts)),
            "mean_neighbors": float(counts.mean()),
            "min_neighbors": int(counts.min()),
            "max_neighbors": int(counts.max()),
        }

        print(
            f"{split_name}: "
            f"samples={len(counts)}, "
            f"mean={counts.mean():.2f}, "
            f"min={counts.min()}, "
            f"max={counts.max()}"
        )

    # =========================================================
    # Rango común
    # =========================================================

    global_max = max(
        values.max()
        for values in all_counts.values()
    )

    agent_values = np.arange(
        0,
        global_max + 1,
    )

    counts_by_split = {}

    for split_name, values in all_counts.items():

        counts_by_split[split_name] = np.array(
            [
                np.sum(values == n)
                for n in agent_values
            ]
        )

    # =========================================================
    # Gráfica
    # =========================================================

    group_spacing = 0.62
    y = np.arange(
        len(agent_values)
    ) * group_spacing

    bar_h = 0.18
    offset = 0.18

    plt.figure(
        figsize=(10, 7)
    )

    plt.barh(
        y - offset,
        counts_by_split["Train"],
        height=bar_h,
        label="Train",
    )

    plt.barh(
        y,
        counts_by_split["Validation"],
        height=bar_h,
        label="Validation",
    )

    plt.barh(
        y + offset,
        counts_by_split["Test"],
        height=bar_h,
        label="Test",
    )

    plt.yticks(
        y,
        agent_values,
    )

    # =========================================================
    # Etiquetas según formato
    # =========================================================

    if detected_format == "ego":

        ylabel = "Número de vecinos"

        title = (
            f"Distribución del número de vecinos\n"
            f"{dataset_name}"
        )

    else:

        ylabel = "Número de agentes"

        title = (
            f"Distribución del número de agentes\n"
            f"{dataset_name}"
        )

    plt.ylabel(ylabel)

    plt.xlabel(
        "Número de muestras"
    )

    plt.title(title)

    plt.grid(
        axis="x",
        alpha=0.2,
    )

    plt.legend()

    plt.tight_layout()

    os.makedirs(
        os.path.dirname(save_path) or ".",
        exist_ok=True,
    )

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print(
        f"\n[OK] Histograma guardado en: "
        f"{save_path}"
    )

    return summary

def print_pedestrian_histogram(
    data,
    scene_names=None,
    save_path="pedestrian_histogram.png",
    dataset_name=""
):
    """
    Imprime y guarda el histograma del número de peatones/vecinos
    válidos por muestra.

    Usa neighbors[..., 6] como bandera de presencia.
    """

    if "neighbors" not in data:
        print("[ERROR] El .npz no tiene key 'neighbors'.")
        return

    neighbors = data["neighbors"]  # (N, K, obs_len, 7)

    if neighbors.ndim != 4 or neighbors.shape[-1] < 7:
        print(f"[ERROR] neighbors tiene forma inesperada: {neighbors.shape}")
        return

    # Vecino válido si aparece al menos una vez
    valid_neighbors = neighbors[:, :, :, 6].sum(axis=2) > 0
    num_peds = valid_neighbors.sum(axis=1).astype(np.int64)

    values, counts = np.unique(num_peds, return_counts=True)

    print("\n==============================")
    print("Histograma global de peatones")
    print("==============================")
    print(f"Total muestras: {len(num_peds)}")
    print(f"Min peatones:   {num_peds.min()}")
    print(f"Max peatones:   {num_peds.max()}")
    print(f"Promedio:       {num_peds.mean():.3f}")
    print()

    for v, c in zip(values, counts):
        pct = 100.0 * c / len(num_peds)
        print(
            f"{int(v):2d} peatones: "
            f"{int(c):7d} muestras ({pct:6.2f}%)"
        )

    # =========================================================
    # Histograma gráfico global
    # =========================================================

    plt.figure(figsize=(10, 6))

    plt.bar(values, counts, color="#7FC8C8")

    plt.xlabel("Número de peatones")
    plt.ylabel("Número de muestras")
    plt.title(f"Distribución del número de peatones por muestra\nLeave_one_out: {dataset_name}")

    plt.xticks(values)
    plt.grid(axis="y", alpha=0.2)

    # Número exacto encima de cada barra
    for v, c in zip(values, counts):
        plt.text(
            v,
            c,
            str(int(c)),
            ha="center",
            va="bottom"
        )

    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    plt.savefig(
        save_path,
        dpi=160,
        bbox_inches="tight"
    )

    plt.close()

    print(f"\nHistograma guardado en: {save_path}")

    # =========================================================
    # Estadísticas por escena
    # =========================================================

    if "scene_id" not in data:
        return

    scene_ids = data["scene_id"].astype(np.int64)
    scenes_present = np.unique(scene_ids)

    print("\n================================")
    print("Histograma de peatones por escena")
    print("================================")

    for sid in scenes_present:

        idxs = np.where(scene_ids == sid)[0]
        nums = num_peds[idxs]

        vals, cnts = np.unique(nums, return_counts=True)

        if scene_names is not None and 0 <= int(sid) < len(scene_names):
            scene_name = scene_names[int(sid)]
        else:
            scene_name = f"scene_id={int(sid)}"

        print(f"\n--- {scene_name} | id={int(sid)} ---")
        print(f"Muestras:  {len(nums)}")
        print(f"Min:       {nums.min()}")
        print(f"Max:       {nums.max()}")
        print(f"Promedio:  {nums.mean():.3f}")
        print("Histograma:")

        for v, c in zip(vals, cnts):
            pct = 100.0 * c / len(nums)

            print(
                f"  {int(v):2d} peatones: "
                f"{int(c):7d} muestras ({pct:6.2f}%)"
            )
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--num_save", type=int, default=20, help="Total de imágenes a guardar")
    ap.add_argument("--out_dir", type=str, default="vis_out", help="Carpeta destino")
    ap.add_argument("--per_scene", type=int, default=None,
                    help="Cuántas por escena. Si no lo pones, se reparte automáticamente.")
    ap.add_argument(
    "--dataset",
    type=str,
    default="eth_ucy",
    choices=["eth_ucy", "thor_magni"],
    help="Dataset para cargar nombres de escenas y mapas."
)
    ap.add_argument(
        "--hist",
        action="store_true",
        help="Imprime histograma del número de peatones por muestra y termina."
    )
    ap.add_argument("--ego_frame", action="store_true")
    ap.add_argument("--rotate", action="store_true")

    ap.add_argument("--show_obstacles", action="store_true")
    ap.add_argument("--map_root", type=str, default="mapa")
    ap.add_argument("--view_all_obstacles", action="store_true")

    ap.add_argument("--fig_w", type=float, default=24.0)
    ap.add_argument("--fig_h", type=float, default=24.0)
    ap.add_argument("--dpi", type=int, default=160)
    ap.add_argument("--train_npz", type=str, default=None)
    ap.add_argument("--val_npz", type=str, default=None)
    ap.add_argument("--test_npz", type=str, default=None)

    ap.add_argument(
        "--hist_splits",
        action="store_true",
        help="Grafica Train/Validation/Test en un solo histograma."
    )

    ap.add_argument(
        "--summary_csv",
        type=str,
        default=None,
        help="CSV donde acumular estadísticas de Train/Validation/Test."
    )
    args = ap.parse_args()
    if args.hist_splits:

        if args.train_npz is None or args.val_npz is None or args.test_npz is None:
            raise ValueError(
                "--hist_splits requiere "
                "--train_npz, --val_npz y --test_npz"
            )

        train_data = np.load(args.train_npz, allow_pickle=False)
        val_data = np.load(args.val_npz, allow_pickle=False)
        test_data = np.load(args.test_npz, allow_pickle=False)

        os.makedirs(args.out_dir, exist_ok=True)

        out_path = os.path.join(
            args.out_dir,
            "pedestrian_histogram_train_val_test.png"
        )

        summary = plot_pedestrian_histogram_splits(
            train_data=train_data,
            val_data=val_data,
            test_data=test_data,
            save_path=out_path,
            dataset_name=args.dataset.upper(),
        )
        if args.summary_csv is not None:

            # Ejemplo:
            # .../step10/eth-hotel/train/data.npz

            train_path = os.path.normpath(args.train_npz)
            parts = train_path.split(os.sep)

            train_idx = len(parts) - 1 - parts[::-1].index("train")

            fold_name = parts[train_idx - 1]
            step_name = parts[train_idx - 2]

            csv_dir = os.path.dirname(args.summary_csv)

            if csv_dir:
                os.makedirs(csv_dir, exist_ok=True)

            file_exists = os.path.exists(args.summary_csv)

            with open(
                args.summary_csv,
                "a",
                newline="",
                encoding="utf-8",
            ) as f:

                writer = csv.DictWriter(
                    f,
                    fieldnames=[
                        "dataset",
                        "format",
                        "step",
                        "fold",
                        "split",
                        "samples",
                        "mean_count",
                        "min_count",
                        "max_count",
                    ],
                )

                if not file_exists:
                    writer.writeheader()

                for split_name in [
                    "Train",
                    "Validation",
                    "Test",
                ]:

                    stats = summary[split_name]

                    writer.writerow(
                        {
                            "dataset": args.dataset,
                            "format": detect_format(train_data),
                            "step": step_name,
                            "fold": fold_name,
                            "split": split_name.lower(),
                            "samples": stats["samples"],
                            "mean_count": f"{stats['mean_neighbors']:.6f}",
                            "min_count": stats["min_neighbors"],
                            "max_count": stats["max_neighbors"],
                        }
                    )

            print(
                f"[OK] Resumen agregado a: "
                f"{args.summary_csv}"
            )

        return
    leave_one_out_name = os.path.basename(
        os.path.dirname(
            os.path.dirname(args.npz)
        )
    )
    hist_title = leave_one_out_name.replace("_", " ").upper()

    scene_names = get_scene_names(args.dataset)
    print("Scene names:")
    for sid, name in enumerate(scene_names):
        print(f"  {sid}: {name}")

    if args.dataset == "eth_ucy":
        dataset_title = hist_title
    elif args.dataset == "thor_magni":
        dataset_title = "THOR-MAGNI"
    else:
        dataset_title = args.dataset

    data = print_npz_info(args.npz)

    data_format = detect_format(data)

    print(f"\nDetected format: {data_format}")

    if data_format == "ego":

        N = data["ego"].shape[0]

    elif data_format == "prediction":

        N = data["agents"].shape[0]

    else:

        raise ValueError(
            f"Formato no soportado: {data_format}"
        )

    if N == 0:

        print("No samples in this file.")
        return
    if args.hist:

        hist_path = os.path.join(
            args.out_dir,
            "pedestrian_histogram.png",
        )

        if data_format == "ego":

            print_pedestrian_histogram(
                data,
                scene_names=scene_names,
                save_path=hist_path,
                dataset_name=dataset_title,
            )

        elif data_format == "prediction":

            print_agent_histogram(
                data,
                scene_names=scene_names,
                save_path=hist_path,
                dataset_name=dataset_title,
            )

    obstacle_cache = None
    if args.show_obstacles:
        if args.map_root is None:
            raise ValueError("Si usas --show_obstacles, debes pasar --map_root")
        obstacle_cache = build_obstacle_cache(
            args.map_root,
            dataset=args.dataset
        )

    
    rng = np.random.default_rng(args.seed)

    # Agrupar índices por escena (si existe scene_id)
    if "scene_id" in data:
        scene_ids = data["scene_id"].astype(np.int64)
        scenes_present = np.unique(scene_ids)

        # decidir cuántas por escena
        if args.per_scene is None:
            # reparto automático: ceil(num_save / #scenes)
            per_scene = int(np.ceil(args.num_save / max(1, len(scenes_present))))
        else:
            per_scene = int(args.per_scene)

        saved = 0
        for sid in rng.permutation(scenes_present):
            idxs = np.where(scene_ids == sid)[0]
            if idxs.size == 0:
                continue
            take = min(per_scene, idxs.size, args.num_save - saved)
            chosen = rng.choice(idxs, size=take, replace=False)

            for idx in chosen:
                sid_int = int(sid)

                if 0 <= sid_int < len(scene_names):
                    scene_name = scene_names[sid_int]
                else:
                    scene_name = f"scene_id_{sid_int}"

                out_path = os.path.join(args.out_dir, f"{scene_name}_idx{int(idx):06d}.png")
                if data_format == "ego":

                    plot_sample(
                        data,
                        int(idx),
                        title=f"{scene_name} | idx={int(idx)}",
                        ego_frame=args.ego_frame,
                        rotate=args.rotate,
                        show_obstacles=args.show_obstacles,
                        obstacle_cache=obstacle_cache,
                        view_all_obstacles=args.view_all_obstacles,
                        fig_w=args.fig_w,
                        fig_h=args.fig_h,
                        dpi=args.dpi,
                        save_path=out_path,
                        scene_names=scene_names,
                    )

                else:

                    plot_prediction_sample(
                        data,
                        int(idx),
                        title=f"{scene_name} | idx={int(idx)}",
                        show_obstacles=args.show_obstacles,
                        obstacle_cache=obstacle_cache,
                        fig_w=args.fig_w,
                        fig_h=args.fig_h,
                        dpi=args.dpi,
                        save_path=out_path,
                        scene_names=scene_names,
                    )
                saved += 1
                if saved >= args.num_save:
                    break
            if saved >= args.num_save:
                break

        print(f"\n Guardadas {saved} imágenes en: {args.out_dir}")

    else:
        # sin scene_id: solo random global
        take = min(args.num_save, N)
        chosen = rng.choice(np.arange(N), size=take, replace=False)
        for idx in chosen:
            out_path = os.path.join(args.out_dir, f"idx{int(idx):06d}.png")
            plot_sample(
                data, int(idx),
                title=f"idx={int(idx)}",
                ego_frame=args.ego_frame,
                rotate=args.rotate,
                show_obstacles=args.show_obstacles,
                obstacle_cache=obstacle_cache,
                view_all_obstacles=args.view_all_obstacles,
                fig_w=args.fig_w, fig_h=args.fig_h, dpi=args.dpi,
                save_path=out_path
            )
        print(f"\n Guardadas {take} imágenes en: {args.out_dir}")


if __name__ == "__main__":
    main()
