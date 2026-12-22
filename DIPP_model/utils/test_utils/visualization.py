import os
from random import sample
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle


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

def get_scene_names(dataset):
    dataset = dataset.lower()

    if dataset in ["eth_ucy", "ethucy", "eth-ucy"]:
        return ETH_UCY_DATASETS

    if dataset in ["thor", "thor_magni", "thor-magni"]:
        return THOR_MAGNI_DATASETS

    raise ValueError(f"Dataset no soportado: {dataset}")


def _ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


# =========================================================
# Obstacles + circle + segments overlays (opcional)
# =========================================================
def _load_obstacles_polys(map_root: str, scene_id: int, dataset: str = "eth_ucy"):
    """
    Carga obstáculos como lista de polilíneas desde:
        map_root/<scene_name>/obstacles.txt
    """
    if map_root is None:
        return []
    if scene_id is None:
        return []

    scene_names = get_scene_names(dataset)

    if scene_id < 0 or scene_id >= len(scene_names):
        return []

    scene_name = scene_names[int(scene_id)]
    path = os.path.join(map_root, scene_name, "obstacles.txt")

    if not os.path.exists(path):
        print(f"[WARN visualization] No existe mapa: {path}")
        return []

    polys = []
    cur = []

    def flush():
        nonlocal cur
        if len(cur) >= 3:
            polys.append(np.asarray(cur, dtype=np.float32))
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
                x, y = float(parts[0]), float(parts[1])
            except ValueError:
                flush()
                continue

            cur.append([x, y])

    flush()
    return polys

def _save_separate_legend(ax, save_path, filename="legend.pdf"):
    """
    Guarda la leyenda como una imagen PNG independiente.
    """

    if save_path is None:
        return

    legend_path = os.path.join(save_path, filename)
    if os.path.exists(legend_path):
        return

    axes = ax if isinstance(ax, (list, tuple, np.ndarray)) else [ax]

    # Eliminar etiquetas duplicadas
    unique = {}

    for axis in axes:
        handles, labels = axis.get_legend_handles_labels()
        for handle, label in zip(handles, labels):
            if label and not label.startswith("_"):
                unique.setdefault(label, handle)

    if not unique:
        return

    legend_fig = plt.figure(
        figsize=(7.0, 1.0),
        dpi=200,
    )

    legend_fig.legend(
        handles=list(unique.values()),
        labels=list(unique.keys()),
        loc="center",
        ncol=min(4, len(unique)),
        frameon=False,
        fontsize=10,
    )

    os.makedirs(save_path, exist_ok=True)

    legend_fig.savefig(
        legend_path,
        bbox_inches="tight",
        pad_inches=0.15,
        transparent=True,
    )

    plt.close(legend_fig)

def _draw_obstacles(ax, polys):
    """
    Dibuja obstáculos como polígonos negros sólidos.
    """

    for p in polys:
        pts = np.asarray(p, dtype=np.float32)

        if pts.shape[0] < 3:
            continue

        if np.linalg.norm(pts[0] - pts[-1]) > 1e-9:
            pts = np.vstack([pts, pts[0]])

        ax.fill(
            pts[:, 0],
            pts[:, 1],
            facecolor="black",
            edgecolor="black",
            linewidth=0.8,
            alpha=1.0,
            zorder=1,
        )

def _style_axes(ax):
    """
    Estilo de ejes para publicaciones:
    - solo eje X e Y
    - sin marco superior ni derecho
    - cuadrícula discreta
    """

    # Eliminar bordes superior y derecho
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Conservar únicamente X e Y
    ax.spines["left"].set_visible(True)
    ax.spines["bottom"].set_visible(True)

    # Grosor de los ejes
    ax.spines["left"].set_linewidth(1.0)
    ax.spines["bottom"].set_linewidth(1.0)

    # Marcas únicamente en X e Y
    ax.tick_params(
        axis="both",
        which="both",
        top=False,
        right=False,
        direction="out",
    )

    # Proporciones espaciales correctas
    ax.set_aspect("equal", adjustable="box")

    # Cuadrícula ligera
    ax.grid(
        True,
        linestyle=":",
        linewidth=0.5,
        alpha=0.2,
    )

    # Etiquetas
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    _fit_axes_to_content(ax)


def _fit_axes_to_content(ax, margin_fraction=0.04):
    """Ajusta los límites al contenido y excluye el círculo de alcance."""
    point_sets = []

    for line in ax.lines:
        points = np.asarray(line.get_xydata(), dtype=np.float64)
        if points.ndim == 2 and points.shape[1] >= 2:
            point_sets.append(points[:, :2])

    for collection in ax.collections:
        offsets = np.ma.asarray(collection.get_offsets()).filled(np.nan)
        offsets = np.asarray(offsets, dtype=np.float64)
        if offsets.ndim == 2 and offsets.shape[1] >= 2:
            point_sets.append(offsets[:, :2])

    # ax.fill representa los obstáculos como polígonos; el círculo se excluye.
    for patch in ax.patches:
        if isinstance(patch, Circle) or not hasattr(patch, "get_xy"):
            continue
        points = np.asarray(patch.get_xy(), dtype=np.float64)
        if points.ndim == 2 and points.shape[1] >= 2:
            point_sets.append(points[:, :2])

    point_sets = [points[np.isfinite(points).all(axis=1)] for points in point_sets]
    point_sets = [points for points in point_sets if points.size]
    if not point_sets:
        return

    points = np.concatenate(point_sets, axis=0)
    x_min, y_min = points.min(axis=0)
    x_max, y_max = points.max(axis=0)
    span = max(float(x_max - x_min), float(y_max - y_min), 1.0)
    margin = margin_fraction * span

    ax.set_xlim(float(x_min - margin), float(x_max + margin))
    ax.set_ylim(float(y_min - margin), float(y_max + margin))

def _draw_radius_circle(ax, center_xy, radius=7.0):
    """Círculo de alcance (world frame)."""
    if center_xy is None:
        return

    cx, cy = float(center_xy[0]), float(center_xy[1])

    c = Circle(
        (cx, cy),
        radius=float(radius),
        edgecolor="#00E5FF",   # cian futurista
        facecolor="#00E5FF",
        alpha=0.1,           # relleno muy tenue
        linewidth=1.2,
        linestyle="--",
        zorder=0,
    )
    ax.add_patch(c)

def _plot_traj_with_points(
    ax,
    traj,
    color,
    label=None,
    lw=1.5,
    alpha=0.8,
    marker="o",
    markersize=16,
    marker_alpha=0.75,
    linestyle="-",
    zorder=10,
):
    """
    Dibuja una trayectoria como línea + puntos temporales.
    Sirve para que se vean los pasos de pasado, futuro GT y predicción.
    """
    if traj is None:
        return

    traj = np.asarray(traj, dtype=np.float32)

    if traj.ndim != 2 or traj.shape[0] == 0 or traj.shape[1] < 2:
        return

    ax.plot(
        traj[:, 0],
        traj[:, 1],
        color=color,
        lw=lw,
        alpha=alpha,
        linestyle=linestyle,
        label=label,
        zorder=zorder,
    )

    ax.scatter(
        traj[:, 0],
        traj[:, 1],
        color=color,
        s=markersize,
        alpha=marker_alpha,
        marker=marker,
        edgecolors="white",
        linewidths=0.35,
        zorder=zorder + 1,
    )

def _draw_segments_heatmap(
    ax,
    map_segments,
    map_mask,
    attn_ego=None,
    cmap_name="turbo",
    add_colorbar=True,
):
    """
    attn_ego:     (M,) atención/importancia del ego sobre cada segmento
    """
    if map_segments is None or map_mask is None:
        return

    segs = np.asarray(map_segments, dtype=np.float32)
    mask = np.asarray(map_mask).astype(bool)

    if segs.ndim != 2 or segs.shape[1] != 4:
        return

    M = segs.shape[0]

    # Si no hay atención, dibuja segmentos normales pero bonitos
    if attn_ego is None:
        for i in range(M):
            if i >= len(mask) or not mask[i]:
                continue

            x1, y1, x2, y2 = segs[i]

            # glow suave
            ax.plot(
                [x1, x2], [y1, y2],
                color="#00E5FF",
                linewidth=5.0,
                alpha=0.16,
                solid_capstyle="round",
                zorder=7,
            )

            # línea principal
            ax.plot(
                [x1, x2], [y1, y2],
                color="#00E5FF",
                linewidth=2.0,
                alpha=0.88,
                solid_capstyle="round",
                zorder=8,
            )
        return
    # =========================================================
    # BASE: todos los segmentos válidos deben ser visibles
    # =========================================================

    M_base = min(
        segs.shape[0],
        mask.shape[0]
    )

    for i in range(M_base):

        if not mask[i]:
            continue

        x1, y1, x2, y2 = segs[i]

        ax.plot(
            [x1, x2],
            [y1, y2],
            color="black",
            linewidth=1.2,
            alpha=0.45,
            solid_capstyle="round",
            zorder=6,
        )

    # Atención
    attn = np.asarray(attn_ego, dtype=np.float32).reshape(-1)

    # Asegurar misma longitud
    M = min(segs.shape[0], mask.shape[0], attn.shape[0])
    segs = segs[:M]
    mask = mask[:M]
    attn = attn[:M]

    valid_attn = attn[mask]
    if valid_attn.size == 0:
        return

    # Normalización robusta usando solo segmentos válidos
    a_min = float(valid_attn.min())
    a_max = float(valid_attn.max())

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

        # Grosor según importancia:
        # score = 0   -> segmento delgado
        # score = 1   -> segmento grueso
        main_lw = 1.4 + 4.6 * score
        glow_lw = main_lw + 2.5

        # Opacidad según importancia
        main_alpha = 0.50 + 0.50 * score
        glow_alpha = 0.10 + 0.25 * score

        # Glow externo, da efecto futurista
        ax.plot(
            [x1, x2],
            [y1, y2],
            color=color,
            linewidth=glow_lw,
            alpha=glow_alpha,
            solid_capstyle="round",
            zorder=7,
        )

        # Línea principal
        ax.plot(
            [x1, x2],
            [y1, y2],
            color=color,
            linewidth=main_lw,
            alpha=main_alpha,
            solid_capstyle="round",
            zorder=8,
        )

        # Núcleo brillante del segmento
        ax.plot(
            [x1, x2],
            [y1, y2],
            color="white",
            linewidth=max(0.5, main_lw * 0.18),
            alpha=0.20 + 0.35 * score,
            solid_capstyle="round",
            zorder=9,
        )

    if add_colorbar:
        import matplotlib as mpl

        norm = mpl.colors.Normalize(vmin=0.0, vmax=1.0)
        sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
        sm.set_array([])

        cbar = plt.colorbar(sm, ax=ax, fraction=0.035, pad=0.02, shrink=0.4)
        cbar.set_label("Importancia del segmento", fontsize=9)

def _maybe_draw_map_overlays(ax, sample: dict, map_root=None, map_radius=7.0, dataset="eth_ucy"):
    """
    Dibuja overlays del mapa si existen:
      - obstáculos globales desde obstacles.txt
      - círculo de radio local
      - segmentos del mapa con heatmap de atención si existe attn_ego
    """

    scene_id = sample.get("scene_id", None)

    if map_root is not None and scene_id is not None:
        polys = _load_obstacles_polys(map_root, int(scene_id), dataset=dataset)
        _draw_obstacles(ax, polys)

    ego_center = sample.get("ego_center", None)
    if ego_center is not None:
        _draw_radius_circle(ax, ego_center, radius=map_radius)

    if "map_segments" in sample and "map_mask" in sample:
        _draw_segments_heatmap(
            ax=ax,
            map_segments=sample.get("map_segments", None),
            map_mask=sample.get("map_mask", None),
            attn_ego=sample.get("attn_ego", None),
            cmap_name="inferno",
            add_colorbar=True,
        )
# =========================================================
# Standard: Top-K
# =========================================================
def plot_ego_topk_modes(
    ego_hist,
    ego_gt,
    ego_topk_trajs,
    ego_topk_scores=None,
    ego_topk_nb_preds=None,
    neighbors_hist=None,
    neighbors_valid=None,
    neighbors_gt=None,
    save_path=None,
    sample_id=0,
    predictor_type="standard",
    # overlays (opcionales, no rompen nada)
    sample_meta=None,
    map_root=None,
    map_radius=7.0,
    dataset="eth_ucy",
):
    """
    Predictor normal:
    - K subplots, uno por modo.
    - Si sample_meta trae scene_id/ego_center/map_segments/attn_ego, dibuja overlays.
    """
    K = ego_topk_trajs.shape[0]
    K = int(K)

    fig, axes = plt.subplots(1, K, figsize=(5.5 * K, 5.5), dpi=140)
    if K == 1:
        axes = [axes]

    for k in range(K):
        ax = axes[k]

        # Overlays (si hay)
        if sample_meta is not None:
            _maybe_draw_map_overlays(ax, sample_meta, map_root=map_root, map_radius=map_radius, dataset=dataset)

        # Neighbors
        if neighbors_hist is not None:
            for n in range(neighbors_hist.shape[0]):
                valid_n = True
                if neighbors_valid is not None:
                    valid_n = bool(neighbors_valid[n])
                else:
                    valid_n = (np.sum(np.abs(neighbors_hist[n])) > 0)

                if not valid_n:
                    continue

                ax.plot(neighbors_hist[n, :, 0], neighbors_hist[n, :, 1], color="gray", lw=1.0, alpha=0.35)
                if neighbors_gt is not None and np.sum(np.abs(neighbors_gt[n])) > 0:
                    ax.plot(neighbors_gt[n, :, 0], neighbors_gt[n, :, 1], color="navy", lw=1.0, alpha=0.35)

                # Neighbor predictions for this mode (optional)
                if ego_topk_nb_preds is not None:
                    pred_n = ego_topk_nb_preds[k, n]
                    ax.plot(pred_n[:, 0], pred_n[:, 1], color="green", lw=1.2, alpha=0.55)

        # Ego hist + GT
        ax.plot(ego_hist[:, 0], ego_hist[:, 1], color="red", lw=2.0, label="ego hist")
        ax.scatter(ego_gt[:, 0], ego_gt[:, 1], marker="x", color="darkred", s=18, label="ego gt")

        # Ego pred for mode k
        traj = ego_topk_trajs[k]
        ax.plot(traj[:, 0], traj[:, 1], color="orange", lw=2.0, alpha=0.95, label=f"mode {k+1}")

        # connect hist->pred
        ax.plot([ego_hist[-1, 0], traj[0, 0]], [ego_hist[-1, 1], traj[0, 1]], color="orange", lw=1.0, alpha=0.25)

        # Título temporalmente desactivado:
        # title = f"Top-{K} | Mode {k+1}"
        # if ego_topk_scores is not None:
        #     try:
        #         title += f" | p={float(ego_topk_scores[k]):.3f}"
        #     except Exception:
        #         pass
        # ax.set_title(title)
        _style_axes(ax)

    plt.tight_layout()
    if save_path is not None:
        _ensure_dir(save_path)
        out = os.path.join(save_path, f"{predictor_type}_standard_topk_sample_{sample_id:04d}.pdf")
        plt.savefig(out, bbox_inches="tight")
        _save_separate_legend(
            axes,
            save_path,
            filename=f"{predictor_type}_standard_topk_legend.pdf",
        )
    plt.close(fig)


# =========================================================
# VAE: final
# =========================================================
def plot_vae_final_scenario(sample, save_path=None, sample_id=0, map_root=None, map_radius=7.0, dataset="eth_ucy"):
    """
    Dibuja una escena VAE final:
      - ego hist/gt/pred
      - neighbors hist/gt/pred
      - overlays mapa si existen en sample
    """
    ego_hist = sample["ego_hist"]
    ego_gt = sample["ego_gt"]
    ego_pred = sample["ego_pred"]
    nb_hist = sample["neighbors_hist"]
    nb_gt = sample["neighbors_gt"]
    nb_pred = sample["neighbors_pred"]
    nb_valid = sample.get("neighbors_valid", None)

    fig, ax = plt.subplots(1, 1, figsize=(7.0, 7.0), dpi=150)

    # overlays
    _maybe_draw_map_overlays(ax, sample, map_root=map_root, map_radius=map_radius, dataset=dataset)

    # neighbors
    first_neighbor_hist = True
    first_neighbor_gt = True
    first_neighbor_pred = True
    for n in range(nb_hist.shape[0]):
        valid_n = True
        if nb_valid is not None:
            valid_n = bool(nb_valid[n])
        else:
            valid_n = (np.sum(np.abs(nb_hist[n])) > 0)

        if not valid_n:
            continue

        ax.plot(
            nb_hist[n, :, 0], nb_hist[n, :, 1], color="gray", lw=1.0, alpha=0.35,
            label="neighbor history" if first_neighbor_hist else None,
        )
        first_neighbor_hist = False
        if np.sum(np.abs(nb_gt[n])) > 0:
            ax.plot(
                nb_gt[n, :, 0], nb_gt[n, :, 1], color="navy", lw=1.0, alpha=0.35,
                label="neighbor GT" if first_neighbor_gt else None,
            )
            first_neighbor_gt = False
        ax.plot(
            nb_pred[n, :, 0], nb_pred[n, :, 1], color="green", lw=1.2, alpha=0.55,
            label="neighbor prediction" if first_neighbor_pred else None,
        )
        first_neighbor_pred = False

    # ego
    ax.plot(ego_hist[:, 0], ego_hist[:, 1], color="red", lw=2.0, label="ego hist")
    ax.scatter(ego_gt[:, 0], ego_gt[:, 1], marker="x", color="darkred", s=18, label="ego gt")
    ax.plot(ego_pred[:, 0], ego_pred[:, 1], color="orange", lw=2.0, label="ego pred")

    ax.plot([ego_hist[-1, 0], ego_pred[0, 0]], [ego_hist[-1, 1], ego_pred[0, 1]], color="orange", lw=1.0, alpha=0.25)

    # ax.set_title("VAE final scenario")  # Título temporalmente desactivado.
    _style_axes(ax)

    plt.tight_layout()
    if save_path is not None:
        _ensure_dir(save_path)
        out = os.path.join(save_path, f"vae_final_sample_{sample_id:04d}.pdf")
        plt.savefig(out, bbox_inches="tight")
        _save_separate_legend(ax, save_path, filename="vae_final_legend.pdf")
    plt.close(fig)


# =========================================================
# VAE: multi
# =========================================================
def plot_vae_multisample_scenarios(sample, save_path=None, sample_id=0, map_root=None, map_radius=7.0, dataset="eth_ucy"):
    """
    Dibuja K muestras del VAE:
      - ego hist/gt
      - ego_samples_trajs (K)
      - neighbor_samples_preds (K)
      - overlays mapa si existen
    """
    ego_hist = sample["ego_hist"]
    ego_gt = sample["ego_gt"]
    nb_hist = sample["neighbors_hist"]
    nb_gt = sample["neighbors_gt"]
    nb_valid = sample.get("neighbors_valid", None)

    ego_samples = sample["ego_samples_trajs"]           # (K,T,2)
    nb_samples = sample["neighbor_samples_preds"]       # (K,N,T,2)

    K = ego_samples.shape[0]

    cmap = plt.get_cmap("turbo")
    sample_colors = [cmap(k / max(K - 1, 1)) for k in range(K)]

    fig, ax = plt.subplots(1, 1, figsize=(7.0, 7.0), dpi=150)

    # overlays
    _maybe_draw_map_overlays(ax, sample, map_root=map_root, map_radius=map_radius, dataset=dataset)

    # neighbors hist/gt
    for n in range(nb_hist.shape[0]):
        valid_n = True
        if nb_valid is not None:
            valid_n = bool(nb_valid[n])
        else:
            valid_n = (np.sum(np.abs(nb_hist[n])) > 0)

        if not valid_n:
            continue

        ax.plot(nb_hist[n, :, 0], nb_hist[n, :, 1], color="gray", lw=1.0, alpha=0.30)
        if np.sum(np.abs(nb_gt[n])) > 0:
            ax.plot(nb_gt[n, :, 0], nb_gt[n, :, 1], color="navy", lw=1.0, alpha=0.30)

    # ego hist/gt
    ax.plot(ego_hist[:, 0], ego_hist[:, 1], color="red", lw=2.0, label="ego hist")
    ax.scatter(ego_gt[:, 0], ego_gt[:, 1], marker="x", color="darkred", s=18, label="ego gt")

    # samples (ego + neighbor preds)
    for k in range(K):
        color_k = sample_colors[k]

        # Ego predicho para la muestra k
        _plot_traj_with_points(
            ax,
            ego_samples[k],
            color=color_k,
            label="ego samples" if k == 0 else None,
            lw=1.4,
            alpha=0.55,
            markersize=9,
            marker_alpha=0.45,
            zorder=14,
        )

        # Vecinos predichos para la muestra k
        for n in range(nb_samples.shape[1]):
            pred_kn = nb_samples[k, n]

            if np.sum(np.abs(pred_kn)) <= 1e-6:
                continue

            _plot_traj_with_points(
                ax,
                pred_kn,
                color=color_k,
                label="neighbor samples" if k == 0 else None,
                lw=0.9,
                alpha=0.22,
                markersize=5,
                marker_alpha=0.20,
                zorder=13,
            )

    # ax.set_title(f"VAE multi samples (K={K})")  # Título temporalmente desactivado.
    _style_axes(ax)

    plt.tight_layout()
    if save_path is not None:
        _ensure_dir(save_path)
        out = os.path.join(save_path, f"vae_multi_sample_{sample_id:04d}.pdf")
        plt.savefig(out, bbox_inches="tight")
        _save_separate_legend(ax, save_path, filename="vae_multi_legend.pdf")
    plt.close(fig)

def plot_vae_all_samples_scenario(
    sample,
    save_path=None,
    sample_id=0,
    map_root=None,
    map_radius=7.0,
    dataset="eth_ucy",
):
    """
    Visualización para planner_all_samples:

    - una sola trayectoria final del ego, ya optimizada por el planner
    - K futuros plausibles de cada vecino
    - historial y GT
    - mapa/obstáculos/atención si existen
    """

    ego_hist = sample["ego_hist"]
    ego_gt = sample["ego_gt"]
    ego_pred = sample["ego_pred"]

    nb_hist = sample["neighbors_hist"]
    nb_gt = sample["neighbors_gt"]
    nb_valid = sample.get("neighbors_valid", None)

    # (K,N,T,2)
    nb_samples = sample["neighbor_samples_preds"]

    K = nb_samples.shape[0]

    cmap = plt.get_cmap("turbo")
    sample_colors = [
        cmap(k / max(K - 1, 1))
        for k in range(K)
    ]

    fig, ax = plt.subplots(
        1, 1,
        figsize=(7.0, 7.0),
        dpi=150
    )

    # =========================================================
    # Mapa
    # =========================================================
    _maybe_draw_map_overlays(
        ax,
        sample,
        map_root=map_root,
        map_radius=map_radius,
        dataset=dataset,
    )

    # =========================================================
    # Historial y GT de vecinos
    # =========================================================
    for n in range(nb_hist.shape[0]):

        if nb_valid is not None:
            valid_n = bool(nb_valid[n])
        else:
            valid_n = np.sum(np.abs(nb_hist[n])) > 0

        if not valid_n:
            continue

        ax.plot(
            nb_hist[n, :, 0],
            nb_hist[n, :, 1],
            color="gray",
            lw=1.0,
            alpha=0.35,
        )

        if np.sum(np.abs(nb_gt[n])) > 0:
            ax.plot(
                nb_gt[n, :, 0],
                nb_gt[n, :, 1],
                color="navy",
                lw=1.0,
                alpha=0.30,
            )

    # =========================================================
    # K futuros VAE de los vecinos
    # =========================================================
    for k in range(K):

        color_k = sample_colors[k]

        for n in range(nb_samples.shape[1]):

            if nb_valid is not None and not bool(nb_valid[n]):
                continue

            pred_kn = nb_samples[k, n]

            if np.sum(np.abs(pred_kn)) <= 1e-6:
                continue

            _plot_traj_with_points(
                ax,
                pred_kn,
                color=color_k,
                label="neighbor samples" if k == 0 else None,
                lw=0.9,
                alpha=0.25,
                markersize=5,
                marker_alpha=0.20,
                zorder=13,
            )

    # =========================================================
    # Ego
    # =========================================================

    # historial
    ax.plot(
        ego_hist[:, 0],
        ego_hist[:, 1],
        color="red",
        lw=2.0,
        label="ego hist",
        zorder=20,
    )

    # GT
    ax.scatter(
        ego_gt[:, 0],
        ego_gt[:, 1],
        marker="x",
        color="darkred",
        s=18,
        label="ego gt",
        zorder=21,
    )

    # UNA sola trayectoria final del planner
    _plot_traj_with_points(
        ax,
        ego_pred,
        color="orange",
        label="planner final",
        lw=2.5,
        alpha=1.0,
        markersize=18,
        marker_alpha=0.9,
        zorder=25,
    )

    # conectar último punto observado con primera predicción
    ax.plot(
        [ego_hist[-1, 0], ego_pred[0, 0]],
        [ego_hist[-1, 1], ego_pred[0, 1]],
        color="orange",
        lw=1.0,
        alpha=0.4,
        zorder=24,
    )

    # Título temporalmente desactivado:
    # ax.set_title(f"VAE all-samples planning (K={K})")

    ax.set_aspect(
        "equal",
        adjustable="box"
    )

    ax.grid(
        True,
        alpha=0.12
    )

    _style_axes(ax)

    plt.tight_layout()

    if save_path is not None:
        _ensure_dir(save_path)

        out = os.path.join(
            save_path,
            f"vae_all_samples_{sample_id:04d}.pdf"
        )

        plt.savefig(
            out,
            bbox_inches="tight"
        )
        _save_separate_legend(ax, save_path, filename="vae_all_samples_legend.pdf")

    plt.close(fig)

def plot_vanilla_vae_scenario(
    sample,
    save_path=None,
    sample_id=0,
    map_root=None,
    map_radius=7.0,
    dataset="eth_ucy",
):
    """
    Vanilla VAE:

    - historial del ego
    - GT del ego
    - K muestras futuras del ego
    - trayectoria final seleccionada/refinada
    - historial + GT de vecinos
    - NO predicciones futuras de vecinos
    - mapa/obstáculos si existen
    """

    ego_hist = np.asarray(
        sample["ego_hist"],
        dtype=np.float32,
    )

    ego_gt = np.asarray(
        sample["ego_gt"],
        dtype=np.float32,
    )

    ego_pred = np.asarray(
        sample["ego_pred"],
        dtype=np.float32,
    )

    ego_samples = np.asarray(
        sample["ego_samples_trajs"],
        dtype=np.float32,
    )

    nb_hist = np.asarray(
        sample["neighbors_hist"],
        dtype=np.float32,
    )

    nb_gt = np.asarray(
        sample["neighbors_gt"],
        dtype=np.float32,
    )

    nb_valid = sample.get(
        "neighbors_valid",
        None,
    )

    if nb_valid is not None:
        nb_valid = np.asarray(
            nb_valid
        ).astype(bool)

    K = ego_samples.shape[0]

    # =========================================================
    # Colores de las K muestras
    # Mismo estilo que VAE multi
    # =========================================================

    cmap = plt.get_cmap("turbo")

    sample_colors = [
        cmap(k / max(K - 1, 1))
        for k in range(K)
    ]

    # =========================================================
    # Figura
    # =========================================================

    fig, ax = plt.subplots(
        1,
        1,
        figsize=(7.0, 7.0),
        dpi=150,
    )

    # =========================================================
    # Mapa
    # =========================================================

    _maybe_draw_map_overlays(
        ax,
        sample,
        map_root=map_root,
        map_radius=map_radius,
        dataset=dataset,
    )

    # =========================================================
    # Vecinos observados + GT
    # =========================================================

    first_neighbor_hist = True
    first_neighbor_gt = True

    for n in range(
        nb_hist.shape[0]
    ):

        if nb_valid is not None:
            valid_n = bool(
                nb_valid[n]
            )
        else:
            valid_n = (
                np.sum(
                    np.abs(
                        nb_hist[n]
                    )
                ) > 0
            )

        if not valid_n:
            continue

        # historial
        ax.plot(
            nb_hist[n, :, 0],
            nb_hist[n, :, 1],
            color="gray",
            lw=1.0,
            alpha=0.35,
            label=(
                "neighbor history"
                if first_neighbor_hist
                else None
            ),
            zorder=10,
        )

        first_neighbor_hist = False

        # GT futuro
        if (
            np.sum(
                np.abs(
                    nb_gt[n]
                )
            ) > 0
        ):
            ax.plot(
                nb_gt[n, :, 0],
                nb_gt[n, :, 1],
                color="navy",
                lw=1.0,
                alpha=0.30,
                label=(
                    "neighbor GT"
                    if first_neighbor_gt
                    else None
                ),
                zorder=11,
            )

            first_neighbor_gt = False

    # =========================================================
    # Ego history
    # =========================================================

    _plot_traj_with_points(
        ax,
        ego_hist,
        color="red",
        label="ego history",
        lw=2.0,
        alpha=0.95,
        markersize=14,
        marker_alpha=0.8,
        zorder=20,
    )

    # =========================================================
    # Ego GT
    # =========================================================

    ax.plot(
        ego_gt[:, 0],
        ego_gt[:, 1],
        color="darkred",
        lw=1.2,
        alpha=0.45,
        linestyle="--",
        zorder=19,
    )

    ax.scatter(
        ego_gt[:, 0],
        ego_gt[:, 1],
        marker="x",
        color="darkred",
        s=22,
        label="ego GT",
        zorder=21,
    )

    # =========================================================
    # K muestras Vanilla VAE
    # =========================================================

    for k in range(K):

        _plot_traj_with_points(
            ax,
            ego_samples[k],
            color=sample_colors[k],
            label="VAE samples" if k == 0 else None,
            lw=1.2,
            alpha=0.42,
            markersize=7,
            marker_alpha=0.32,
            zorder=14,
        )

        # Conexión último observado -> primera predicción
        ax.plot(
            [
                ego_hist[-1, 0],
                ego_samples[k, 0, 0],
            ],
            [
                ego_hist[-1, 1],
                ego_samples[k, 0, 1],
            ],
            color=sample_colors[k],
            lw=0.7,
            alpha=0.15,
            zorder=13,
        )

    # =========================================================
    # Trayectoria FINAL
    # =========================================================

    _plot_traj_with_points(
        ax,
        ego_pred,
        color="orange",
        label="final ego trajectory",
        lw=2.8,
        alpha=1.0,
        markersize=18,
        marker_alpha=0.90,
        zorder=30,
    )

    ax.plot(
        [
            ego_hist[-1, 0],
            ego_pred[0, 0],
        ],
        [
            ego_hist[-1, 1],
            ego_pred[0, 1],
        ],
        color="orange",
        lw=1.2,
        alpha=0.5,
        zorder=29,
    )

    # =========================================================
    # Marcar muestra seleccionada, si existe
    # =========================================================

    selected_idx = sample.get(
        "selected_idx",
        None,
    )

    if selected_idx is not None:

        selected_idx = int(
            selected_idx
        )

        if (
            0 <= selected_idx < K
        ):

            selected_traj = (
                ego_samples[
                    selected_idx
                ]
            )

            ax.plot(
                selected_traj[:, 0],
                selected_traj[:, 1],
                color="black",
                lw=2.0,
                alpha=0.75,
                linestyle="--",
                label=(
                    f"selected sample "
                    f"{selected_idx}"
                ),
                zorder=25,
            )

    # =========================================================
    # Título
    # =========================================================

    select_mode = sample.get(
        "vae_select_mode",
        None,
    )

    # Título temporalmente desactivado:
    # title = f"Vanilla VAE (K={K})"
    # if select_mode is not None:
    #     title += f" | {select_mode}"
    # ax.set_title(title)

    ax.set_aspect(
        "equal",
        adjustable="box",
    )

    ax.grid(
        True,
        alpha=0.12,
    )

    _style_axes(ax)

    plt.tight_layout()

    # =========================================================
    # Guardar
    # =========================================================

    if save_path is not None:

        _ensure_dir(
            save_path
        )

        out = os.path.join(
            save_path,
            (
                f"vanilla_vae_sample_"
                f"{sample_id:04d}.pdf"
            ),
        )

        plt.savefig(
            out,
            bbox_inches="tight",
        )
        _save_separate_legend(ax, save_path, filename="vanilla_vae_legend.pdf")

    plt.close(fig)
# =========================================================
# Dispatcher
# =========================================================
def save_visualizations_from_samples(
    samples_data,
    save_path,
    predictor_type="standard",
    map_root=None,
    map_radius=7.0,
    dataset="eth_ucy",
):
    """
    samples_data: list of dicts.
      - standard_topk: keys ego_hist/ego_gt/ego_topk_trajs/...
      - vae_final: keys ego_hist/ego_gt/ego_pred/...
      - vae_multi: keys ego_samples_trajs/neighbor_samples_preds/...

    Extras opcionales por sample:
      - scene_id, ego_center, map_segments, map_mask, attn_ego
    """
    _ensure_dir(save_path)

    for i, data in enumerate(samples_data):
        kind = data.get("kind", None)

        sample_id = int(
            data.get("sample_idx", i)
        )

        if kind == "standard_topk":
            plot_ego_topk_modes(
                ego_hist=data["ego_hist"],
                ego_gt=data["ego_gt"],
                ego_topk_trajs=np.asarray(data["ego_topk_trajs"]),
                ego_topk_scores=np.asarray(data["ego_topk_scores"]) if "ego_topk_scores" in data else None,
                ego_topk_nb_preds=np.asarray(data["ego_topk_nb_preds"]) if "ego_topk_nb_preds" in data else None,
                neighbors_hist=np.asarray(data["neighbors_hist"]) if "neighbors_hist" in data else None,
                neighbors_valid=np.asarray(data["neighbors_valid"]) if "neighbors_valid" in data else None,
                neighbors_gt=np.asarray(data["neighbors_gt"]) if "neighbors_gt" in data else None,
                save_path=save_path,
                sample_id=sample_id,
                predictor_type=predictor_type,
                sample_meta=data,
                map_root=map_root,
                map_radius=map_radius,
                dataset=dataset,
            )

        elif kind == "vae_final":
            plot_vae_final_scenario(
                sample=data,
                save_path=save_path,
                sample_id=sample_id,
                map_root=map_root,
                map_radius=map_radius,
                dataset=dataset,
            )

        elif kind == "vae_multi":
            plot_vae_multisample_scenarios(
                sample=data,
                save_path=save_path,
                sample_id=sample_id,
                map_root=map_root,
                map_radius=map_radius,
                dataset=dataset,
            )

        elif kind == "vanilla_vae":

            plot_vanilla_vae_scenario(
                sample=data,
                save_path=save_path,
                sample_id=sample_id,
                map_root=map_root,
                map_radius=map_radius,
                dataset=dataset,
            )

        elif kind == "vae_all_samples":
            plot_vae_all_samples_scenario(
                sample=data,
                save_path=save_path,
                sample_id=sample_id,
                map_root=map_root,
                map_radius=map_radius,
                dataset=dataset,
            )

        elif kind == "prediction_multi":

            plot_prediction_multisample_scenario(
                sample=data,
                save_path=save_path,
                sample_id=int(data.get("sample_idx", i)),
            )

        else:
            # Si llega algún sample desconocido, no rompemos.
            continue

def plot_prediction_multisample_scenario(
    sample,
    save_path=None,
    sample_id=0,
):
    """
    Prediction-only, manteniendo el mismo estilo de
    plot_vae_multisample_scenarios().

    sample:
        agents_hist:  (A,Tobs,2)
        agents_gt:    (A,Tpred,2)
        predictions:  (K,A,Tpred,2)
        agent_mask:   (A,)
    """

    agents_hist = np.asarray(
        sample["agents_hist"],
        dtype=np.float32,
    )

    agents_gt = np.asarray(
        sample["agents_gt"],
        dtype=np.float32,
    )

    predictions = np.asarray(
        sample["predictions"],
        dtype=np.float32,
    )

    agent_mask = np.asarray(
        sample["agent_mask"]
    ).astype(bool)

    K = predictions.shape[0]
    A = agents_hist.shape[0]

    # =========================================================
    # Mismos colores que VAE multi
    # =========================================================
    cmap = plt.get_cmap("turbo")

    sample_colors = [
        cmap(k / max(K - 1, 1))
        for k in range(K)
    ]

    # =========================================================
    # Figura
    # =========================================================
    fig, ax = plt.subplots(
        1,
        1,
        figsize=(7.0, 7.0),
        dpi=150,
    )

    # =========================================================
    # Historia + GT de los agentes
    # =========================================================
    first_hist = True
    first_gt = True

    for a in range(A):

        if not agent_mask[a]:
            continue

        hist = agents_hist[a]
        gt = agents_gt[a]

        # ---------------------------------------------
        # Historia observada
        # Igual al historial de neighbors del VAE viejo
        # ---------------------------------------------
        ax.plot(
            hist[:, 0],
            hist[:, 1],
            color="gray",
            lw=1.0,
            alpha=0.30,
            label="history" if first_hist else None,
        )

        # último punto observado
        ax.scatter(
            hist[-1, 0],
            hist[-1, 1],
            color="gray",
            s=18,
            alpha=0.75,
            zorder=18,
        )

        first_hist = False

        # ---------------------------------------------
        # Ground truth
        # Igual al GT de neighbors del VAE viejo
        # ---------------------------------------------
        ax.plot(
            gt[:, 0],
            gt[:, 1],
            color="navy",
            lw=1.0,
            alpha=0.30,
            label="ground truth" if first_gt else None,
        )

        first_gt = False

    # =========================================================
    # K muestras del VAE
    # =========================================================
    for k in range(K):

        color_k = sample_colors[k]

        for a in range(A):

            if not agent_mask[a]:
                continue

            pred_ka = predictions[k, a]

            if np.sum(np.abs(pred_ka)) <= 1e-6:
                continue

            # Mismo helper usado en VAE multi
            _plot_traj_with_points(
                ax,
                pred_ka,
                color=color_k,
                label="predictions" if k == 0 else None,
                lw=0.9,
                alpha=0.22,
                markersize=5,
                marker_alpha=0.20,
                zorder=13,
            )

    # =========================================================
    # Título / formato
    # =========================================================
    num_valid = int(agent_mask.sum())

    # Título temporalmente desactivado:
    # ax.set_title(
    #     f"Prediction-only | sample={sample_id} | K={K} | agents={num_valid}"
    # )

    ax.set_aspect(
        "equal",
        adjustable="box"
    )

    ax.grid(
        True,
        alpha=0.12
    )

    _style_axes(ax)

    plt.tight_layout()

    # =========================================================
    # Guardar
    # =========================================================
    if save_path is not None:

        _ensure_dir(save_path)

        out = os.path.join(
            save_path,
            f"prediction_multi_sample_{sample_id:04d}.pdf"
        )

        plt.savefig(
            out,
            bbox_inches="tight"
        )
        _save_separate_legend(ax, save_path, filename="prediction_multi_legend.pdf")

    plt.close(fig)
