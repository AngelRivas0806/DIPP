import os
import argparse
import numpy as np
import matplotlib.pyplot as plt

from utils.map_util import load_obstacles_polylines, point_in_any_polygon
from utils.train_utils import get_scene_names


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def is_valid_traj(traj):
    xy = traj[:, :2]
    return np.abs(xy).sum() > 1e-6


def point_inside_obstacles(point, polygons):
    return point_in_any_polygon(
        point,
        polygons,
        include_boundary=True,
    )


def trajectory_inside_mask(traj_xy, polygons):
    return np.array([
        point_inside_obstacles(p, polygons)
        for p in traj_xy
    ], dtype=bool)


def plot_scene(
    sid,
    scene_name,
    ego,
    neighbors,
    gt,
    scene_ids,
    polygons,
    output_path,
    show_ego=True,
):
    mask_scene = scene_ids == sid
    indices = np.where(mask_scene)[0]

    fig, ax = plt.subplots(figsize=(14, 9))

    # =========================================================
    # OBSTACULOS
    # =========================================================
    for poly_idx, poly in enumerate(polygons):

        poly = np.asarray(poly, dtype=np.float32)

        if len(poly) < 2:
            continue

        closed = poly

        if (
            len(poly) >= 3
            and np.linalg.norm(poly[0] - poly[-1]) > 1e-6
        ):
            closed = np.vstack([poly, poly[0]])

        if len(poly) >= 3:
            ax.fill(
                closed[:, 0],
                closed[:, 1],
                alpha=0.20,
                color="black",
                zorder=1,
            )

        ax.plot(
            closed[:, 0],
            closed[:, 1],
            linewidth=2.0,
            color="black",
            zorder=2,
        )

        # numero del obstaculo
        center = np.mean(poly[:, :2], axis=0)

        ax.text(
            center[0],
            center[1],
            f"O{poly_idx}",
            fontsize=11,
            fontweight="bold",
            ha="center",
            va="center",
            bbox=dict(
                facecolor="white",
                alpha=0.7,
                edgecolor="black",
            ),
            zorder=50,
        )

    # =========================================================
    # CONTADORES
    # =========================================================
    total_ped_trajs = 0
    collision_ped_trajs = 0
    total_points = 0
    collision_points = 0

    obstacle_hits = {
        i: 0
        for i in range(len(polygons))
    }

    # =========================================================
    # TODAS LAS MUESTRAS DE LA ESCENA
    # =========================================================
    for idx in indices:

        # -----------------------------------------------------
        # Ego
        # -----------------------------------------------------
        if show_ego:

            ego_hist = ego[idx, :, :2]
            ego_gt = gt[idx, 0, :, :2]

            if np.abs(ego_hist).sum() > 1e-6:
                ax.plot(
                    ego_hist[:, 0],
                    ego_hist[:, 1],
                    linewidth=0.7,
                    alpha=0.15,
                    color="blue",
                    zorder=4,
                )

            if np.abs(ego_gt).sum() > 1e-6:
                ax.plot(
                    ego_gt[:, 0],
                    ego_gt[:, 1],
                    linewidth=0.7,
                    alpha=0.15,
                    color="deepskyblue",
                    zorder=4,
                )

        # -----------------------------------------------------
        # Peatones GT
        # -----------------------------------------------------
        ped_gt_all = gt[idx, 1:, :, :]

        for n in range(ped_gt_all.shape[0]):

            ped_gt = ped_gt_all[n]

            if not is_valid_traj(ped_gt):
                continue

            xy = ped_gt[:, :2]

            total_ped_trajs += 1
            total_points += len(xy)

            inside = trajectory_inside_mask(
                xy,
                polygons,
            )

            num_inside = int(inside.sum())
            collision_points += num_inside

            # contar por obstaculo
            for poly_idx, poly in enumerate(polygons):

                inside_poly = np.array([
                    point_in_any_polygon(
                        p,
                        [poly],
                        include_boundary=True,
                    )
                    for p in xy
                ], dtype=bool)

                obstacle_hits[poly_idx] += int(
                    inside_poly.sum()
                )

            # -------------------------------------------------
            # Trayectoria sin conflicto
            # -------------------------------------------------
            if not inside.any():

                ax.plot(
                    xy[:, 0],
                    xy[:, 1],
                    linewidth=0.8,
                    alpha=0.12,
                    color="gray",
                    zorder=5,
                )

            # -------------------------------------------------
            # Trayectoria conflictiva
            # -------------------------------------------------
            else:

                collision_ped_trajs += 1

                ax.plot(
                    xy[:, 0],
                    xy[:, 1],
                    linewidth=1.5,
                    alpha=0.75,
                    color="red",
                    zorder=10,
                )

                bad_points = xy[inside]

                ax.scatter(
                    bad_points[:, 0],
                    bad_points[:, 1],
                    s=18,
                    marker="x",
                    linewidths=1.2,
                    color="red",
                    zorder=20,
                )

    # =========================================================
    # METRICAS
    # =========================================================
    traj_rate = (
        collision_ped_trajs
        / max(total_ped_trajs, 1)
    )

    point_rate = (
        collision_points
        / max(total_points, 1)
    )

    # =========================================================
    # TEXTO LATERAL
    # =========================================================
    stats_text = (
        f"Pedestrian GT\n"
        f"Trajectories: {total_ped_trajs}\n"
        f"Colliding trajectories: {collision_ped_trajs}\n"
        f"Trajectory rate: {traj_rate:.3%}\n"
        f"\n"
        f"Points: {total_points}\n"
        f"Points inside obstacles: {collision_points}\n"
        f"Point rate: {point_rate:.3%}"
    )

    ax.text(
        0.01,
        0.99,
        stats_text,
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment="top",
        bbox=dict(
            boxstyle="round",
            facecolor="white",
            alpha=0.85,
        ),
        zorder=100,
    )

    # =========================================================
    # TÍTULO
    # =========================================================
    ax.set_title(
        f"{scene_name}\n"
        f"GT pedestrian trajectories vs obstacle map"
    )

    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_aspect(
        "equal",
        adjustable="box",
    )

    ax.grid(
        True,
        alpha=0.2,
    )

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=220,
        bbox_inches="tight",
    )

    plt.close(fig)

    # =========================================================
    # RESULTADOS CONSOLA
    # =========================================================
    print("\n" + "=" * 70)
    print(scene_name)
    print("=" * 70)

    print(
        f"Pedestrian trajectories: "
        f"{total_ped_trajs}"
    )

    print(
        f"Colliding trajectories: "
        f"{collision_ped_trajs}"
    )

    print(
        f"Trajectory collision rate: "
        f"{traj_rate:.6f}"
    )

    print(
        f"GT points: "
        f"{total_points}"
    )

    print(
        f"Points inside obstacles: "
        f"{collision_points}"
    )

    print(
        f"Point collision rate: "
        f"{point_rate:.6f}"
    )

    print("\nObstacle ranking:")

    for poly_idx, count in sorted(
        obstacle_hits.items(),
        key=lambda x: x[1],
        reverse=True,
    ):

        print(
            f"  O{poly_idx:02d}: "
            f"{count:5d} GT points"
        )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--npz",
        type=str,
        default="DIPP_model/data/datathor/test/data.npz",
    )

    parser.add_argument(
        "--map_root",
        type=str,
        default="mapa",
    )

    parser.add_argument(
        "--dataset",
        type=str,
        default="thor_magni",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="thor_gt_map_overlays",
    )

    parser.add_argument(
        "--hide_ego",
        action="store_true",
    )

    args = parser.parse_args()

    ensure_dir(
        args.output_dir
    )

    # =========================================================
    # CARGAR DATOS
    # =========================================================
    data = np.load(
        args.npz,
        allow_pickle=False,
    )

    required = [
        "ego",
        "neighbors",
        "gt_future_states",
        "scene_id",
    ]

    for key in required:

        if key not in data.files:

            raise ValueError(
                f"Falta key '{key}' "
                f"en {args.npz}"
            )

    ego = data["ego"].astype(
        np.float32
    )

    neighbors = data["neighbors"].astype(
        np.float32
    )

    gt = data["gt_future_states"].astype(
        np.float32
    )

    scene_ids = data["scene_id"].astype(
        np.int64
    )

    # =========================================================
    # MAPAS
    # =========================================================
    scene_names = get_scene_names(
        args.dataset
    )

    polys_by_scene = load_obstacles_polylines(
        args.map_root,
        dataset=args.dataset,
    )

    # =========================================================
    # UNA FIGURA POR ESCENA
    # =========================================================
    for sid, scene_name in enumerate(
        scene_names
    ):

        polygons = polys_by_scene.get(
            sid,
            [],
        )

        output_path = os.path.join(
            args.output_dir,
            f"{scene_name}_GT_vs_map.png",
        )

        plot_scene(
            sid=sid,
            scene_name=scene_name,
            ego=ego,
            neighbors=neighbors,
            gt=gt,
            scene_ids=scene_ids,
            polygons=polygons,
            output_path=output_path,
            show_ego=not args.hide_ego,
        )

        print(
            f"[SAVE] {output_path}"
        )


if __name__ == "__main__":
    main()