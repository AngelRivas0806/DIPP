import os
import argparse
import numpy as np
import matplotlib.pyplot as plt

from utils.map_util import load_obstacles_polylines, point_in_any_polygon
from utils.train_utils import get_scene_names


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def is_valid_future(traj):
    """
    traj: (T, F), usamos x,y.
    Consideramos válida una trayectoria si no es completamente cero.
    """
    xy = traj[:, :2]
    return np.abs(xy).sum() > 1e-6


def trajectory_collision_info(traj_xy, polygons):
    """
    traj_xy: (T,2)

    Returns
    -------
    inside : (T,) bool
        True si el punto GT está dentro de algún obstáculo.
    """
    inside = np.array([
        point_in_any_polygon(
            p,
            polygons,
            include_boundary=True,
        )
        for p in traj_xy
    ], dtype=bool)

    return inside


def plot_problematic_sample(
    sample_idx,
    scene_name,
    ego_hist,
    ego_gt,
    neighbors_hist,
    neighbors_gt,
    valid_neighbors,
    polygons,
    colliding_neighbors,
    output_path,
):
    fig, ax = plt.subplots(figsize=(10, 9))

    # =========================================================
    # Obstáculos
    # =========================================================
    for poly in polygons:
        poly = np.asarray(poly, dtype=np.float32)

        if len(poly) == 0:
            continue

        if len(poly) >= 3:
            closed = poly
            if np.linalg.norm(poly[0] - poly[-1]) > 1e-6:
                closed = np.vstack([poly, poly[0]])

            ax.fill(
                closed[:, 0],
                closed[:, 1],
                alpha=0.18,
                color="black",
            )

            ax.plot(
                closed[:, 0],
                closed[:, 1],
                linewidth=1.5,
                color="black",
            )
        else:
            ax.plot(
                poly[:, 0],
                poly[:, 1],
                linewidth=1.5,
                color="black",
            )

    # =========================================================
    # Ego
    # =========================================================
    ax.plot(
        ego_hist[:, 0],
        ego_hist[:, 1],
        marker="o",
        linewidth=2.0,
        label="Ego history",
    )

    ax.plot(
        ego_gt[:, 0],
        ego_gt[:, 1],
        marker="o",
        linestyle="--",
        linewidth=2.0,
        label="Ego GT",
    )

    # =========================================================
    # Peatones
    # =========================================================
    for n in range(neighbors_gt.shape[0]):

        if not valid_neighbors[n]:
            continue

        hist = neighbors_hist[n, :, :2]
        gt = neighbors_gt[n, :, :2]

        # historial
        if np.abs(hist).sum() > 1e-6:
            ax.plot(
                hist[:, 0],
                hist[:, 1],
                linewidth=1.0,
                alpha=0.6,
            )

        is_problem = n in colliding_neighbors

        if is_problem:
            ax.plot(
                gt[:, 0],
                gt[:, 1],
                marker="o",
                linewidth=2.8,
                label=f"Ped {n} GT COLLISION",
            )
        else:
            ax.plot(
                gt[:, 0],
                gt[:, 1],
                linewidth=1.2,
                alpha=0.5,
            )

        # marcar puntos dentro de obstáculo
        if is_problem:
            inside = trajectory_collision_info(
                gt,
                polygons,
            )

            bad_points = gt[inside]

            if len(bad_points) > 0:
                ax.scatter(
                    bad_points[:, 0],
                    bad_points[:, 1],
                    s=90,
                    marker="x",
                    linewidths=3,
                    label=f"Ped {n} inside obstacle",
                )

    ax.set_title(
        f"{scene_name} | sample={sample_idx} | "
        f"problematic pedestrians={len(colliding_neighbors)}"
    )

    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.25)

    # evitar leyenda gigantesca
    handles, labels = ax.get_legend_handles_labels()
    unique = {}

    for h, l in zip(handles, labels):
        if l not in unique:
            unique[l] = h

    ax.legend(
        unique.values(),
        unique.keys(),
        loc="best",
        fontsize=8,
    )

    plt.tight_layout()
    plt.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(fig)


def main():

    parser = argparse.ArgumentParser(
        description="Validate THOR-MAGNI GT trajectories against obstacle maps."
    )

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
        default="thor_map_validation",
    )

    parser.add_argument(
        "--max_images_per_scene",
        type=int,
        default=10,
    )

    args = parser.parse_args()

    ensure_dir(args.output_dir)

    # =========================================================
    # Cargar NPZ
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
                f"Falta key '{key}' en {args.npz}. "
                f"Keys disponibles: {data.files}"
            )

    ego = data["ego"].astype(np.float32)
    neighbors = data["neighbors"].astype(np.float32)
    gt = data["gt_future_states"].astype(np.float32)
    scene_ids = data["scene_id"].astype(np.int64)

    print("=" * 70)
    print("THOR MAP VALIDATION")
    print("=" * 70)
    print("NPZ:", args.npz)
    print("ego:", ego.shape)
    print("neighbors:", neighbors.shape)
    print("gt:", gt.shape)
    print("scene_id:", scene_ids.shape)
    print("=" * 70)

    # =========================================================
    # Mapas
    # =========================================================
    scene_names = get_scene_names(args.dataset)

    polys_by_scene = load_obstacles_polylines(
        args.map_root,
        dataset=args.dataset,
    )

    # =========================================================
    # Estadísticas
    # =========================================================
    stats = {}

    for sid, scene_name in enumerate(scene_names):

        stats[sid] = {
            "scene_name": scene_name,

            "samples": 0,

            "ped_points": 0,
            "ped_collision_points": 0,

            "ped_trajectories": 0,
            "ped_collision_trajectories": 0,

            "ego_points": 0,
            "ego_collision_points": 0,

            "ego_trajectories": 0,
            "ego_collision_trajectories": 0,

            "problematic_samples": [],
        }

    image_counter = {
        sid: 0
        for sid in range(len(scene_names))
    }

    # =========================================================
    # Recorrer muestras
    # =========================================================
    for i in range(len(ego)):

        sid = int(scene_ids[i])

        if sid not in stats:
            print(
                f"[WARN] sample {i}: scene_id={sid} "
                "no está definido."
            )
            continue

        polygons = polys_by_scene.get(
            sid,
            [],
        )

        s = stats[sid]
        s["samples"] += 1

        # =====================================================
        # Ego GT
        # gt[:,0] = ego
        # gt[:,1:] = vecinos
        # =====================================================
        ego_gt = gt[i, 0, :, :2]

        if is_valid_future(gt[i, 0]):

            ego_inside = trajectory_collision_info(
                ego_gt,
                polygons,
            )

            s["ego_points"] += len(ego_inside)

            s["ego_collision_points"] += int(
                ego_inside.sum()
            )

            s["ego_trajectories"] += 1

            if ego_inside.any():
                s["ego_collision_trajectories"] += 1

        # =====================================================
        # Vecinos GT
        # =====================================================
        neighbors_gt = gt[i, 1:, :, :]

        valid_neighbors = np.array([
            is_valid_future(neighbors_gt[n])
            for n in range(neighbors_gt.shape[0])
        ])

        colliding_neighbors = []

        for n in range(neighbors_gt.shape[0]):

            if not valid_neighbors[n]:
                continue

            ped_gt = neighbors_gt[n, :, :2]

            inside = trajectory_collision_info(
                ped_gt,
                polygons,
            )

            s["ped_points"] += len(inside)

            s["ped_collision_points"] += int(
                inside.sum()
            )

            s["ped_trajectories"] += 1

            if inside.any():

                s["ped_collision_trajectories"] += 1

                colliding_neighbors.append(n)

        # =====================================================
        # Guardar muestras problemáticas
        # =====================================================
        if len(colliding_neighbors) > 0:

            s["problematic_samples"].append({
                "sample_idx": i,
                "neighbors": colliding_neighbors,
            })

            if (
                image_counter[sid]
                < args.max_images_per_scene
            ):

                scene_dir = os.path.join(
                    args.output_dir,
                    scene_names[sid],
                )

                ensure_dir(scene_dir)

                output_path = os.path.join(
                    scene_dir,
                    f"sample_{i:06d}.png",
                )

                plot_problematic_sample(
                    sample_idx=i,
                    scene_name=scene_names[sid],
                    ego_hist=ego[i, :, :2],
                    ego_gt=ego_gt,
                    neighbors_hist=neighbors[i],
                    neighbors_gt=neighbors_gt,
                    valid_neighbors=valid_neighbors,
                    polygons=polygons,
                    colliding_neighbors=colliding_neighbors,
                    output_path=output_path,
                )

                image_counter[sid] += 1

    # =========================================================
    # Reporte
    # =========================================================
    report_path = os.path.join(
        args.output_dir,
        "report.txt",
    )

    lines = []

    lines.append("=" * 70)
    lines.append("THOR-MAGNI MAP VALIDATION")
    lines.append("=" * 70)

    for sid in range(len(scene_names)):

        s = stats[sid]

        ped_point_rate = (
            s["ped_collision_points"]
            / max(s["ped_points"], 1)
        )

        ped_traj_rate = (
            s["ped_collision_trajectories"]
            / max(s["ped_trajectories"], 1)
        )

        ego_point_rate = (
            s["ego_collision_points"]
            / max(s["ego_points"], 1)
        )

        ego_traj_rate = (
            s["ego_collision_trajectories"]
            / max(s["ego_trajectories"], 1)
        )

        lines.append("")
        lines.append("=" * 70)
        lines.append(
            f"Scene {sid}: {s['scene_name']}"
        )
        lines.append("=" * 70)

        lines.append(
            f"Samples: {s['samples']}"
        )

        lines.append("")
        lines.append("Pedestrian GT:")
        lines.append(
            f"  Points evaluated: "
            f"{s['ped_points']}"
        )
        lines.append(
            f"  Points inside obstacles: "
            f"{s['ped_collision_points']}"
        )
        lines.append(
            f"  Point collision rate: "
            f"{ped_point_rate:.6f}"
        )

        lines.append(
            f"  Trajectories evaluated: "
            f"{s['ped_trajectories']}"
        )
        lines.append(
            f"  Trajectories touching obstacle: "
            f"{s['ped_collision_trajectories']}"
        )
        lines.append(
            f"  Trajectory collision rate: "
            f"{ped_traj_rate:.6f}"
        )

        lines.append("")
        lines.append("Ego GT:")
        lines.append(
            f"  Points evaluated: "
            f"{s['ego_points']}"
        )
        lines.append(
            f"  Points inside obstacles: "
            f"{s['ego_collision_points']}"
        )
        lines.append(
            f"  Point collision rate: "
            f"{ego_point_rate:.6f}"
        )

        lines.append(
            f"  Trajectories evaluated: "
            f"{s['ego_trajectories']}"
        )
        lines.append(
            f"  Trajectories touching obstacle: "
            f"{s['ego_collision_trajectories']}"
        )
        lines.append(
            f"  Trajectory collision rate: "
            f"{ego_traj_rate:.6f}"
        )

        lines.append(
            f"  Problematic samples: "
            f"{len(s['problematic_samples'])}"
        )

    report = "\n".join(lines)

    print(report)

    with open(
        report_path,
        "w",
    ) as f:
        f.write(report)

    # =========================================================
    # CSV de muestras problemáticas
    # =========================================================
    csv_path = os.path.join(
        args.output_dir,
        "problematic_samples.csv",
    )

    with open(
        csv_path,
        "w",
    ) as f:

        f.write(
            "scene_id,scene_name,sample_idx,"
            "colliding_neighbors\n"
        )

        for sid in range(len(scene_names)):

            for item in stats[sid]["problematic_samples"]:

                neighbors_str = "|".join(
                    str(n)
                    for n in item["neighbors"]
                )

                f.write(
                    f"{sid},"
                    f"{scene_names[sid]},"
                    f"{item['sample_idx']},"
                    f"{neighbors_str}\n"
                )

    print("")
    print("=" * 70)
    print("FILES")
    print("=" * 70)
    print("Report:", report_path)
    print("Problematic samples:", csv_path)
    print("Images:", args.output_dir)


if __name__ == "__main__":
    main()