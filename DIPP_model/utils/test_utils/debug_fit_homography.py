import os
import argparse

import cv2
import numpy as np
import pandas as pd


# ============================================================
# ARGUMENTOS
# ============================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--scene",
    required=True,
    choices=[
        "eth-hotel",
        "eth-univ",
        "ucy-zara01",
        "ucy-zara02",
        "ucy-univ",
    ],
    help="Escena ETH/UCY a procesar."
)

parser.add_argument(
    "--ransac_threshold",
    type=float,
    default=2.0,
    help="Umbral de reproyección para RANSAC en píxeles."
)

parser.add_argument(
    "--frame",
    type=int,
    default=None,
    help="Frame opcional para imprimir correspondencias individuales."
)

args = parser.parse_args()


# ============================================================
# PATHS
# ============================================================

SCRIPT_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

PROJECT_ROOT = os.path.dirname(
    SCRIPT_DIR
)

SCENE_ROOT = os.path.abspath(
    os.path.join(
        PROJECT_ROOT,
        "..",
        "datasets",
        args.scene
    )
)

video_path = os.path.join(
    SCENE_ROOT,
    "video.avi"
)

world_path = os.path.join(
    SCENE_ROOT,
    "mundo",
    "mun_pos.csv"
)

pixel_path = os.path.join(
    SCENE_ROOT,
    "pixel_pos.csv"
)

output_path = os.path.join(
    SCENE_ROOT,
    "H_world_to_pixel_fitted.txt"
)


print("\n========================================")
print("SCENE")
print("========================================")
print("scene       :", args.scene)
print("scene root  :", SCENE_ROOT)
print("video       :", video_path)
print("world csv   :", world_path)
print("pixel csv   :", pixel_path)


# ============================================================
# COMPROBAR ARCHIVOS
# ============================================================

for path in [
    video_path,
    world_path,
    pixel_path,
]:

    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"No existe:\n{path}"
        )


# ============================================================
# RESOLUCIÓN DEL VIDEO
# ============================================================

cap = cv2.VideoCapture(
    video_path
)

if not cap.isOpened():
    raise RuntimeError(
        f"No se pudo abrir video:\n{video_path}"
    )

WIDTH = int(
    cap.get(
        cv2.CAP_PROP_FRAME_WIDTH
    )
)

HEIGHT = int(
    cap.get(
        cv2.CAP_PROP_FRAME_HEIGHT
    )
)

FPS = float(
    cap.get(
        cv2.CAP_PROP_FPS
    )
)

N_FRAMES = int(
    cap.get(
        cv2.CAP_PROP_FRAME_COUNT
    )
)

cap.release()


print("\n========================================")
print("VIDEO")
print("========================================")

print(
    f"resolution : {WIDTH} x {HEIGHT}"
)

print(
    f"fps        : {FPS}"
)

print(
    f"frames     : {N_FRAMES}"
)


# ============================================================
# CARGAR MUNDO
# ============================================================

world = pd.read_csv(
    world_path,
    header=None,
    names=[
        "frame",
        "ped_id",
        "wx",
        "wy"
    ]
)

world["frame"] = (
    world["frame"]
    .astype(int)
)

world["ped_id"] = (
    world["ped_id"]
    .astype(int)
)


# ============================================================
# CARGAR PIXEL_POS
# ============================================================

pixel = pd.read_csv(
    pixel_path,
    header=None,
    names=[
        "frame",
        "ped_id",
        "px_norm",
        "py_norm"
    ]
)

pixel["frame"] = (
    pixel["frame"]
    .astype(int)
)

pixel["ped_id"] = (
    pixel["ped_id"]
    .astype(int)
)


# ============================================================
# CONVENCIONES DE PIXEL_POS.CSV
# ============================================================

# ------------------------------------------------------------
# NORMAL
#
# u = x_norm * width
# v = y_norm * height
# ------------------------------------------------------------

pixel["px_normal"] = (
    pixel["px_norm"]
    * WIDTH
)

pixel["py_normal"] = (
    pixel["py_norm"]
    * HEIGHT
)


# ------------------------------------------------------------
# SWAPPED
#
# La convención que observamos en ETH-Univ:
#
# u = y_norm * height
# v = x_norm * width
# ------------------------------------------------------------

pixel["px_swap"] = (
    pixel["py_norm"]
    * HEIGHT
)

pixel["py_swap"] = (
    pixel["px_norm"]
    * WIDTH
)


# ============================================================
# UNIR POR FRAME + PED_ID
# ============================================================

merged = pd.merge(
    world,
    pixel,
    on=[
        "frame",
        "ped_id"
    ],
    how="inner"
)


print("\n========================================")
print("CORRESPONDENCIAS")
print("========================================")

print(
    f"world rows  : {len(world)}"
)

print(
    f"pixel rows  : {len(pixel)}"
)

print(
    f"merged rows : {len(merged)}"
)


if len(merged) < 4:
    raise RuntimeError(
        "No hay suficientes correspondencias "
        "para estimar una homografía."
    )


# ============================================================
# WORLD POINTS
# ============================================================

world_points = (
    merged[
        [
            "wx",
            "wy"
        ]
    ]
    .to_numpy(
        dtype=np.float64
    )
)


# ============================================================
# PIXEL POINTS: NORMAL
# ============================================================

pixel_normal = (
    merged[
        [
            "px_normal",
            "py_normal"
        ]
    ]
    .to_numpy(
        dtype=np.float64
    )
)


# ============================================================
# PIXEL POINTS: SWAPPED
# ============================================================

pixel_swap = (
    merged[
        [
            "px_swap",
            "py_swap"
        ]
    ]
    .to_numpy(
        dtype=np.float64
    )
)


# ============================================================
# AJUSTAR HOMOGRAFÍA NORMAL
# ============================================================

H_normal, mask_normal = cv2.findHomography(
    world_points,
    pixel_normal,
    method=cv2.RANSAC,
    ransacReprojThreshold=args.ransac_threshold
)

if H_normal is None:
    raise RuntimeError(
        "No se pudo estimar H_normal."
    )


projected_normal = cv2.perspectiveTransform(
    world_points
    .reshape(-1, 1, 2)
    .astype(np.float32),

    H_normal.astype(
        np.float64
    )
).reshape(-1, 2)


errors_normal = np.linalg.norm(
    projected_normal
    - pixel_normal,
    axis=1
)


# ============================================================
# AJUSTAR HOMOGRAFÍA SWAPPED
# ============================================================

H_swap, mask_swap = cv2.findHomography(
    world_points,
    pixel_swap,
    method=cv2.RANSAC,
    ransacReprojThreshold=args.ransac_threshold
)

if H_swap is None:
    raise RuntimeError(
        "No se pudo estimar H_swap."
    )


projected_swap = cv2.perspectiveTransform(
    world_points
    .reshape(-1, 1, 2)
    .astype(np.float32),

    H_swap.astype(
        np.float64
    )
).reshape(-1, 2)


errors_swap = np.linalg.norm(
    projected_swap
    - pixel_swap,
    axis=1
)


# ============================================================
# ESTADÍSTICAS
# ============================================================

normal_inliers = (
    int(mask_normal.sum())
    if mask_normal is not None
    else 0
)

swap_inliers = (
    int(mask_swap.sum())
    if mask_swap is not None
    else 0
)


print("\n========================================")
print("NORMAL")
print("========================================")

print(
    f"Mean error   : "
    f"{errors_normal.mean():.6f} px"
)

print(
    f"Median error : "
    f"{np.median(errors_normal):.6f} px"
)

print(
    f"Max error    : "
    f"{errors_normal.max():.6f} px"
)

print(
    f"Inliers      : "
    f"{normal_inliers}/{len(merged)}"
)

print("\nH NORMAL WORLD -> PIXEL:")
print(
    H_normal
)


print("\n========================================")
print("SWAPPED")
print("========================================")

print(
    f"Mean error   : "
    f"{errors_swap.mean():.6f} px"
)

print(
    f"Median error : "
    f"{np.median(errors_swap):.6f} px"
)

print(
    f"Max error    : "
    f"{errors_swap.max():.6f} px"
)

print(
    f"Inliers      : "
    f"{swap_inliers}/{len(merged)}"
)

print("\nH SWAPPED WORLD -> PIXEL:")
print(
    H_swap
)


# ============================================================
# ELEGIR MEJOR CONVENCIÓN
# ============================================================

median_normal = float(
    np.median(
        errors_normal
    )
)

median_swap = float(
    np.median(
        errors_swap
    )
)


if median_swap < median_normal:

    convention = "SWAPPED"

    H_best = (
        H_swap
    )

    pixel_best = (
        pixel_swap
    )

    projected_best = (
        projected_swap
    )

    errors_best = (
        errors_swap
    )

    mask_best = (
        mask_swap
    )

else:

    convention = "NORMAL"

    H_best = (
        H_normal
    )

    pixel_best = (
        pixel_normal
    )

    projected_best = (
        projected_normal
    )

    errors_best = (
        errors_normal
    )

    mask_best = (
        mask_normal
    )


print("\n========================================")
print("BEST RESULT")
print("========================================")

print(
    f"Convention   : {convention}"
)

print(
    f"Mean error   : "
    f"{errors_best.mean():.6f} px"
)

print(
    f"Median error : "
    f"{np.median(errors_best):.6f} px"
)

print(
    f"Max error    : "
    f"{errors_best.max():.6f} px"
)

if mask_best is not None:

    print(
        f"Inliers      : "
        f"{int(mask_best.sum())}/{len(mask_best)}"
    )

print("\nH FINAL WORLD -> PIXEL:")
print(
    H_best
)


# ============================================================
# DEBUG OPCIONAL DE UN FRAME
# ============================================================

if args.frame is not None:

    frame_mask = (
        merged["frame"]
        .to_numpy()
        == args.frame
    )

    indices = np.where(
        frame_mask
    )[0]

    print("\n========================================")
    print(
        f"FRAME {args.frame}"
    )
    print("========================================")

    if len(indices) == 0:

        print(
            "No hay correspondencias "
            "para este frame."
        )

    else:

        for i in indices:

            row = merged.iloc[i]

            gt = pixel_best[i]

            pred = projected_best[i]

            error = errors_best[i]

            print(
                f"ped={int(row.ped_id):4d} | "
                f"world=({row.wx:7.3f}, {row.wy:7.3f}) | "
                f"GT=({gt[0]:7.2f}, {gt[1]:7.2f}) | "
                f"H=({pred[0]:7.2f}, {pred[1]:7.2f}) | "
                f"err={error:.4f}px"
            )


# ============================================================
# MOSTRAR PEORES CORRESPONDENCIAS
# ============================================================

worst_indices = np.argsort(
    errors_best
)[-10:][::-1]


print("\n========================================")
print("10 PEORES CORRESPONDENCIAS")
print("========================================")


for i in worst_indices:

    row = merged.iloc[i]

    gt = pixel_best[i]

    pred = projected_best[i]

    print(
        f"frame={int(row.frame):6d} | "
        f"ped={int(row.ped_id):4d} | "
        f"world=({row.wx:7.3f}, {row.wy:7.3f}) | "
        f"GT=({gt[0]:7.2f}, {gt[1]:7.2f}) | "
        f"H=({pred[0]:7.2f}, {pred[1]:7.2f}) | "
        f"err={errors_best[i]:8.3f}px"
    )


# ============================================================
# GUARDAR NUEVA HOMOGRAFÍA
# ============================================================

np.savetxt(
    output_path,
    H_best,
    fmt="%.12e"
)


print("\n========================================")
print("GUARDADO")
print("========================================")

print(
    f"[OK] Convención seleccionada: "
    f"{convention}"
)

print(
    f"[OK] Homografía guardada en:\n"
    f"{output_path}"
)