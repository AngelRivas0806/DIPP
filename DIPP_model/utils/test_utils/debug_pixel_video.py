import os
import argparse

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def read_video_frame(video_path, annotation_frame, offset=-1):

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise RuntimeError(
            f"No se pudo abrir: {video_path}"
        )

    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    video_idx = int(
        annotation_frame + offset
    )

    if video_idx < 0 or video_idx >= total:
        raise ValueError(
            f"video_idx={video_idx} fuera de rango "
            f"(0..{total-1})"
        )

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

    return frame, video_idx, video_idx / fps


def load_pixel_csv(path):

    df = pd.read_csv(
        path,
        header=None,
        names=[
            "frame",
            "ped_id",
            "x",
            "y"
        ]
    )

    df["frame"] = (
        df["frame"]
        .astype(int)
    )

    df["ped_id"] = (
        df["ped_id"]
        .astype(int)
    )

    return df


def normalized_to_pixel(
    rows,
    width,
    height,
    mode="normal"
):

    x = rows["x"].to_numpy()
    y = rows["y"].to_numpy()

    if mode == "normal":

        u = x * width
        v = y * height

    elif mode == "swap":

        # probar intercambio explícito
        u = y * height
        v = x * width

    else:
        raise ValueError(mode)

    return np.column_stack(
        [u, v]
    )


def draw_points(
    ax,
    pixels,
    pids,
    color,
    label,
    marker="o"
):

    if len(pixels) == 0:
        return

    ax.scatter(
        pixels[:, 0],
        pixels[:, 1],
        s=100,
        facecolors="none",
        edgecolors=color,
        linewidths=2.5,
        marker=marker,
        label=label,
        zorder=20,
    )

    for (
        u,
        v
    ), pid in zip(
        pixels,
        pids
    ):

        ax.text(
            u + 5,
            v - 5,
            str(pid),
            color=color,
            fontsize=9,
            fontweight="bold",
            zorder=21,
        )


def main():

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
        ]
    )

    parser.add_argument(
        "--frame",
        type=int,
        required=True
    )

    parser.add_argument(
        "--video_offset",
        type=int,
        default=-1
    )

    parser.add_argument(
        "--output",
        default=None
    )


    args = parser.parse_args()
    project_root = os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )

    args.scene_root = os.path.abspath(
        os.path.join(
            project_root,
            "..",
            "datasets",
            args.scene
        )
    )

    if args.output is None:
        args.output = os.path.join(
            project_root,
            "..",
            "thesis_figures",
            f"debug_pixel_{args.scene}_{args.frame}.png"
        )

    video_path = os.path.join(
        args.scene_root,
        "video.avi"
    )

    pixel_path = os.path.join(
        args.scene_root,
        "pixel_pos.csv"
    )


    # ========================================================
    # VIDEO
    # ========================================================

    frame, video_idx, time_sec = (
        read_video_frame(
            video_path,
            args.frame,
            args.video_offset
        )
    )

    height, width = frame.shape[:2]

    print("\n========================================")
    print("VIDEO")
    print("========================================")

    print(
        f"annotation frame : {args.frame}"
    )

    print(
        f"OpenCV frame     : {video_idx}"
    )

    print(
        f"time             : {time_sec:.2f} s"
    )

    print(
        f"resolution       : {width} x {height}"
    )

    # ========================================================
    # CSV
    # ========================================================

    df_pixel = load_pixel_csv(
        pixel_path
    )


    a = df_pixel[
        df_pixel["frame"] == args.frame
    ].copy()



    print("\n========================================")
    print("PIXEL_POS.CSV")
    print("========================================")

    print(a)


    # ========================================================
    # Convenciones
    # ========================================================

    px_normal = normalized_to_pixel(
        a,
        width,
        height,
        mode="normal"
    )

    px_swap = normalized_to_pixel(
        a,
        width,
        height,
        mode="swap"
    )

    # ========================================================
    # PRINT
    # ========================================================
    print("\nNORMAL:")
    for pid, xy in zip(
        a["ped_id"],
        px_normal
    ):
        print(
            f"ped={pid:4d} -> "
            f"({xy[0]:7.2f}, {xy[1]:7.2f})"
        )

    print("\nSWAPPED:")
    for pid, xy in zip(
        a["ped_id"],
        px_swap
    ):
        print(
            f"ped={pid:4d} -> "
            f"({xy[0]:7.2f}, {xy[1]:7.2f})"
        )


    # ========================================================
    # FIGURE
    # ========================================================

    fig, ax = plt.subplots(
        figsize=(12, 9)
    )

    ax.imshow(
        frame
    )

    draw_points(
        ax,
        px_normal,
        a["ped_id"].to_numpy(),
        color="red",
        label="pixel_pos NORMAL",
        marker="o"
    )

    draw_points(
        ax,
        px_swap,
        a["ped_id"].to_numpy(),
        color="cyan",
        label="pixel_pos SWAPPED",
        marker="s"
    )

    ax.set_xlim(
        0,
        width
    )

    ax.set_ylim(
        height,
        0
    )

    ax.set_title(
        f"{args.scene} | annotation frame={args.frame} | "
        f"video frame={video_idx}"
    )

    ax.legend(
        loc="upper right"
    )

    ax.axis("off")

    plt.tight_layout()

    os.makedirs(
        os.path.dirname(args.output)
        or ".",
        exist_ok=True
    )

    plt.savefig(
        args.output,
        dpi=300,
        bbox_inches="tight"
    )

    print(
        f"\n[OK] Guardado en:\n{args.output}"
    )

    plt.show()


if __name__ == "__main__":
    main()