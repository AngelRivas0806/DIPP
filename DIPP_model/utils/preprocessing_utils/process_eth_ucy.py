import os
import argparse
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from tqdm import tqdm

ETH_UCY_DATASETS = ["eth-hotel", "eth-univ", "ucy-zara01", "ucy-zara02", "ucy-univ"]

@dataclass(frozen=True)
class SeqConfig:
    obs_len: int = 8
    pred_len: int = 12
    fps: float = 2.5
    frame_step: int = 10     # ETH/UCY sampleado cada 10 frames
    sample_step: int = 20    # stride del centro (en unidades del CSV)
    k_neighbors: int = 10
    neighbor_radius: float = 7.0  # metros
    max_agents: int = 50

    @property
    def total_len(self) -> int:
        return self.obs_len + self.pred_len

    @property
    def dt(self) -> np.float32:
        return np.float32(1.0 / self.fps)


def load_csv(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, header=None, names=["frame", "ped_id", "x", "y"])
    df = df.copy()
    df["frame"] = df["frame"].astype(np.int64)
    df["ped_id"] = df["ped_id"].astype(np.int64)
    df["x"] = df["x"].astype(np.float32)
    df["y"] = df["y"].astype(np.float32)
    return df


class TrackIndex:
    def __init__(self, df: pd.DataFrame):
        self.ped_tracks: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        self.frame_index: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

        for pid, g in df.groupby("ped_id", sort=False):
            g = g.sort_values("frame")
            frames = g["frame"].to_numpy(np.int64)
            xy = g[["x", "y"]].to_numpy(np.float32)
            self.ped_tracks[int(pid)] = (frames, xy)

        for f, g in df.groupby("frame", sort=False):
            ped_ids = g["ped_id"].to_numpy(np.int64)
            xy = g[["x", "y"]].to_numpy(np.float32)
            self.frame_index[int(f)] = (ped_ids, xy)

    def get_positions(self, ped_id: int, frames_expected: np.ndarray) -> Optional[np.ndarray]:
        data = self.ped_tracks.get(ped_id)
        if data is None:
            return None

        ped_frames, ped_xy = data
        idx = np.searchsorted(ped_frames, frames_expected)

        if np.any(idx >= ped_frames.size):
            return None
        if np.any(ped_frames[idx] != frames_expected):
            return None

        return ped_xy[idx]  # (T,2)


def compute_vel_acc(xy: np.ndarray, dt: np.float32) -> Tuple[np.ndarray, np.ndarray]:
    if xy.shape[0] < 2:
        v = np.zeros_like(xy, dtype=np.float32)
        a = np.zeros_like(xy, dtype=np.float32)
        return v, a

    v = np.zeros_like(xy, dtype=np.float32)
    v[1:] = (xy[1:] - xy[:-1]) / dt
    v[0] = v[1]

    a = np.zeros_like(v, dtype=np.float32)
    a[1:] = (v[1:] - v[:-1]) / dt
    a[0] = a[1]
    return v, a


def xy_to_feat(xy: np.ndarray, dt: np.float32) -> np.ndarray:
    # 6 features: x,y,vx,vy,ax,ay
    v, a = compute_vel_acc(xy, dt)
    feat = np.zeros((xy.shape[0], 6), dtype=np.float32)
    feat[:, 0:2] = xy
    feat[:, 2:4] = v
    feat[:, 4:6] = a
    return feat


def find_dataset_csvs(datasets_dir: str) -> List[Tuple[str, str]]:
    found = []
    for ds in ETH_UCY_DATASETS:
        p = os.path.join(datasets_dir, ds, "mundo", "mun_pos.csv")
        if os.path.exists(p):
            found.append((ds, p))
    return found

def process_csv_prediction(
    csv_path: str,
    cfg: SeqConfig,
    scene_name: str,
) -> Dict[str, np.ndarray]:

    """
    Preprocessing scene-centric para predicción pura.

    Cada muestra corresponde a UNA ventana temporal de la escena.

    No existe:
        - ego
        - pseudo-ego
        - radio de vecinos
        - selección ego/neighbor

    Todos los peatones válidos de la ventana son tratados
    como agentes equivalentes.

    Devuelve:

        agents:
            (N, A, obs_len, 7)
            [x, y, vx, vy, ax, ay, valid]

        future_agents:
            (N, A, pred_len, 6)

        agent_mask:
            (N, A)

        agent_ids:
            (N, A)

        scene_id:
            (N,)

        center_frame:
            (N,)

    donde A = max_agents.
    """

    df = load_csv(csv_path)
    idx = TrackIndex(df)

    scene_id = ETH_UCY_DATASETS.index(scene_name)

    obs_samples = []
    future_samples = []
    mask_samples = []
    id_samples = []

    scene_ids = []
    center_frames = []

    fs = cfg.frame_step
    stride = cfg.sample_step
    T = cfg.total_len
    A = cfg.max_agents

    all_frames = np.sort(df["frame"].unique())

    if all_frames.size == 0:
        raise ValueError(f"No hay frames en {csv_path}")

    min_center = int(
        all_frames.min() + (cfg.obs_len - 1) * fs
    )

    max_center = int(
        all_frames.max() - cfg.pred_len * fs
    )

    clipped_windows = 0

    for center in tqdm(
        range(min_center, max_center + 1, stride),
        desc=f"prediction {scene_name}",
        leave=False,
    ):

        # El frame central tiene que existir realmente
        center_data = idx.frame_index.get(int(center))

        if center_data is None:
            continue

        start = center - (cfg.obs_len - 1) * fs
        end = center + cfg.pred_len * fs

        frames_expected = np.arange(
            start,
            end + fs,
            fs,
            dtype=np.int64,
        )

        if frames_expected.size != T:
            continue

        # Peatones presentes en el último frame observado
        ped_ids_center, _ = center_data

        valid_agents = []

        for pid in ped_ids_center:

            xy = idx.get_positions(
                int(pid),
                frames_expected,
            )

            # Para esta primera versión exigimos
            # trayectoria completa obs + future
            if xy is None:
                continue

            feat = xy_to_feat(xy, cfg.dt)

            valid_agents.append(
                (int(pid), feat)
            )

        if len(valid_agents) == 0:
            continue

        # Orden determinista
        valid_agents.sort(key=lambda x: x[0])

        if len(valid_agents) > A:
            clipped_windows += 1
            valid_agents = valid_agents[:A]

        # ========================================
        # Padding
        # ========================================

        agents = np.zeros(
            (A, cfg.obs_len, 7),
            dtype=np.float32,
        )

        futures = np.zeros(
            (A, cfg.pred_len, 6),
            dtype=np.float32,
        )

        agent_mask = np.zeros(
            (A,),
            dtype=np.bool_,
        )

        agent_ids = np.full(
            (A,),
            -1,
            dtype=np.int64,
        )

        # ========================================
        # Guardar agentes
        # ========================================

        for a, (pid, feat) in enumerate(valid_agents):

            agents[a, :, :6] = feat[:cfg.obs_len]

            # valid flag
            agents[a, :, 6] = 1.0

            futures[a] = feat[cfg.obs_len:]

            agent_mask[a] = True
            agent_ids[a] = pid

        obs_samples.append(agents)
        future_samples.append(futures)
        mask_samples.append(agent_mask)
        id_samples.append(agent_ids)

        scene_ids.append(scene_id)
        center_frames.append(center)

    print(
        f"[{scene_name}] "
        f"samples={len(obs_samples)}, "
        f"clipped_windows={clipped_windows}"
    )

    # ========================================
    # Dataset vacío
    # ========================================

    if len(obs_samples) == 0:

        return {
            "agents": np.empty(
                (0, A, cfg.obs_len, 7),
                dtype=np.float32,
            ),

            "future_agents": np.empty(
                (0, A, cfg.pred_len, 6),
                dtype=np.float32,
            ),

            "agent_mask": np.empty(
                (0, A),
                dtype=np.bool_,
            ),

            "agent_ids": np.empty(
                (0, A),
                dtype=np.int64,
            ),

            "scene_id": np.empty(
                (0,),
                dtype=np.int16,
            ),

            "center_frame": np.empty(
                (0,),
                dtype=np.int64,
            ),
        }

    return {

        "agents": np.stack(
            obs_samples,
            axis=0,
        ),

        "future_agents": np.stack(
            future_samples,
            axis=0,
        ),

        "agent_mask": np.stack(
            mask_samples,
            axis=0,
        ),

        "agent_ids": np.stack(
            id_samples,
            axis=0,
        ),

        "scene_id": np.asarray(
            scene_ids,
            dtype=np.int16,
        ),

        "center_frame": np.asarray(
            center_frames,
            dtype=np.int64,
        ),
    }

def process_csv_ego_only(csv_path: str, cfg: SeqConfig, scene_name: str) -> Dict[str, np.ndarray]:
    """
    Devuelve:
      ego:             (N, obs_len, 6)
      neighbors:       (N, K, obs_len, 7)  (6 feats + valid flag)
      gt_future_states:(N, K+1, pred_len, 6)

    + Metadatos:
      scene_id:        (N,)
      ego_pid:         (N,)
      center_frame:    (N,)
    """
    df = load_csv(csv_path)
    idx = TrackIndex(df)

    ego_samples: List[np.ndarray] = []
    neigh_samples: List[np.ndarray] = []
    gt_samples: List[np.ndarray] = []

    scene_id = ETH_UCY_DATASETS.index(scene_name)
    scene_ids: List[int] = []
    ego_pids: List[int] = []
    center_frames: List[int] = []

    T = cfg.total_len
    fs = cfg.frame_step
    stride = cfg.sample_step
    K = cfg.k_neighbors
    R = float(cfg.neighbor_radius)

    for pid, (ped_frames, _) in tqdm(idx.ped_tracks.items(),
                                     desc=f"ego_only {scene_name}",
                                     leave=False):

        min_center = int(ped_frames.min() + (cfg.obs_len - 1) * fs)
        max_center = int(ped_frames.max() - cfg.pred_len * fs)

        for center in range(min_center, max_center + 1, stride):
            j = np.searchsorted(ped_frames, center)
            if j >= ped_frames.size or ped_frames[j] != center:
                continue

            start = center - (cfg.obs_len - 1) * fs
            end = center + cfg.pred_len * fs
            frames_expected = np.arange(start, end + fs, fs, dtype=np.int64)
            if frames_expected.size != T:
                continue

            ego_xy = idx.get_positions(int(pid), frames_expected)
            if ego_xy is None:
                continue

            center_peds = idx.frame_index.get(int(center), None)
            if center_peds is None:
                continue

            ped_ids_f, xy_f = center_peds
            mask = ped_ids_f != pid
            cand_ids = ped_ids_f[mask]
            cand_xy = xy_f[mask]

            neigh = np.zeros((K, cfg.obs_len, 7), dtype=np.float32)
            gt = np.zeros((K + 1, cfg.pred_len, 6), dtype=np.float32)

            ego_feat = xy_to_feat(ego_xy, cfg.dt)   # (T,6)
            ego_obs = ego_feat[: cfg.obs_len]       # (8,6)
            ego_future = ego_feat[cfg.obs_len :]    # (12,6)
            gt[0] = ego_future

            if cand_ids.size > 0:
                ego_center_xy = ego_xy[cfg.obs_len - 1]
                d = np.linalg.norm(cand_xy - ego_center_xy, axis=1)

                in_r = d <= R
                if np.any(in_r):
                    cand_ids_r = cand_ids[in_r]
                    d_r = d[in_r]

                    order = np.argsort(d_r)
                    keep = order[: min(K, order.size)]
                    neigh_ids = cand_ids_r[keep]

                    for k, nid in enumerate(neigh_ids.tolist()):
                        n_xy = idx.get_positions(int(nid), frames_expected)
                        if n_xy is None:
                            continue
                        n_feat = xy_to_feat(n_xy, cfg.dt)  # (T,6)
                        neigh[k, :, :6] = n_feat[: cfg.obs_len]
                        neigh[k, :, 6] = 1.0
                        gt[k + 1] = n_feat[cfg.obs_len :]

            ego_samples.append(ego_obs)
            neigh_samples.append(neigh)
            gt_samples.append(gt)

            scene_ids.append(scene_id)
            ego_pids.append(int(pid))
            center_frames.append(int(center))

    if len(ego_samples) == 0:
        return {
            "ego": np.empty((0, cfg.obs_len, 6), dtype=np.float32),
            "neighbors": np.empty((0, cfg.k_neighbors, cfg.obs_len, 7), dtype=np.float32),
            "gt_future_states": np.empty((0, cfg.k_neighbors + 1, cfg.pred_len, 6), dtype=np.float32),
            "scene_id": np.empty((0,), dtype=np.int16),
            "ego_pid": np.empty((0,), dtype=np.int64),
            "center_frame": np.empty((0,), dtype=np.int64),
        }

    return {
        "ego": np.stack(ego_samples, axis=0),
        "neighbors": np.stack(neigh_samples, axis=0),
        "gt_future_states": np.stack(gt_samples, axis=0),
        "scene_id": np.asarray(scene_ids, dtype=np.int16),
        "ego_pid": np.asarray(ego_pids, dtype=np.int64),
        "center_frame": np.asarray(center_frames, dtype=np.int64),
    }


def concat_ego_dicts(dicts: List[Dict[str, np.ndarray]], cfg: SeqConfig) -> Dict[str, np.ndarray]:
    dicts = [d for d in dicts if d["ego"].shape[0] > 0]
    if not dicts:
        return {
            "ego": np.empty((0, cfg.obs_len, 6), np.float32),
            "neighbors": np.empty((0, cfg.k_neighbors, cfg.obs_len, 7), np.float32),
            "gt_future_states": np.empty((0, cfg.k_neighbors + 1, cfg.pred_len, 6), np.float32),
            "scene_id": np.empty((0,), dtype=np.int16),
            "ego_pid": np.empty((0,), dtype=np.int64),
            "center_frame": np.empty((0,), dtype=np.int64),
        }

    out = {
        "ego": np.concatenate([d["ego"] for d in dicts], axis=0),
        "neighbors": np.concatenate([d["neighbors"] for d in dicts], axis=0),
        "gt_future_states": np.concatenate([d["gt_future_states"] for d in dicts], axis=0),
        "scene_id": np.concatenate([d["scene_id"] for d in dicts], axis=0),
        "ego_pid": np.concatenate([d["ego_pid"] for d in dicts], axis=0),
        "center_frame": np.concatenate([d["center_frame"] for d in dicts], axis=0),
    }
    return out

def concat_prediction_dicts(
    dicts: List[Dict[str, np.ndarray]],
    cfg: SeqConfig,
) -> Dict[str, np.ndarray]:

    dicts = [
        d for d in dicts
        if d["agents"].shape[0] > 0
    ]

    A = cfg.max_agents

    if not dicts:

        return {

            "agents": np.empty(
                (0, A, cfg.obs_len, 7),
                dtype=np.float32,
            ),

            "future_agents": np.empty(
                (0, A, cfg.pred_len, 6),
                dtype=np.float32,
            ),

            "agent_mask": np.empty(
                (0, A),
                dtype=np.bool_,
            ),

            "agent_ids": np.empty(
                (0, A),
                dtype=np.int64,
            ),

            "scene_id": np.empty(
                (0,),
                dtype=np.int16,
            ),

            "center_frame": np.empty(
                (0,),
                dtype=np.int64,
            ),
        }

    return {

        "agents": np.concatenate(
            [d["agents"] for d in dicts],
            axis=0,
        ),

        "future_agents": np.concatenate(
            [d["future_agents"] for d in dicts],
            axis=0,
        ),

        "agent_mask": np.concatenate(
            [d["agent_mask"] for d in dicts],
            axis=0,
        ),

        "agent_ids": np.concatenate(
            [d["agent_ids"] for d in dicts],
            axis=0,
        ),

        "scene_id": np.concatenate(
            [d["scene_id"] for d in dicts],
            axis=0,
        ),

        "center_frame": np.concatenate(
            [d["center_frame"] for d in dicts],
            axis=0,
        ),
    }

def split_indices(n: int, train_ratio: float, val_ratio: float, seed: int):
    rng = np.random.default_rng(seed)
    idx = np.arange(n, dtype=np.int64)
    rng.shuffle(idx)

    r = train_ratio + val_ratio
    n_train = int(n * (train_ratio / r))
    return idx[:n_train], idx[n_train:]


def save_npz(out_path: str, data: Dict[str, np.ndarray]):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez_compressed(out_path, **data)


def main():
    p = argparse.ArgumentParser("ETH/UCY ego_only preprocessing (leave-one-out, radius neighbors)")
    p.add_argument("--datasets_dir", type=str, default="datasets")
    p.add_argument("--out_dir", type=str, default="processed_ego_only")
    p.add_argument("--leave_out", type=str, choices=ETH_UCY_DATASETS, default=None)
    p.add_argument("--split", action="store_true")
    p.add_argument("--train_ratio", type=float, default=0.7)
    p.add_argument("--val_ratio", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--obs_len", type=int, default=8)
    p.add_argument("--pred_len", type=int, default=12)
    p.add_argument("--fps", type=float, default=2.5)
    p.add_argument("--frame_step", type=int, default=10)
    p.add_argument("--sample_step", type=int, default=20)
    p.add_argument("--k_neighbors", type=int, default=10)
    p.add_argument("--neighbor_radius", type=float, default=7.0, help="Radio alrededor de ego")
    p.add_argument(
        "--mode",
        type=str,
        default="ego",
        choices=["ego", "prediction"],
        help=(
            "ego: preprocessing original para planning; "
            "prediction: preprocessing scene-centric sin ego."
        ),
    )
    p.add_argument(
        "--max_agents",
        type=int,
        default=50,
        help="Máximo número de peatones por ventana en modo prediction.",
    )

    args = p.parse_args()

    cfg = SeqConfig(
        obs_len=args.obs_len,
        pred_len=args.pred_len,
        fps=args.fps,
        frame_step=args.frame_step,
        sample_step=args.sample_step,
        k_neighbors=args.k_neighbors,
        neighbor_radius=args.neighbor_radius,
        max_agents=args.max_agents,
    )

    csvs = find_dataset_csvs(args.datasets_dir)
    if not csvs:
        raise FileNotFoundError("No se encontraron CSVs en datasets_dir.")

    train_csvs = [(name, pth) for (name, pth) in csvs if name != args.leave_out]
    test_csvs = [(name, pth) for (name, pth) in csvs if name == args.leave_out] if args.leave_out else []

        # Selección del modo de preprocessing
    if args.mode == "ego":
        process_fn = process_csv_ego_only
        concat_fn = concat_ego_dicts

    elif args.mode == "prediction":
        process_fn = process_csv_prediction
        concat_fn = concat_prediction_dicts

    else:
        raise ValueError(f"Modo no soportado: {args.mode}")


    print(f"\n[INFO] Preprocessing mode: {args.mode}")


    train_parts = [
        process_fn(
            pth,
            cfg,
            scene_name=name,
        )
        for name, pth in train_csvs
    ]

    train_all = concat_fn(
        train_parts,
        cfg,
    )

    if args.split:

        if args.mode == "ego":
            n = train_all["ego"].shape[0]

        elif args.mode == "prediction":
            n = train_all["agents"].shape[0]

        else:
            raise ValueError(f"Modo no soportado: {args.mode}")

        tr, va = split_indices(
            n,
            args.train_ratio,
            args.val_ratio,
            args.seed
        )

        save_npz(
            os.path.join(args.out_dir, "train", "data.npz"),
            {k: v[tr] for k, v in train_all.items()}
        )

        save_npz(
            os.path.join(args.out_dir, "val", "data.npz"),
            {k: v[va] for k, v in train_all.items()}
        )

    else:

        save_npz(
            os.path.join(args.out_dir, "train_full", "data.npz"),
            train_all
        )


    if test_csvs:

        test_part = process_fn(
            test_csvs[0][1],
            cfg,
            scene_name=test_csvs[0][0]
        )

        save_npz(
            os.path.join(args.out_dir, "test", "data.npz"),
            test_part
        )


if __name__ == "__main__":
    main()