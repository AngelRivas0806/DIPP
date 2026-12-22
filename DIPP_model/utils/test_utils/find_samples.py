import argparse
import os

import numpy as np
import pandas as pd


SCENE_NAMES = [
    "eth-hotel",
    "eth-univ",
    "ucy-zara01",
    "ucy-zara02",
    "ucy-univ",
]


# ============================================================
# Clasificación de muestras
# ============================================================

def classify_sample(num_neighbors):
    """
    Clasificación preliminar según el número de vecinos.

    simple:   1-2 vecinos
    moderate: 3-4 vecinos
    crowded:  5 o más vecinos

    Nota:
    Esta clasificación no garantiza que existan
    interacciones entre los peatones.
    """

    if num_neighbors <= 2:
        return "simple"

    elif num_neighbors <= 4:
        return "moderate"

    return "crowded"


# ============================================================
# Seleccionar muestras
# ============================================================

def select_samples(
    results,
    top=10,
    min_coverage=0.8,
    min_frame_gap=50,
):
    """
    Selecciona muestras procurando:

    1. Buena cobertura de peatones.
    2. Diferentes cantidades de vecinos.
    3. Separación temporal entre muestras.
    4. Menor cantidad de peatones ignorados.

    Para top=10:
        simple:   3
        moderate: 4
        crowded:  3

    Si no existen suficientes candidatos,
    se relajan gradualmente las restricciones.
    """

    quotas = {
        "simple": 3,
        "moderate": 4,
        "crowded": 3,
    }

    selected = []
    selected_indices = set()

    # Ordenar por calidad.
    results = sorted(
        results,
        key=lambda r: (
            r["coverage"] < min_coverage,
            r["missing"],
            -r["coverage"],
            -r["neighbors"],
            r["sample_idx"],
        )
    )

    # --------------------------------------------------------
    # Verificar separación temporal
    # --------------------------------------------------------

    def is_valid_candidate(candidate, frame_gap):

        idx = candidate["sample_idx"]

        if idx in selected_indices:
            return False

        frame = candidate["center_frame"]

        for sample in selected:

            selected_frame = sample["center_frame"]

            if abs(frame - selected_frame) < frame_gap:
                return False

        return True

    # --------------------------------------------------------
    # Agregar candidatos de una categoría
    # --------------------------------------------------------

    def add_candidates(
        candidates,
        limit,
        frame_gap,
        require_coverage=True,
    ):

        added = 0

        for candidate in candidates:

            if len(selected) >= top:
                break

            if added >= limit:
                break

            if (
                require_coverage
                and candidate["coverage"] < min_coverage
            ):
                continue

            if not is_valid_candidate(candidate, frame_gap):
                continue

            selected.append(candidate)
            selected_indices.add(candidate["sample_idx"])

            added += 1

        return added

    # ========================================================
    # Fase 1: selección equilibrada
    # ========================================================

    for category, quota in quotas.items():

        candidates = [
            r for r in results
            if r["category"] == category
        ]

        add_candidates(
            candidates,
            quota,
            min_frame_gap,
            require_coverage=True,
        )

    # ========================================================
    # Fase 2: completar con buena cobertura
    # ========================================================

    if len(selected) < top:

        add_candidates(
            results,
            top - len(selected),
            min_frame_gap,
            require_coverage=True,
        )

    # ========================================================
    # Fase 3: permitir menor cobertura
    # ========================================================

    if len(selected) < top:

        add_candidates(
            results,
            top - len(selected),
            min_frame_gap,
            require_coverage=False,
        )

    # ========================================================
    # Fase 4: relajar separación temporal
    # ========================================================

    if len(selected) < top:

        add_candidates(
            results,
            top - len(selected),
            0,
            require_coverage=True,
        )

    # ========================================================
    # Fase 5: completar con candidatos disponibles
    # ========================================================

    if len(selected) < top:

        add_candidates(
            results,
            top - len(selected),
            0,
            require_coverage=False,
        )

    return selected


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Seleccionar muestras ETH-UCY para visualización."
    )

    # ========================================================
    # Argumentos
    # ========================================================

    parser.add_argument(
        "--scene",
        type=str,
        choices=SCENE_NAMES,
        default=None,
        help="Escena ETH-UCY."
    )

    parser.add_argument(
        "--step",
        type=int,
        default=10,
        help="Step del dataset preprocesado."
    )

    parser.add_argument(
        "--npz",
        type=str,
        default=None,
        help="Ruta al archivo NPZ."
    )

    parser.add_argument(
        "--pixel_csv",
        type=str,
        default=None,
        help="Ruta a pixel_pos.csv."
    )

    parser.add_argument(
        "--top",
        type=int,
        default=10,
        help="Número de muestras a seleccionar."
    )

    parser.add_argument(
        "--min_neighbors",
        type=int,
        default=1,
        help="Número mínimo de vecinos."
    )

    parser.add_argument(
        "--max_neighbors",
        type=int,
        default=None,
        help="Número máximo de vecinos."
    )

    parser.add_argument(
        "--min_coverage",
        type=float,
        default=0.8,
        help="Cobertura mínima deseada."
    )

    parser.add_argument(
        "--min_frame_gap",
        type=int,
        default=50,
        help="Separación mínima deseada entre frames."
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Carpeta para guardar los candidatos."
    )

    args = parser.parse_args()

    if args.top < 1:
        parser.error("--top debe ser mayor que cero.")

    if not 0.0 <= args.min_coverage <= 1.0:
        parser.error("--min_coverage debe estar entre 0 y 1.")

    if args.min_frame_gap < 0:
        parser.error("--min_frame_gap no puede ser negativo.")

    # ========================================================
    # Directorio principal
    # ========================================================

    project_root = os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )

    # ========================================================
    # Rutas automáticas
    # ========================================================

    if args.scene is not None:

        if args.npz is None:

            args.npz = os.path.join(
                project_root,
                "data_ego",
                f"step{args.step}",
                args.scene,
                "test",
                "data.npz"
            )

        if args.pixel_csv is None:

            args.pixel_csv = os.path.abspath(
                os.path.join(
                    project_root,
                    "..",
                    "datasets",
                    args.scene,
                    "pixel_pos.csv"
                )
            )

    else:

        if args.npz is None or args.pixel_csv is None:

            parser.error(
                "Debes proporcionar --scene o "
                "ambos argumentos --npz y --pixel_csv."
            )

    # ========================================================
    # Carpeta de resultados
    # ========================================================

    if args.output_dir is None:

        args.output_dir = os.path.join(
            project_root,
            "config",
            "sample_candidates"
        )

    os.makedirs(
        args.output_dir,
        exist_ok=True
    )

    # ========================================================
    # Verificar archivos
    # ========================================================

    if not os.path.isfile(args.npz):
        raise FileNotFoundError(
            f"No existe el dataset: {args.npz}"
        )

    if not os.path.isfile(args.pixel_csv):
        raise FileNotFoundError(
            f"No existe pixel_pos.csv: {args.pixel_csv}"
        )

    print("\n========================================")
    print("SCENE FILES")
    print("========================================")
    print("Scene      :", args.scene)
    print("Step       :", args.step)
    print("NPZ        :", args.npz)
    print("Pixel CSV  :", args.pixel_csv)
    print("Output dir :", args.output_dir)

    # ========================================================
    # Cargar dataset preprocesado
    # ========================================================

    data = np.load(
        args.npz,
        allow_pickle=False
    )

    required_keys = [
        "neighbors",
        "center_frame",
        "ego_pid",
    ]

    for key in required_keys:

        if key not in data:
            raise KeyError(
                f"El archivo NPZ no contiene '{key}'."
            )

    neighbors = data["neighbors"]

    center_frames = (
        data["center_frame"]
        .astype(int)
    )

    ego_pids = (
        data["ego_pid"]
        .astype(int)
    )

    if neighbors.ndim != 4 or neighbors.shape[-1] < 7:
        raise ValueError(
            f"Forma inesperada de neighbors: {neighbors.shape}"
        )

    if not (
        len(neighbors)
        == len(center_frames)
        == len(ego_pids)
    ):
        raise ValueError(
            "Las cantidades de muestras no coinciden."
        )

    # ========================================================
    # Contar vecinos válidos
    # ========================================================

    num_neighbors = (
        neighbors[:, :, -1, 6] > 0
    ).sum(axis=1)

    # ========================================================
    # Cargar anotaciones originales
    # ========================================================

    pixel = pd.read_csv(
        args.pixel_csv,
        header=None,
        names=[
            "frame",
            "ped_id",
            "x",
            "y",
        ]
    )

    pixel["frame"] = (
        pixel["frame"]
        .astype(int)
    )

    # Contamos IDs distintos en cada frame.
    peds_per_frame = (
        pixel
        .groupby("frame")["ped_id"]
        .nunique()
        .to_dict()
    )

    # ========================================================
    # Analizar muestras
    # ========================================================

    results = []

    for idx in range(len(center_frames)):

        frame = int(center_frames[idx])

        ego_pid = int(ego_pids[idx])

        valid_neighbors = int(
            num_neighbors[idx]
        )

        raw_peds = int(
            peds_per_frame.get(frame, 0)
        )

        if raw_peds == 0:
            continue

        if valid_neighbors < args.min_neighbors:
            continue

        if (
            args.max_neighbors is not None
            and valid_neighbors > args.max_neighbors
        ):
            continue

        # Ego + vecinos utilizados por el modelo
        considered = valid_neighbors + 1

        missing = max(
            raw_peds - considered,
            0
        )

        coverage = min(
            considered / raw_peds,
            1.0
        )

        category = classify_sample(
            valid_neighbors
        )

        results.append({
            "scene": args.scene,
            "step": args.step,
            "sample_idx": idx,
            "center_frame": frame,
            "ego_pid": ego_pid,
            "neighbors": valid_neighbors,
            "raw_pedestrians": raw_peds,
            "considered": considered,
            "missing": missing,
            "coverage": coverage,
            "category": category,
        })

    # ========================================================
    # Seleccionar muestras
    # ========================================================

    selected = select_samples(
        results=results,
        top=args.top,
        min_coverage=args.min_coverage,
        min_frame_gap=args.min_frame_gap,
    )

    # ========================================================
    # Crear DataFrame
    # ========================================================

    df = pd.DataFrame(
        selected,
        columns=[
            "scene",
            "step",
            "sample_idx",
            "center_frame",
            "ego_pid",
            "neighbors",
            "raw_pedestrians",
            "considered",
            "missing",
            "coverage",
            "category",
        ]
    )

    # Ordenar por categoría e índice
    if not df.empty:

        category_order = {
            "simple": 0,
            "moderate": 1,
            "crowded": 2,
        }

        df["_category_order"] = (
            df["category"]
            .map(category_order)
        )

        df = (
            df.sort_values(
                by=[
                    "_category_order",
                    "sample_idx",
                ]
            )
            .drop(columns=["_category_order"])
            .reset_index(drop=True)
        )

    # ========================================================
    # Guardar CSV
    # ========================================================

    scene_name = (
        args.scene
        if args.scene is not None
        else os.path.splitext(
            os.path.basename(args.npz)
        )[0]
    )

    output_path = os.path.join(
        args.output_dir,
        f"{scene_name}_candidates.csv"
    )

    df.to_csv(
        output_path,
        index=False
    )

    # ========================================================
    # Mostrar resultados
    # ========================================================

    print("\n")
    print("==============================================================")
    print("MUESTRAS CANDIDATAS")
    print("==============================================================")

    print(
        "sample | frame | ego | neigh | raw | missing | coverage | category"
    )

    print(
        "-----------------------------------------------------------------------"
    )

    for _, row in df.iterrows():

        print(
            f"{int(row['sample_idx']):6d} | "
            f"{int(row['center_frame']):5d} | "
            f"{int(row['ego_pid']):3d} | "
            f"{int(row['neighbors']):5d} | "
            f"{int(row['raw_pedestrians']):3d} | "
            f"{int(row['missing']):7d} | "
            f"{row['coverage'] * 100:6.1f}% | "
            f"{row['category']}"
        )

    # ========================================================
    # Resumen
    # ========================================================

    print("\n========================================")
    print("SELECTION SUMMARY")
    print("========================================")

    print("Candidates available :", len(results))
    print("Samples requested     :", args.top)
    print("Samples selected      :", len(selected))

    if not df.empty:

        print("\nCategories:")

        for category in [
            "simple",
            "moderate",
            "crowded",
        ]:

            count = int(
                (df["category"] == category).sum()
            )

            print(f"  {category:10s}: {count}")

        coverage_ok = int(
            (df["coverage"] >= args.min_coverage).sum()
        )

        print(
            "\nSamples meeting desired coverage:",
            coverage_ok,
        )

        print(
            "Average coverage:",
            f"{df['coverage'].mean() * 100:.2f}%"
        )

    if len(selected) < args.top:

        print(
            "\n[WARNING] No se encontraron suficientes "
            "candidatos para completar la selección."
        )

    print(f"\n[OK] Resultados guardados en:\n{output_path}")


if __name__ == "__main__":
    main()