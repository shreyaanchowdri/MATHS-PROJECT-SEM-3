import time
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from PIL import Image

warnings.filterwarnings("ignore")


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "dataset"
TEST_DIR = DATASET_DIR / "seg_test"

OUTPUT_DIR = BASE_DIR / "compression_results"
OUTPUT_DIR.mkdir(exist_ok=True)

CLASSES = [
    "buildings",
    "forest",
    "glacier",
    "mountain",
    "sea",
    "street"
]

IMAGE_SIZE = (64, 64)

RANKS = (16, 16, 3)

IMAGES_PER_CLASS = 50

RANDOM_STATE = 42


# ==========================================
# 2. SELECT TEST IMAGES
# ==========================================

def collect_images():

    rng = np.random.default_rng(RANDOM_STATE)

    selected = []

    print("\nSelecting test images...")

    for category in CLASSES:

        folder = TEST_DIR / category

        if not folder.exists():
            raise FileNotFoundError(folder)

        files = sorted([
            p for p in folder.iterdir()
            if p.suffix.lower() in
            [".jpg", ".jpeg", ".png", ".bmp", ".webp"]
        ])

        indices = rng.choice(
            len(files),
            min(IMAGES_PER_CLASS, len(files)),
            replace=False
        )

        for i in indices:
            selected.append((files[i], category))

        print(category, ":", len(indices), "selected")

    return selected


# ==========================================
# 3. IMAGE PREPROCESSING
# ==========================================

def load_image(path):

    with Image.open(path) as img:

        img = img.convert("RGB")

        img = img.resize(
            IMAGE_SIZE,
            Image.Resampling.BILINEAR
        )

        return np.asarray(
            img,
            dtype=np.float32
        ) / 255.0


# ==========================================
# 4. SVD BASIS CALCULATION
# ==========================================

def calculate_basis(matrix, rank):

    U, S, V = np.linalg.svd(
        matrix,
        full_matrices=False
    )

    return U[:, :rank].astype(np.float32)


# ==========================================
# 5. HOSVD COMPRESSION
# ==========================================

def hosvd_compression(X):

    H, W, C = X.shape

    r1, r2, r3 = RANKS

    start = time.perf_counter()

    # Mode 1 unfolding
    X1 = X.reshape(H, W * C)

    # Mode 2 unfolding
    X2 = X.transpose(1, 0, 2).reshape(W, H * C)

    # Mode 3 unfolding
    X3 = X.transpose(2, 0, 1).reshape(C, H * W)

    U1 = calculate_basis(X1, r1)

    U2 = calculate_basis(X2, r2)

    U3 = calculate_basis(X3, r3)

    # Core tensor
    G = np.einsum(
        "ia,ijk,jb,kc->abc",
        U1, X, U2, U3,
        optimize=True
    )

    elapsed = time.perf_counter() - start

    return G, (U1, U2, U3), elapsed


# ==========================================
# 6. ST-HOSVD COMPRESSION
# ==========================================

def sthosvd_compression(X):

    H, W, C = X.shape

    r1, r2, r3 = RANKS

    start = time.perf_counter()

    # First mode decomposition
    X1 = X.reshape(H, W * C)

    U1 = calculate_basis(X1, r1)

    # Project mode 1
    T1 = np.einsum(
        "ia,ijk->ajk",
        U1, X,
        optimize=True
    )

    # Second mode decomposition
    X2 = T1.transpose(1, 0, 2).reshape(W, r1 * C)

    U2 = calculate_basis(X2, r2)

    # Project mode 2
    T2 = np.einsum(
        "jb,ajk->abk",
        U2, T1,
        optimize=True
    )

    # Third mode decomposition
    X3 = T2.transpose(2, 0, 1).reshape(C, r1 * r2)

    U3 = calculate_basis(X3, r3)

    # Core tensor
    G = np.einsum(
        "kc,abk->abc",
        U3, T2,
        optimize=True
    )

    elapsed = time.perf_counter() - start

    return G, (U1, U2, U3), elapsed


# ==========================================
# 7. IMAGE RECONSTRUCTION
# ==========================================

def reconstruct_image(G, factors):

    U1, U2, U3 = factors

    start = time.perf_counter()

    reconstructed = np.einsum(
        "ia,abc,jb,kc->ijk",
        U1, G, U2, U3,
        optimize=True
    )

    elapsed = time.perf_counter() - start

    return np.clip(
        reconstructed,
        0,
        1
    ), elapsed


# ==========================================
# 8. COMPRESSION METRICS
# ==========================================

def calculate_metrics(original, reconstructed, G, factors):

    error = original - reconstructed

    relative_error = (
        np.linalg.norm(error) /
        np.linalg.norm(original)
    )

    mse = np.mean(error ** 2)

    if mse == 0:
        psnr = float("inf")
    else:
        psnr = 10 * np.log10(1 / mse)

    # Original tensor storage
    original_elements = original.size

    # Core + all factor matrices
    compressed_elements = (
        G.size +
        sum(U.size for U in factors)
    )

    original_bytes = original_elements * 4

    compressed_bytes = compressed_elements * 4

    compression_ratio = (
        original_bytes / compressed_bytes
    )

    storage_reduction = (
        1 - compressed_bytes / original_bytes
    ) * 100

    return {
        "Relative_Error_Percent": relative_error * 100,
        "MSE": mse,
        "PSNR_dB": psnr,
        "Original_Storage_Bytes": original_bytes,
        "Compressed_Storage_Bytes": compressed_bytes,
        "Compression_Ratio": compression_ratio,
        "Storage_Reduction_Percent": storage_reduction
    }


# ==========================================
# 9. MAIN EXPERIMENT
# ==========================================

def main():

    print("\n======================================")
    print("HOSVD vs ST-HOSVD COMPRESSION")
    print("======================================")

    print("Image size:", IMAGE_SIZE)
    print("Tensor ranks:", RANKS)

    selected_images = collect_images()

    results = []

    reconstruction_examples = {}

    total_start = time.perf_counter()

    for count, (path, category) in enumerate(
        selected_images, 1
    ):

        X = load_image(path)

        # HOSVD
        G_H, factors_H, time_H = hosvd_compression(X)

        rec_H, rec_time_H = reconstruct_image(
            G_H, factors_H
        )

        metrics_H = calculate_metrics(
            X, rec_H, G_H, factors_H
        )

        # ST-HOSVD
        G_S, factors_S, time_S = sthosvd_compression(X)

        rec_S, rec_time_S = reconstruct_image(
            G_S, factors_S
        )

        metrics_S = calculate_metrics(
            X, rec_S, G_S, factors_S
        )

        results.append({
            "Image": path.name,
            "Category": category,
            "Method": "HOSVD",
            **metrics_H,
            "Decomposition_Time": time_H,
            "Reconstruction_Time": rec_time_H
        })

        results.append({
            "Image": path.name,
            "Category": category,
            "Method": "ST-HOSVD",
            **metrics_S,
            "Decomposition_Time": time_S,
            "Reconstruction_Time": rec_time_S
        })

        if category not in reconstruction_examples:

            reconstruction_examples[category] = (
                X, rec_H, rec_S
            )

        if count % 25 == 0 or count == len(selected_images):

            print(
                "Processed:",
                count,
                "/",
                len(selected_images)
            )

    total_time = time.perf_counter() - total_start

    # ======================================
    # 10. SAVE RESULTS
    # ======================================

    df = pd.DataFrame(results)

    df.to_csv(
        OUTPUT_DIR / "per_image_results.csv",
        index=False
    )

    metric_columns = [
        "Relative_Error_Percent",
        "PSNR_dB",
        "Compression_Ratio",
        "Storage_Reduction_Percent",
        "Decomposition_Time",
        "Reconstruction_Time"
    ]

    summary = df.groupby("Method")[metric_columns].agg(
        ["mean", "std"]
    )

    summary.to_csv(
        OUTPUT_DIR / "compression_summary.csv"
    )

    # JSON summary
    json_results = {}

    for method in ["HOSVD", "ST-HOSVD"]:

        subset = df[df["Method"] == method]

        json_results[method] = {}

        for column in metric_columns:

            json_results[method][column + "_mean"] = float(
                subset[column].mean()
            )

            json_results[method][column + "_std"] = float(
                subset[column].std()
            )

    json_results["Total_Images"] = len(selected_images)

    json_results["Ranks"] = list(RANKS)

    json_results["Total_Execution_Time"] = total_time

    with open(
        OUTPUT_DIR / "compression_summary.json",
        "w"
    ) as f:

        json.dump(
            json_results,
            f,
            indent=4
        )

    # ======================================
    # 11. COMPARISON GRAPHS
    # ======================================

    mean_results = df.groupby("Method")[metric_columns].mean()

    graph_settings = [
        ("Relative_Error_Percent",
         "Reconstruction Error (%)",
         "reconstruction_error.png"),

        ("Compression_Ratio",
         "Compression Ratio",
         "compression_ratio.png"),

        ("Storage_Reduction_Percent",
         "Storage Reduction (%)",
         "storage_reduction.png"),

        ("Decomposition_Time",
         "Time (seconds)",
         "decomposition_time.png"),

        ("Reconstruction_Time",
         "Time (seconds)",
         "reconstruction_time.png"),

        ("PSNR_dB",
         "PSNR (dB)",
         "psnr_comparison.png")
    ]

    for metric, ylabel, filename in graph_settings:

        plt.figure(figsize=(8, 5))

        mean_results[metric].plot(kind="bar")

        plt.ylabel(ylabel)

        plt.title(metric.replace("_", " "))

        plt.xticks(rotation=0)

        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / filename,
            dpi=180
        )

        plt.close()

    # ======================================
    # 12. RECONSTRUCTION VISUALIZATION
    # ======================================

    fig, axes = plt.subplots(
        6, 3,
        figsize=(10, 18)
    )

    for row, category in enumerate(CLASSES):

        original, rec_H, rec_S = reconstruction_examples[category]

        axes[row, 0].imshow(original)
        axes[row, 0].set_title(category + " - Original")

        axes[row, 1].imshow(rec_H)
        axes[row, 1].set_title("HOSVD")

        axes[row, 2].imshow(rec_S)
        axes[row, 2].set_title("ST-HOSVD")

        for col in range(3):
            axes[row, col].axis("off")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "reconstruction_examples.png",
        dpi=180
    )

    plt.close()

    # ======================================
    # 13. FINAL OUTPUT
    # ======================================

    print("\n======================================")
    print("COMPRESSION EXPERIMENT COMPLETED")
    print("======================================")

    print("\nAVERAGE RESULTS:")

    print(
        df.groupby("Method")[metric_columns]
        .mean()
        .round(4)
        .to_string()
    )

    print("\nImages processed:", len(selected_images))

    print(
        "Total execution time:",
        round(total_time, 2),
        "seconds"
    )

    print("\nResults saved in:")

    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()