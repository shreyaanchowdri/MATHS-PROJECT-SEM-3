import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time

from pathlib import Path
from PIL import Image
from scipy.linalg import svd
import random


# ==========================================
# 1. EXPERIMENTAL CONFIGURATION
# ==========================================

TRAIN_PATH = Path("dataset/seg_train")

CATEGORIES = [
    "buildings",
    "forest",
    "glacier",
    "mountain",
    "sea",
    "street"
]

IMAGE_SIZE = (64, 64)

SAMPLE_PER_CATEGORY = 20

RANKS = (16, 16, 3)

random.seed(42)
np.random.seed(42)


# ==========================================
# 2. IMAGE LOADING
# ==========================================

def load_image(path):

    image = Image.open(path).convert("RGB")

    image = image.resize(
        IMAGE_SIZE,
        Image.Resampling.LANCZOS
    )

    return np.asarray(
        image,
        dtype=np.float32
    ) / 255.0


# ==========================================
# 3. TENSOR UNFOLDING
# ==========================================

def unfold(tensor, mode):

    return np.reshape(
        np.moveaxis(tensor, mode, 0),
        (tensor.shape[mode], -1)
    )


# ==========================================
# 4. MODE PRODUCT
# ==========================================

def mode_product(tensor, matrix, mode):

    result = np.tensordot(
        matrix,
        tensor,
        axes=(1, mode)
    )

    return np.moveaxis(result, 0, mode)


# ==========================================
# 5. STANDARD HOSVD
# ==========================================

def hosvd(X, ranks):

    start = time.perf_counter()

    factors = []

    for mode in range(3):

        matrix = unfold(X, mode)

        U, S, VT = svd(
            matrix,
            full_matrices=False
        )

        factors.append(
            U[:, :ranks[mode]].astype(np.float32)
        )

    G = X.copy()

    for mode in range(3):

        G = mode_product(
            G,
            factors[mode].T,
            mode
        )

    elapsed = time.perf_counter() - start

    return G, factors, elapsed


# ==========================================
# 6. ST-HOSVD
# ==========================================

def st_hosvd(X, ranks):

    start = time.perf_counter()

    current = X.copy()

    factors = [None] * 3

    for mode in range(3):

        matrix = unfold(current, mode)

        U, S, VT = svd(
            matrix,
            full_matrices=False
        )

        factor = U[:, :ranks[mode]].astype(np.float32)

        factors[mode] = factor

        current = mode_product(
            current,
            factor.T,
            mode
        )

    elapsed = time.perf_counter() - start

    return current, factors, elapsed


# ==========================================
# 7. RECONSTRUCTION
# ==========================================

def reconstruct(G, factors):

    result = G.copy()

    for mode in range(3):

        result = mode_product(
            result,
            factors[mode],
            mode
        )

    return result


# ==========================================
# 8. LOAD 120 IMAGES
# ==========================================

images = []

labels = []

print("\nLOADING DATASET")

for category in CATEGORIES:

    folder = TRAIN_PATH / category

    image_files = sorted(folder.glob("*.jpg"))

    if len(image_files) < SAMPLE_PER_CATEGORY:
        raise ValueError(
            f"Not enough images in {category}"
        )

    selected = random.sample(
        image_files,
        SAMPLE_PER_CATEGORY
    )

    for path in selected:

        images.append(load_image(path))

        labels.append(category)

    print(
        category,
        ":",
        len(selected),
        "images loaded"
    )


print("\nTOTAL IMAGES:", len(images))


# ==========================================
# 9. MULTI-IMAGE EXPERIMENT
# ==========================================

results = []

algorithms = {
    "HOSVD": hosvd,
    "ST-HOSVD": st_hosvd
}

print("\nSTARTING EXPERIMENTS")


for index, (X, label) in enumerate(
    zip(images, labels), start=1
):

    print(
        f"\nProcessing Image {index}/120"
    )

    for algorithm_name, algorithm in algorithms.items():

        G, factors, elapsed = algorithm(
            X,
            RANKS
        )

        X_hat = reconstruct(
            G,
            factors
        )

        # Reconstruction error

        error = (
            np.linalg.norm(X - X_hat) /
            np.linalg.norm(X)
        ) * 100

        # Storage calculation

        original_storage = X.nbytes

        compressed_storage = (
            G.nbytes +
            sum(f.nbytes for f in factors)
        )

        storage_reduction = (
            1 - compressed_storage /
            original_storage
        ) * 100

        compression_ratio = (
            original_storage /
            compressed_storage
        )

        results.append({

            "Image_ID": index,

            "Category": label,

            "Algorithm": algorithm_name,

            "Rank": str(RANKS),

            "Approximation_Error": error,

            "Storage_Reduction": storage_reduction,

            "Compression_Ratio": compression_ratio,

            "Original_Storage": original_storage,

            "Compressed_Storage": compressed_storage,

            "Decomposition_Time": elapsed

        })

    if index % 10 == 0:

        print(
            f"Completed {index}/120 images"
        )


# ==========================================
# 10. SAVE INDIVIDUAL RESULTS
# ==========================================

df = pd.DataFrame(results)

df.to_csv(
    "multi_image_results.csv",
    index=False
)


# ==========================================
# 11. AVERAGE RESULTS
# ==========================================

summary = df.groupby(
    "Algorithm"
)[
    [
        "Approximation_Error",
        "Storage_Reduction",
        "Compression_Ratio",
        "Decomposition_Time"
    ]
].mean().reset_index()


summary.to_csv(
    "multi_image_summary.csv",
    index=False
)


print("\n======================================")

print("MULTI-IMAGE EXPERIMENTAL SUMMARY")

print("======================================")

print(summary.to_string(index=False))


# ==========================================
# 12. CATEGORY-WISE RESULTS
# ==========================================

category_summary = df.groupby(
    ["Category", "Algorithm"]
)[
    [
        "Approximation_Error",
        "Storage_Reduction",
        "Decomposition_Time"
    ]
].mean().reset_index()


category_summary.to_csv(
    "category_wise_results.csv",
    index=False
)


# ==========================================
# 13. GRAPH 1: APPROXIMATION ERROR
# ==========================================

plt.figure(figsize=(8, 5))

plt.bar(
    summary["Algorithm"],
    summary["Approximation_Error"]
)

plt.xlabel("Algorithm")

plt.ylabel("Average Approximation Error (%)")

plt.title("Multi-Image Average Reconstruction Error")

plt.grid(axis="y")

plt.savefig(
    "multi_image_error.png",
    dpi=300
)

plt.show()


# ==========================================
# 14. GRAPH 2: STORAGE REDUCTION
# ==========================================

plt.figure(figsize=(8, 5))

plt.bar(
    summary["Algorithm"],
    summary["Storage_Reduction"]
)

plt.xlabel("Algorithm")

plt.ylabel("Average Storage Reduction (%)")

plt.title("Multi-Image Storage Comparison")

plt.grid(axis="y")

plt.savefig(
    "multi_image_storage.png",
    dpi=300
)

plt.show()


# ==========================================
# 15. GRAPH 3: COMPUTATIONAL TIME
# ==========================================

plt.figure(figsize=(8, 5))

plt.bar(
    summary["Algorithm"],
    summary["Decomposition_Time"]
)

plt.xlabel("Algorithm")

plt.ylabel("Average Decomposition Time (seconds)")

plt.title("Multi-Image Computational Cost")

plt.grid(axis="y")

plt.savefig(
    "multi_image_time.png",
    dpi=300
)

plt.show()


# ==========================================
# 16. COMPLETION
# ==========================================

print("\nALL EXPERIMENTS COMPLETED!")

print("Total images:", len(images))

print("Total algorithm executions:", len(results))

print("\nGenerated files:")

print("multi_image_results.csv")

print("multi_image_summary.csv")

print("category_wise_results.csv")

print("multi_image_error.png")

print("multi_image_storage.png")

print("multi_image_time.png")