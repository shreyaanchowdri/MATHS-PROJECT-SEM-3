import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time

from PIL import Image
from pathlib import Path
from scipy.linalg import svd


# ==========================================
# 1. LOAD IMAGE
# ==========================================

IMAGE_PATH = Path("dataset/seg_train/buildings")

image_files = sorted(IMAGE_PATH.glob("*.jpg"))

if not image_files:
    raise FileNotFoundError("Image not found")

image = Image.open(image_files[0]).convert("RGB")

image = image.resize((64, 64))

X = np.asarray(image, dtype=np.float32) / 255.0


# ==========================================
# 2. TENSOR OPERATIONS
# ==========================================

def unfold(tensor, mode):

    return np.reshape(
        np.moveaxis(tensor, mode, 0),
        (tensor.shape[mode], -1)
    )


def mode_product(tensor, matrix, mode):

    result = np.tensordot(
        matrix,
        tensor,
        axes=(1, mode)
    )

    return np.moveaxis(result, 0, mode)


# ==========================================
# 3. STANDARD HOSVD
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

        factor = U[:, :ranks[mode]].astype(np.float32)

        factors.append(factor)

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
# 4. ST-HOSVD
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
# 5. RECONSTRUCTION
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
# 6. RANK CONFIGURATIONS
# ==========================================

rank_values = [5, 10, 16, 24, 32, 48, 64]

results = []

algorithms = {
    "HOSVD": hosvd,
    "ST-HOSVD": st_hosvd
}


# ==========================================
# 7. RUN EXPERIMENTS
# ==========================================

for rank in rank_values:

    ranks = (rank, rank, 3)

    for algorithm_name, algorithm in algorithms.items():

        G, factors, decomposition_time = algorithm(
            X, ranks
        )

        X_hat = reconstruct(G, factors)

        X_hat = np.clip(X_hat, 0, 1)

        # Approximation error

        error = (
            np.linalg.norm(X - X_hat) /
            np.linalg.norm(X)
        )

        # Storage

        original_storage = X.nbytes

        compressed_storage = (
            G.nbytes +
            sum(f.nbytes for f in factors)
        )

        storage_reduction = (
            1 - compressed_storage / original_storage
        ) * 100

        compression_ratio = (
            original_storage / compressed_storage
        )

        results.append({

            "Algorithm": algorithm_name,

            "Rank": rank,

            "Approximation_Error": error * 100,

            "Storage_Reduction": storage_reduction,

            "Compression_Ratio": compression_ratio,

            "Original_Storage": original_storage,

            "Compressed_Storage": compressed_storage,

            "Decomposition_Time": decomposition_time

        })

        print(
            algorithm_name,
            "Rank:", rank,
            "Error:", round(error * 100, 4),
            "Storage Reduction:", round(storage_reduction, 2),
            "Time:", round(decomposition_time, 6)
        )


# ==========================================
# 8. SAVE RESULTS
# ==========================================

df = pd.DataFrame(results)

df.to_csv(
    "rank_selection_results.csv",
    index=False
)

print("\nFINAL RANK SELECTION RESULTS")

print(df.to_string(index=False))


# ==========================================
# 9. GRAPH 1: RANK VS ERROR
# ==========================================

plt.figure(figsize=(8, 5))

for name in algorithms:

    data = df[df["Algorithm"] == name]

    plt.plot(
        data["Rank"],
        data["Approximation_Error"],
        marker="o",
        label=name
    )

plt.xlabel("Selected Rank")

plt.ylabel("Approximation Error (%)")

plt.title("Rank vs Approximation Error")

plt.legend()

plt.grid()

plt.savefig("rank_vs_error.png", dpi=300)

plt.show()


# ==========================================
# 10. GRAPH 2: RANK VS STORAGE
# ==========================================

plt.figure(figsize=(8, 5))

for name in algorithms:

    data = df[df["Algorithm"] == name]

    plt.plot(
        data["Rank"],
        data["Storage_Reduction"],
        marker="o",
        label=name
    )

plt.xlabel("Selected Rank")

plt.ylabel("Storage Reduction (%)")

plt.title("Rank vs Storage Reduction")

plt.legend()

plt.grid()

plt.savefig("rank_vs_storage.png", dpi=300)

plt.show()


# ==========================================
# 11. GRAPH 3: RANK VS TIME
# ==========================================

plt.figure(figsize=(8, 5))

for name in algorithms:

    data = df[df["Algorithm"] == name]

    plt.plot(
        data["Rank"],
        data["Decomposition_Time"],
        marker="o",
        label=name
    )

plt.xlabel("Selected Rank")

plt.ylabel("Decomposition Time (seconds)")

plt.title("Rank vs Computational Time")

plt.legend()

plt.grid()

plt.savefig("rank_vs_time.png", dpi=300)

plt.show()


print("\nRANK SELECTION EXPERIMENT COMPLETED!")