import numpy as np
import pandas as pd

from PIL import Image
from pathlib import Path
from scipy.linalg import svd


# =====================================
# 1. LOAD IMAGE
# =====================================

image_path = sorted(
    Path("dataset/seg_train/buildings").glob("*.jpg")
)[0]

image = Image.open(image_path).convert("RGB")

image = image.resize(
    (64, 64),
    Image.Resampling.LANCZOS
)

X = np.asarray(image, dtype=np.float32) / 255.0


# =====================================
# 2. TENSOR OPERATIONS
# =====================================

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


# =====================================
# 3. ENERGY RANK SELECTION
# =====================================

def select_rank(S, threshold):

    energy = S ** 2

    cumulative = np.cumsum(energy) / np.sum(energy)

    return np.searchsorted(cumulative, threshold) + 1


# =====================================
# 4. HOSVD
# =====================================

def hosvd(X, ranks):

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

    return G, factors


# =====================================
# 5. RECONSTRUCTION
# =====================================

def reconstruct(G, factors):

    result = G.copy()

    for mode in range(3):

        result = mode_product(
            result,
            factors[mode],
            mode
        )

    return result


# =====================================
# 6. EXPERIMENTS
# =====================================

thresholds = [0.90, 0.95, 0.99]

results = []

for threshold in thresholds:

    ranks = []

    for mode in range(3):

        matrix = unfold(X, mode)

        U, S, VT = svd(
            matrix,
            full_matrices=False
        )

        rank = select_rank(S, threshold)

        ranks.append(rank)

    ranks = tuple(ranks)

    G, factors = hosvd(X, ranks)

    X_hat = reconstruct(G, factors)

    # Reconstruction error

    error = (
        np.linalg.norm(X - X_hat) /
        np.linalg.norm(X)
    ) * 100

    # Storage

    original_storage = X.nbytes

    compressed_storage = (
        G.nbytes +
        sum(f.nbytes for f in factors)
    )

    reduction = (
        1 - compressed_storage / original_storage
    ) * 100

    results.append({

        "Energy_Threshold": threshold * 100,

        "Selected_Ranks": str(ranks),

        "Actual_Reconstruction_Error": error,

        "Storage_Reduction": reduction,

        "Compressed_Storage": compressed_storage

    })

    print("\nEnergy threshold:", threshold * 100, "%")

    print("Selected ranks:", ranks)

    print("Actual reconstruction error:", error, "%")

    print("Storage reduction:", reduction, "%")


# =====================================
# 7. SAVE RESULTS
# =====================================

df = pd.DataFrame(results)

df.to_csv(
    "energy_validation_results.csv",
    index=False
)

print("\nFINAL VALIDATION RESULTS")

print(df.to_string(index=False))

print("\nENERGY RANK VALIDATION COMPLETED!")