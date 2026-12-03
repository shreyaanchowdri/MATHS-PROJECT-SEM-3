import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image
from pathlib import Path
from scipy.linalg import svd


# ======================================
# 1. LOAD IMAGE
# ======================================

image_path = sorted(
    Path("dataset/seg_train/buildings").glob("*.jpg")
)[0]

image = Image.open(image_path).convert("RGB")

image = image.resize(
    (64, 64),
    Image.Resampling.LANCZOS
)

X = np.asarray(image, dtype=np.float32) / 255.0


# ======================================
# 2. TENSOR OPERATIONS
# ======================================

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


# ======================================
# 3. AUTOMATIC ENERGY RANK
# ======================================

def select_rank(singular_values, threshold):

    energy = singular_values ** 2

    cumulative_energy = (
        np.cumsum(energy) / np.sum(energy)
    )

    rank = np.searchsorted(
        cumulative_energy,
        threshold
    ) + 1

    return rank, cumulative_energy


# ======================================
# 4. ENERGY ANALYSIS
# ======================================

thresholds = [0.90, 0.95, 0.99]

results = []

plt.figure(figsize=(9, 6))

for mode in range(3):

    matrix = unfold(X, mode)

    U, S, VT = svd(
        matrix,
        full_matrices=False
    )

    cumulative_energy = (
        np.cumsum(S ** 2) / np.sum(S ** 2)
    )

    plt.plot(
        range(1, len(S) + 1),
        cumulative_energy,
        label=f"Mode {mode + 1}"
    )

    for threshold in thresholds:

        rank, _ = select_rank(S, threshold)

        results.append({

            "Mode": mode + 1,

            "Energy_Threshold": threshold * 100,

            "Selected_Rank": rank,

            "Actual_Energy": cumulative_energy[rank - 1] * 100

        })

        print(
            f"Mode {mode + 1} | "
            f"Threshold: {threshold * 100}% | "
            f"Selected Rank: {rank} | "
            f"Energy: {cumulative_energy[rank - 1] * 100:.4f}%"
        )


# ======================================
# 5. ENERGY GRAPH
# ======================================

for threshold in thresholds:

    plt.axhline(
        threshold,
        linestyle="--",
        label=f"{threshold * 100}% Energy"
    )

plt.xlabel("Number of Singular Values")

plt.ylabel("Cumulative Energy")

plt.title("Energy-Based Rank Selection")

plt.legend()

plt.grid()

plt.savefig(
    "energy_rank_selection.png",
    dpi=300
)

plt.show()


# ======================================
# 6. SAVE RESULTS
# ======================================

df = pd.DataFrame(results)

df.to_csv(
    "energy_rank_results.csv",
    index=False
)

print("\nENERGY-BASED RANK RESULTS")

print(df.to_string(index=False))

print("\nENERGY-BASED RANK SELECTION COMPLETED!")