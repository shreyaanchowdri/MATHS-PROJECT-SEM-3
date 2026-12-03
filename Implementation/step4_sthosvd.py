import numpy as np
import matplotlib.pyplot as plt
import time

from PIL import Image
from pathlib import Path
from scipy.linalg import svd


# =====================================
# 1. LOAD ORIGINAL IMAGE
# =====================================

IMAGE_PATH = Path("dataset/seg_train/buildings")

image_files = sorted(IMAGE_PATH.glob("*.jpg"))

if not image_files:
    raise FileNotFoundError("No images found!")

image = Image.open(image_files[0]).convert("RGB")

image = image.resize((64, 64))

X = np.asarray(image, dtype=np.float32) / 255.0

print("Original tensor:", X.shape)


# =====================================
# 2. TENSOR UNFOLDING
# =====================================

def unfold(tensor, mode):

    return np.reshape(
        np.moveaxis(tensor, mode, 0),
        (tensor.shape[mode], -1)
    )


# =====================================
# 3. MODE PRODUCT
# =====================================

def mode_product(tensor, matrix, mode):

    result = np.tensordot(
        matrix,
        tensor,
        axes=(1, mode)
    )

    return np.moveaxis(result, 0, mode)


# =====================================
# 4. ST-HOSVD ALGORITHM
# =====================================

def st_hosvd(X, ranks):

    start = time.perf_counter()

    current = X.copy()

    factors = [None] * X.ndim

    for mode in range(X.ndim):

        print("\nProcessing Mode:", mode + 1)

        # Unfold current tensor

        matrix = unfold(current, mode)

        print("Current unfolding:", matrix.shape)

        # Perform SVD

        U, S, VT = svd(
            matrix,
            full_matrices=False
        )

        rank = ranks[mode]

        # Select leading singular vectors

        U_r = U[:, :rank].astype(np.float32)

        factors[mode] = U_r

        print("Selected rank:", rank)

        # Immediately compress current tensor

        current = mode_product(
            current,
            U_r.T,
            mode
        )

        print(
            "Intermediate tensor:",
            current.shape
        )

    elapsed = time.perf_counter() - start

    return current, factors, elapsed


# =====================================
# 5. RECONSTRUCTION
# =====================================

def reconstruct(G, factors):

    result = G.copy()

    for mode in range(len(factors)):

        result = mode_product(
            result,
            factors[mode],
            mode
        )

    return result


# =====================================
# 6. EXPERIMENTAL RANK
# =====================================

ranks = (16, 16, 3)


# =====================================
# 7. APPLY ST-HOSVD
# =====================================

G, factors, decomposition_time = st_hosvd(
    X,
    ranks
)


# =====================================
# 8. RECONSTRUCTION
# =====================================

X_hat = reconstruct(G, factors)

X_hat = np.clip(X_hat, 0, 1)


# =====================================
# 9. APPROXIMATION ERROR
# =====================================

error = (
    np.linalg.norm(X - X_hat) /
    np.linalg.norm(X)
)

print("\nST-HOSVD APPROXIMATION ERROR")

print("Relative error:", error)

print("Error percentage:", error * 100)


# =====================================
# 10. STORAGE ANALYSIS
# =====================================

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

print("\nST-HOSVD STORAGE ANALYSIS")

print("Original storage:", original_storage)

print("Compressed storage:", compressed_storage)

print("Storage reduction:", storage_reduction, "%")

print("Compression ratio:", compression_ratio)


# =====================================
# 11. SAVE RECONSTRUCTED IMAGE
# =====================================

output = np.uint8(X_hat * 255)

Image.fromarray(output).save(
    "sthosvd_reconstructed.png"
)


# =====================================
# 12. VISUAL COMPARISON
# =====================================

plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)

plt.imshow(X)

plt.title("Original Image")

plt.axis("off")


plt.subplot(1, 3, 2)

plt.imshow(X_hat)

plt.title("ST-HOSVD Reconstructed")

plt.axis("off")


plt.subplot(1, 3, 3)

difference = np.mean(
    np.abs(X - X_hat),
    axis=2
)

plt.imshow(difference, cmap="magma")

plt.title("Difference Map")

plt.axis("off")


plt.tight_layout()

plt.savefig(
    "sthosvd_comparison.png",
    dpi=300
)

plt.show()


print("\nST-HOSVD IMPLEMENTATION COMPLETED!")

print("Decomposition time:", decomposition_time)