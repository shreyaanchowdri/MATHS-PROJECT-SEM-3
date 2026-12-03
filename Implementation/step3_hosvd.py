import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from pathlib import Path
from scipy.linalg import svd
import time

# ==================================
# 1. LOAD IMAGE
# ==================================

IMAGE_PATH = Path("dataset/seg_train/buildings")

image_files = list(IMAGE_PATH.glob("*.jpg"))

if not image_files:
    raise FileNotFoundError("No training images found!")

image = Image.open(image_files[0]).convert("RGB")

image = image.resize((64, 64), Image.Resampling.LANCZOS)

X = np.asarray(image, dtype=np.float32) / 255.0

print("Original tensor shape:", X.shape)


# ==================================
# 2. TENSOR UNFOLDING
# ==================================

def unfold(tensor, mode):

    return np.reshape(
        np.moveaxis(tensor, mode, 0),
        (tensor.shape[mode], -1)
    )


# ==================================
# 3. MODE PRODUCT
# ==================================

def mode_product(tensor, matrix, mode):

    result = np.tensordot(
        matrix,
        tensor,
        axes=(1, mode)
    )

    return np.moveaxis(result, 0, mode)


# ==================================
# 4. STANDARD HOSVD
# ==================================

def hosvd(X, ranks):

    start = time.perf_counter()

    factors = []

    for mode in range(X.ndim):

        X_unfold = unfold(X, mode)

        U, S, VT = svd(
            X_unfold,
            full_matrices=False
        )

        rank = ranks[mode]

        U_r = U[:, :rank].astype(np.float32)

        factors.append(U_r)

        print(
            f"Mode {mode + 1}: "
            f"Unfolding shape = {X_unfold.shape}, "
            f"Selected rank = {rank}"
        )

    # Calculate core tensor

    G = X.copy()

    for mode in range(X.ndim):

        G = mode_product(
            G,
            factors[mode].T,
            mode
        )

    elapsed = time.perf_counter() - start

    return G, factors, elapsed


# ==================================
# 5. RECONSTRUCTION
# ==================================

def reconstruct(G, factors):

    X_hat = G.copy()

    for mode in range(len(factors)):

        X_hat = mode_product(
            X_hat,
            factors[mode],
            mode
        )

    return X_hat


# ==================================
# 6. RANK SELECTION
# ==================================

ranks = (16, 16, 3)

# ==================================
# 7. APPLY HOSVD
# ==================================

G, factors, hosvd_time = hosvd(X, ranks)

print("\nHOSVD RESULTS")

print("Core tensor shape:", G.shape)

for i, factor in enumerate(factors):

    print(
        f"Factor matrix U{i+1}:",
        factor.shape
    )


# ==================================
# 8. RECONSTRUCTION
# ==================================

X_hat = reconstruct(G, factors)

X_hat = np.clip(X_hat, 0, 1)

# ==================================
# 9. APPROXIMATION ERROR
# ==================================

error = np.linalg.norm(
    X - X_hat
) / np.linalg.norm(X)

print("\nAPPROXIMATION ERROR")

print("Relative error:", error)

print("Relative error (%):", error * 100)


# ==================================
# 10. STORAGE ANALYSIS
# ==================================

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

print("\nSTORAGE ANALYSIS")

print("Original storage:", original_storage, "bytes")

print("Compressed storage:", compressed_storage, "bytes")

print("Storage reduction:", storage_reduction, "%")

print("Compression ratio:", compression_ratio)


# ==================================
# 11. SAVE RECONSTRUCTED IMAGE
# ==================================

output = np.uint8(X_hat * 255)

Image.fromarray(output).save(
    "hosvd_reconstructed.png"
)


# ==================================
# 12. VISUAL COMPARISON
# ==================================

plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)

plt.imshow(X)

plt.title("Original Image")

plt.axis("off")


plt.subplot(1, 3, 2)

plt.imshow(X_hat)

plt.title("HOSVD Reconstructed")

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
    "hosvd_comparison.png",
    dpi=300
)

plt.show()


print("\nHOSVD IMPLEMENTATION COMPLETED!")

print("Decomposition time:", hosvd_time, "seconds")