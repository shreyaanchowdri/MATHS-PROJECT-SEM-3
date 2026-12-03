import os
import time
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image
from sklearn.model_selection import train_test_split


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DATASET_PATH = "dataset/seg_test"

OUTPUT_DIR = "rank_variation_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

IMAGE_SIZE = (64, 64)
SAMPLE_PER_CLASS = 500
RANK_CONFIGURATIONS = [
    (8, 8, 3),
    (12, 12, 3),
    (16, 16, 3),
    (24, 24, 3),
    (32, 32, 3)
]

RANDOM_SEED = 42


# --------------------------------------------------
# LOAD TEST IMAGES
# --------------------------------------------------

def load_images():
    images = []
    labels = []

    rng = np.random.default_rng(RANDOM_SEED)

    for class_name in sorted(os.listdir(DATASET_PATH)):
        class_path = os.path.join(DATASET_PATH, class_name)

        if not os.path.isdir(class_path):
            continue

        files = [
            f for f in os.listdir(class_path)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]

        selected = files
        for filename in selected:
            path = os.path.join(class_path, filename)

            try:
                img = Image.open(path).convert("RGB")
                img = img.resize(IMAGE_SIZE)

                array = np.asarray(img, dtype=np.float32) / 255.0

                images.append(array)
                labels.append(class_name)

            except Exception as e:
                print("Skipping:", path, e)

    return np.array(images), np.array(labels)


# --------------------------------------------------
# MODE UNFOLDING
# --------------------------------------------------

def unfold(tensor, mode):
    return np.moveaxis(tensor, mode, 0).reshape(
        tensor.shape[mode], -1
    )


# --------------------------------------------------
# TENSOR N-MODE PRODUCT
# --------------------------------------------------

def mode_product(tensor, matrix, mode):
    result = np.tensordot(matrix, tensor, axes=(1, mode))
    return np.moveaxis(result, 0, mode)


# --------------------------------------------------
# HOSVD COMPRESSION
# --------------------------------------------------

def hosvd_compression(tensor, ranks):

    factors = []

    for mode in range(3):
        matrix = unfold(tensor, mode)

        U, _, _ = np.linalg.svd(
            matrix,
            full_matrices=False
        )

        factors.append(U[:, :ranks[mode]])

    core = tensor

    for mode in range(3):
        core = mode_product(
            core,
            factors[mode].T,
            mode
        )

    return core, factors


# --------------------------------------------------
# ST-HOSVD COMPRESSION
# --------------------------------------------------

def sthosvd_compression(tensor, ranks):

    current = tensor.copy()
    factors = []

    for mode in range(3):

        matrix = unfold(current, mode)

        U, _, _ = np.linalg.svd(
            matrix,
            full_matrices=False
        )

        factor = U[:, :ranks[mode]]

        factors.append(factor)

        current = mode_product(
            current,
            factor.T,
            mode
        )

    return current, factors


# --------------------------------------------------
# RECONSTRUCTION
# --------------------------------------------------

def reconstruct(core, factors):

    result = core

    for mode in range(3):
        result = mode_product(
            result,
            factors[mode],
            mode
        )

    return result


# --------------------------------------------------
# METRICS
# --------------------------------------------------

def calculate_metrics(original, reconstructed, ranks):

    error = np.linalg.norm(
        original - reconstructed
    ) / np.linalg.norm(original)

    mse = np.mean(
        (original - reconstructed) ** 2
    )

    psnr = 10 * np.log10(1.0 / max(mse, 1e-12))

    original_values = np.prod(original.shape)

    compressed_values = (
        np.prod(ranks)
        + sum(
            original.shape[i] * ranks[i]
            for i in range(3)
        )
    )

    compression_ratio = original_values / compressed_values

    storage_reduction = (
        1 - compressed_values / original_values
    ) * 100

    return error * 100, psnr, compression_ratio, storage_reduction


# --------------------------------------------------
# MAIN EXPERIMENT
# --------------------------------------------------

print("\nLoading test images...")

images, labels = load_images()

print("Total images:", len(images))
print("Image shape:", images.shape)

results = []

total_start = time.time()

for ranks in RANK_CONFIGURATIONS:

    print("\n===================================")
    print("Testing ranks:", ranks)
    print("===================================")

    for method_name, compression_function in [
        ("HOSVD", hosvd_compression),
        ("ST-HOSVD", sthosvd_compression)
    ]:

        errors = []
        psnrs = []
        ratios = []
        reductions = []
        decomposition_times = []
        reconstruction_times = []

        for index, image in enumerate(images):

            start = time.time()

            core, factors = compression_function(
                image,
                ranks
            )

            decomposition_time = time.time() - start

            start = time.time()

            reconstructed = reconstruct(core, factors)

            reconstruction_time = time.time() - start

            error, psnr, ratio, reduction = calculate_metrics(
                image,
                reconstructed,
                ranks
            )

            errors.append(error)
            psnrs.append(psnr)
            ratios.append(ratio)
            reductions.append(reduction)

            decomposition_times.append(decomposition_time)
            reconstruction_times.append(reconstruction_time)

        row = {
            "Method": method_name,
            "Rank": str(ranks),
            "Mean_Error_Percent": np.mean(errors),
            "Mean_PSNR_dB": np.mean(psnrs),
            "Compression_Ratio": np.mean(ratios),
            "Storage_Reduction_Percent": np.mean(reductions),
            "Mean_Decomposition_Time": np.mean(decomposition_times),
            "Mean_Reconstruction_Time": np.mean(reconstruction_times)
        }

        results.append(row)

        print("\nMethod:", method_name)
        print("Mean reconstruction error:", round(np.mean(errors), 4), "%")
        print("Mean PSNR:", round(np.mean(psnrs), 4), "dB")
        print("Compression ratio:", round(np.mean(ratios), 4))
        print("Storage reduction:", round(np.mean(reductions), 4), "%")
        print("Decomposition time:", round(np.mean(decomposition_times), 6), "sec")
        print("Reconstruction time:", round(np.mean(reconstruction_times), 6), "sec")


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

df = pd.DataFrame(results)

csv_path = os.path.join(
    OUTPUT_DIR,
    "rank_variation_results.csv"
)

json_path = os.path.join(
    OUTPUT_DIR,
    "rank_variation_results.json"
)

df.to_csv(csv_path, index=False)

with open(json_path, "w") as f:
 json.dump(
    results,
    f,
    indent=4,
    default=lambda x: float(x) if isinstance(x, np.floating)
    else int(x) if isinstance(x, np.integer)
    else str(x)
)   
print("\nResults saved successfully.")


# --------------------------------------------------
# PLOTS
# --------------------------------------------------

metrics = [
    ("Mean_Error_Percent", "Reconstruction Error (%)",
     "rank_error.png"),

    ("Mean_PSNR_dB", "PSNR (dB)",
     "rank_psnr.png"),

    ("Compression_Ratio", "Compression Ratio",
     "rank_compression_ratio.png"),

    ("Storage_Reduction_Percent", "Storage Reduction (%)",
     "rank_storage_reduction.png"),

    ("Mean_Decomposition_Time", "Decomposition Time (seconds)",
     "rank_decomposition_time.png")
]

rank_labels = [str(r) for r in RANK_CONFIGURATIONS]

for metric, ylabel, filename in metrics:

    plt.figure(figsize=(9, 5))

    for method in ["HOSVD", "ST-HOSVD"]:

        subset = df[df["Method"] == method]

        values = [
            subset[subset["Rank"] == rank][metric].values[0]
            for rank in rank_labels
        ]

        plt.plot(
            rank_labels,
            values,
            marker="o",
            label=method
        )

    plt.xlabel("Tensor Rank")
    plt.ylabel(ylabel)
    plt.title(ylabel + " vs Tensor Rank")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT_DIR, filename),
        dpi=300
    )

    plt.close()


print("\n===================================")
print("STEP 10 COMPLETED")
print("===================================")
print("Results folder:", OUTPUT_DIR)
print(df.to_string(index=False))

print("\nTotal experiment time:",
      round(time.time() - total_start, 2),
      "seconds")