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

from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix
)

import joblib

warnings.filterwarnings("ignore")

# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE = Path(__file__).resolve().parent

DATA = BASE / "dataset"
TRAIN = DATA / "seg_train"
TEST = DATA / "seg_test"

OUT = BASE / "hosvd_sthosvd_svm_results"
OUT.mkdir(exist_ok=True)

CLASSES = [
    "buildings", "forest", "glacier",
    "mountain", "sea", "street"
]

IMAGE_SIZE = (64, 64)

R1 = 16
R2 = 16

BASIS_PER_CLASS = 100

SEED = 42
SVM_C = 1.0


# ==========================================
# 2. LOAD IMAGE PATHS
# ==========================================

def get_paths(folder):

    paths = []
    labels = []

    print("\nReading:", folder.name)

    for cls in CLASSES:

        directory = folder / cls

        if not directory.exists():
            raise FileNotFoundError(directory)

        files = sorted([
            p for p in directory.iterdir()
            if p.suffix.lower() in
            [".jpg", ".jpeg", ".png", ".bmp", ".webp"]
        ])

        print(cls, ":", len(files))

        paths.extend(files)
        labels.extend([cls] * len(files))

    return paths, np.array(labels)


# ==========================================
# 3. IMAGE PREPROCESSING
# ==========================================

def read_image(path):

    with Image.open(path) as image:

        image = image.convert("RGB")

        image = image.resize(
            IMAGE_SIZE,
            Image.Resampling.BILINEAR
        )

        return np.asarray(
            image, dtype=np.float32
        ) / 255.0


# ==========================================
# 4. SELECT TRAINING SAMPLE FOR BASES
# ==========================================

def select_sample(labels):

    rng = np.random.default_rng(SEED)

    selected = []

    for cls in CLASSES:

        indices = np.flatnonzero(labels == cls)

        chosen = rng.choice(
            indices,
            min(BASIS_PER_CLASS, len(indices)),
            replace=False
        )

        selected.extend(chosen)

    return selected


# ==========================================
# 5. EIGENVECTOR CALCULATION
# ==========================================

def get_basis(covariance, rank):

    values, vectors = np.linalg.eigh(covariance)

    order = np.argsort(values)[::-1][:rank]

    return vectors[:, order].astype(np.float32)


# ==========================================
# 6. HOSVD BASIS LEARNING
# ==========================================

def learn_hosvd(paths, indices):

    cov1 = np.zeros((64, 64), dtype=np.float64)
    cov2 = np.zeros((64, 64), dtype=np.float64)

    start = time.perf_counter()

    print("\nLearning HOSVD bases...")

    for count, idx in enumerate(indices, 1):

        x = read_image(paths[idx]).astype(np.float64)

        a = x.reshape(64, 192)

        b = x.transpose(1, 0, 2).reshape(64, 192)

        cov1 += a @ a.T
        cov2 += b @ b.T

        if count % 200 == 0 or count == len(indices):
            print("HOSVD:", count, "/", len(indices))

    u1 = get_basis(cov1, R1)
    u2 = get_basis(cov2, R2)

    print("HOSVD basis time:",
          round(time.perf_counter() - start, 2), "seconds")

    return u1, u2


# ==========================================
# 7. ST-HOSVD BASIS LEARNING
# ==========================================

def learn_sthosvd(paths, indices):

    cov1 = np.zeros((64, 64), dtype=np.float64)

    start = time.perf_counter()

    print("\nLearning ST-HOSVD bases...")

    # First mode

    for count, idx in enumerate(indices, 1):

        x = read_image(paths[idx]).astype(np.float64)

        a = x.reshape(64, 192)

        cov1 += a @ a.T

    u1 = get_basis(cov1, R1)

    # Second mode after first-mode projection

    cov2 = np.zeros((64, 64), dtype=np.float64)

    for count, idx in enumerate(indices, 1):

        x = read_image(paths[idx]).astype(np.float64)

        projected = np.einsum(
            "hi,hwc->iwc",
            u1, x,
            optimize=True
        )

        a = projected.transpose(1, 0, 2).reshape(
            64, R1 * 3
        )

        cov2 += a @ a.T

    u2 = get_basis(cov2, R2)

    print("ST-HOSVD basis time:",
          round(time.perf_counter() - start, 2), "seconds")

    return u1, u2


# ==========================================
# 8. FEATURE EXTRACTION
# ==========================================

def extract_features(paths, u1, u2, name):

    features = np.empty(
        (len(paths), R1 * R2 * 3),
        dtype=np.float32
    )

    start = time.perf_counter()

    print("\nExtracting", name, "features...")

    for i, path in enumerate(paths):

        x = read_image(path)

        core = np.einsum(
            "hi,hwc,wj->ijc",
            u1, x, u2,
            optimize=True
        )

        features[i] = core.reshape(-1)

        if (i + 1) % 1000 == 0 or i + 1 == len(paths):

            print(name, i + 1, "/", len(paths))

    elapsed = time.perf_counter() - start

    print("Feature shape:", features.shape)

    print("Feature extraction time:",
          round(elapsed, 2), "seconds")

    return features, elapsed


# ==========================================
# 9. SVM CLASSIFICATION
# ==========================================

def run_svm(name, x_train, y_train, x_test, y_test):

    print("\n===================================")
    print("TRAINING", name, "+ SVM")
    print("===================================")

    model = make_pipeline(

        StandardScaler(),

        LinearSVC(
            C=SVM_C,
            class_weight="balanced",
            max_iter=5000,
            random_state=SEED,
            dual=True
        )
    )

    start = time.perf_counter()

    model.fit(x_train, y_train)

    training_time = time.perf_counter() - start

    start = time.perf_counter()

    predictions = model.predict(x_test)

    prediction_time = time.perf_counter() - start

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test, predictions,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test, predictions,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_test, predictions,
        average="macro",
        zero_division=0
    )

    print("\nAccuracy:", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision * 100, 2), "%")
    print("Recall:", round(recall * 100, 2), "%")
    print("F1 Score:", round(f1 * 100, 2), "%")

    print("\nClassification report:")

    report = classification_report(
        y_test,
        predictions,
        labels=CLASSES,
        zero_division=0
    )

    print(report)

    # Confusion matrix

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=CLASSES
    )

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASSES,
        yticklabels=CLASSES
    )

    plt.title(name + " + SVM Confusion Matrix")

    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.tight_layout()

    plt.savefig(
        OUT / (name.lower() + "_confusion_matrix.png"),
        dpi=180
    )

    plt.close()

    joblib.dump(
        model,
        OUT / (name.lower() + "_svm_model.pkl")
    )

    return {
        "Method": name + " + SVM",
        "Accuracy": accuracy * 100,
        "Precision": precision * 100,
        "Recall": recall * 100,
        "F1_Score": f1 * 100,
        "SVM_Training_Time": training_time,
        "Prediction_Time": prediction_time
    }


# ==========================================
# 10. MAIN EXPERIMENT
# ==========================================

def main():

    print("\nHOSVD AND ST-HOSVD + SVM")

    train_paths, y_train = get_paths(TRAIN)

    test_paths, y_test = get_paths(TEST)

    print("\nTraining images:", len(train_paths))
    print("Testing images:", len(test_paths))

    indices = select_sample(y_train)

    print("\nBasis learning sample:", len(indices))

    # Learn decomposition bases

    u1_h, u2_h = learn_hosvd(
        train_paths, indices
    )

    u1_s, u2_s = learn_sthosvd(
        train_paths, indices
    )

    # HOSVD features

    x_train_h, h_train_time = extract_features(
        train_paths, u1_h, u2_h, "HOSVD TRAIN"
    )

    x_test_h, h_test_time = extract_features(
        test_paths, u1_h, u2_h, "HOSVD TEST"
    )

    # ST-HOSVD features

    x_train_s, s_train_time = extract_features(
        train_paths, u1_s, u2_s, "ST-HOSVD TRAIN"
    )

    x_test_s, s_test_time = extract_features(
        test_paths, u1_s, u2_s, "ST-HOSVD TEST"
    )

    # Classification

    result_h = run_svm(
        "HOSVD",
        x_train_h, y_train,
        x_test_h, y_test
    )

    result_s = run_svm(
        "ST-HOSVD",
        x_train_s, y_train,
        x_test_s, y_test
    )

    # Save results

    results = pd.DataFrame([
        result_h,
        result_s
    ])

    results.to_csv(
        OUT / "comparison_results.csv",
        index=False
    )

    with open(OUT / "comparison_results.json", "w") as f:

        json.dump(
            results.to_dict(orient="records"),
            f,
            indent=4
        )

    # Comparison graph

    results.set_index("Method")[
        ["Accuracy", "Precision", "Recall", "F1_Score"]
    ].plot(
        kind="bar",
        figsize=(10, 6)
    )

    plt.ylabel("Percentage (%)")
    plt.ylim(0, 100)

    plt.title("HOSVD vs ST-HOSVD + SVM")

    plt.tight_layout()

    plt.savefig(
        OUT / "classification_comparison.png",
        dpi=180
    )

    plt.close()

    print("\n===================================")
    print("EXPERIMENT COMPLETED")
    print("===================================")

    print(results.to_string(index=False))

    print("\nResults saved in:")
    print(OUT)


if __name__ == "__main__":
    main()