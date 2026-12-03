import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from PIL import Image
import random

# Dataset paths
TRAIN_PATH = Path("dataset/seg_train")
TEST_PATH = Path("dataset/seg_test")

# Image settings
IMG_SIZE = (64, 64)

CATEGORIES = [
    "buildings",
    "forest",
    "glacier",
    "mountain",
    "sea",
    "street"
]

# Reproducibility
random.seed(42)
np.random.seed(42)


def load_image(image_path):

    image = Image.open(image_path).convert("RGB")

    image = image.resize(
        IMG_SIZE,
        Image.Resampling.LANCZOS
    )

    # Convert to numerical tensor
    tensor = np.asarray(image, dtype=np.float32)

    # Normalize pixel values
    tensor = tensor / 255.0

    return tensor


# Display sample images
fig, axes = plt.subplots(
    2, 6,
    figsize=(16, 7)
)

sample_tensors = []
sample_labels = []

for i, category in enumerate(CATEGORIES):

    category_path = TRAIN_PATH / category

    image_files = list(category_path.glob("*.jpg"))

    selected_images = random.sample(
        image_files,
        min(2, len(image_files))
    )

    for j, image_path in enumerate(selected_images):

        tensor = load_image(image_path)

        sample_tensors.append(tensor)
        sample_labels.append(category)

        axes[j, i].imshow(tensor)

        axes[j, i].set_title(category)

        axes[j, i].axis("off")


plt.suptitle(
    "Intel Image Classification Dataset - Sample Images",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    "sample_images.png",
    dpi=300
)

plt.show()


# Convert sample images into tensor array
X_samples = np.array(sample_tensors)

y_samples = np.array(sample_labels)

print("\nPREPROCESSING RESULTS")

print("-----------------------------")

print("Number of sample images:", len(X_samples))

print("Tensor shape:", X_samples.shape)

print("Data type:", X_samples.dtype)

print("Minimum pixel value:", X_samples.min())

print("Maximum pixel value:", X_samples.max())

print("Categories:", np.unique(y_samples))


# Save sample tensors
np.save("sample_tensors.npy", X_samples)

np.save("sample_labels.npy", y_samples)

print("\nSample tensors saved successfully!")