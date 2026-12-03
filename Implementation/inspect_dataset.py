import os
from pathlib import Path
from collections import Counter
from PIL import Image

# Dataset location
DATASET_PATH = Path("dataset")

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp"
}

def find_folder(name):
    matches = list(DATASET_PATH.rglob(name))
    for folder in matches:
        if folder.is_dir():
            return folder
    return None


def inspect_folder(folder_name):

    folder = find_folder(folder_name)

    if folder is None:
        print(f"\n{folder_name}: NOT FOUND")
        return

    print("\n" + "=" * 50)
    print("DATASET:", folder_name)
    print("LOCATION:", folder)
    print("=" * 50)

    total_images = 0
    corrupted = 0
    dimensions = Counter()
    image_modes = Counter()

    for category in sorted(folder.iterdir()):

        if not category.is_dir():
            continue

        category_count = 0

        for image_path in category.rglob("*"):

            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            try:
                with Image.open(image_path) as img:
                    img.verify()

                with Image.open(image_path) as img:
                    dimensions[img.size] += 1
                    image_modes[img.mode] += 1

                category_count += 1
                total_images += 1

            except Exception:
                corrupted += 1

        print(f"{category.name}: {category_count} images")

    print("\nTotal images:", total_images)
    print("Corrupted images:", corrupted)

    print("\nImage dimensions:")
    for size, count in dimensions.most_common(10):
        print(size, ":", count)

    print("\nImage modes:")
    for mode, count in image_modes.items():
        print(mode, ":", count)


if __name__ == "__main__":

    inspect_folder("seg_train")
    inspect_folder("seg_test")
    inspect_folder("seg_pred")
