
import csv
import shutil
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split
from src.config import *


def valid_images(folder):
    result = []

    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            try:
                with Image.open(path) as image:
                    image.verify()
                result.append(path)

            except (UnidentifiedImageError, OSError, ValueError):
                print("Skipping unreadable image:", path)

    return result


def create_splits():
    validate_dataset()

    sources = {
        "damaged": valid_images(DAMAGED_DIR),
        "intact": valid_images(INTACT_DIR)
    }

    for label, paths in sources.items():
        print(f"{label}: {len(paths)} valid images")

        if len(paths) < 3:
            raise ValueError(f"Need at least 3 valid images in {label}.")

    if PROCESSED_DIR.exists():
        shutil.rmtree(PROCESSED_DIR)

    for split in ("train", "validation", "test"):
        for label in CLASS_NAMES:
            (PROCESSED_DIR / split / label).mkdir(
                parents=True, exist_ok=True
            )

    manifest = []

    for label, paths in sources.items():

        train, temporary = train_test_split(
            paths, test_size=0.30, random_state=SEED
        )

        val, test = train_test_split(
            temporary, test_size=0.50, random_state=SEED
        )

        for split, subset in (
            ("train", train),
            ("validation", val),
            ("test", test)
        ):

            for i, source in enumerate(subset):

                # Convert WebP images to JPEG for TensorFlow compatibility.
                extension = (
                    ".jpg"
                    if source.suffix.lower() == ".webp"
                    else source.suffix.lower()
                )

                target = (
                    PROCESSED_DIR / split / label /
                    f"{label}_{i:04d}{extension}"
                )

                if source.suffix.lower() == ".webp":
                    with Image.open(source) as image:
                        image.convert("RGB").save(
                            target, format="JPEG", quality=95
                        )
                else:
                    shutil.copy2(source, target)

                manifest.append([
                    str(source.resolve()),
                    split,
                    label,
                    str(target)
                ])

    with SPLIT_MANIFEST.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.writer(file)
        writer.writerow([
            "source", "split", "class", "copied_to"
        ])
        writer.writerows(manifest)

    print("\nFINAL DATASET COUNTS")

    for split in ("train", "validation", "test"):

        counts = {
            label: len(list(
                (PROCESSED_DIR / split / label).glob("*")
            ))
            for label in CLASS_NAMES
        }

        print(split, counts, "total", sum(counts.values()))

    print("\nSplit manifest:", SPLIT_MANIFEST)


if __name__ == "__main__":
    create_splits()
