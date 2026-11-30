import argparse
import hashlib
import os
from pathlib import Path
import random
import shutil
import stat
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).resolve().parent
SOURCE = BASE_DIR / "data" / "raw"
DEST = BASE_DIR / "data" / "split"
SEED = 42
SPLITS = ("train", "val", "test")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".avif"}


def file_sha256(path: Path) -> str:
    """Return the SHA-256 hex digest for a file."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def deduplicate_images(paths: list[Path]) -> tuple[list[Path], list[Path]]:
    """Keep the first file for each unique SHA-256 hash and return kept and skipped paths."""
    seen: set[str] = set()
    kept: list[Path] = []
    skipped: list[Path] = []
    for path in sorted(paths):
        digest = file_sha256(path)
        if digest in seen:
            skipped.append(path)
        else:
            seen.add(digest)
            kept.append(path)
    return kept, skipped


def compute_split_counts(n: int) -> tuple[int, int, int]:
    """Compute (train, val, test) counts ensuring at least 1 image per split when n >= 3."""
    if n < 3:
        raise SystemExit(f"Need at least 3 unique images per class to split into train/val/test, found {n}.")
    n_val = max(1, int(n * 0.15))
    n_test = max(1, int(n * 0.15))
    n_train = n - n_val - n_test
    if n_train < 1:
        n_train = 1
        n_val = 1
        n_test = n - n_train - n_val
    return n_train, n_val, n_test


def export_rgb_jpeg(src: Path, dst: Path) -> None:
    """Convert any supported image (including WEBP/AVIF) to an EXIF-oriented RGB JPEG."""
    with Image.open(src) as img:
        rgb = ImageOps.exif_transpose(img).convert("RGB")
        rgb.save(dst, format="JPEG", quality=95)


def clear_existing_split(dest: Path) -> None:
    """Remove previously split image files without failing on OneDrive read-only directories."""
    def _on_exc(func, path, _exc):
        os.chmod(path, stat.S_IWRITE)
        func(path)

    for item in dest.rglob("*"):
        if item.is_file():
            os.chmod(item, stat.S_IWRITE)
            item.unlink()
    for sub in sorted((p for p in dest.rglob("*") if p.is_dir()), reverse=True):
        try:
            shutil.rmtree(sub, onexc=_on_exc)
        except OSError:
            pass


def main():
    parser = argparse.ArgumentParser(description="Split raw onion images into train/val/test folders.")
    parser.add_argument("-y", "--force", action="store_true", help="Overwrite existing split without prompting.")
    args = parser.parse_args()

    if DEST.exists() and any(p for p in DEST.rglob("*") if p.is_file()):
        if not args.force:
            answer = input(f"{DEST} already contains files. Delete and recreate it? [y/N]: ").strip().lower()
            if answer != "y":
                print("Cancelled. Existing split left unchanged.")
                return
        clear_existing_split(DEST)

    random.seed(SEED)
    total = 0
    for class_dir in sorted(p for p in SOURCE.iterdir() if p.is_dir()):
        raw_images = [p for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS]
        images, duplicates = deduplicate_images(raw_images)
        if duplicates:
            dup_names = ", ".join(d.name for d in duplicates)
            print(f"Skipped exact duplicate(s) in {class_dir.name}: {dup_names}")

        random.shuffle(images)
        n = len(images)
        if n < 10:
            print(f"WARNING: {class_dir.name} has only {n} unique images. Collect more; results may be unreliable.")

        n_train, n_val, _ = compute_split_counts(n)
        groups = {
            "train": images[:n_train],
            "val": images[n_train:n_train + n_val],
            "test": images[n_train + n_val:],
        }
        for split in SPLITS:
            out = DEST / split / class_dir.name
            out.mkdir(parents=True, exist_ok=True)
            for i, src in enumerate(groups[split]):
                # Convert to RGB JPEG so TensorFlow image_dataset_from_directory loads all formats reliably.
                dst = out / f"{class_dir.name}_{i:05d}.jpg"
                export_rgb_jpeg(src, dst)
        counts = ", ".join(f"{s}={len(groups[s])}" for s in SPLITS)
        print(f"{class_dir.name}: {n} unique images ({counts})")
        total += n
    if total == 0:
        raise SystemExit("No images found. Add images to data/raw/<class>/ first.")
    print(f"\nCreated split at {DEST.resolve()}. Total unique images: {total}")
    print("Important: visually inspect labels and avoid near-duplicate photos across splits.")


if __name__ == "__main__":
    main()
