from __future__ import annotations

import argparse
import shutil
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Map original folders to required classes
CATEGORY_MAP = {
    "wet_waste": ["organic"],
    "dry_waste": ["cardboard", "glass", "metal", "paper", "plastic", "trash"],
    "e_waste": [
        "Battery",
        "Keyboard",
        "Microwave",
        "Mobile",
        "Mouse",
        "PCB",
        "Player",
        "Printer",
        "Television",
        "Washing Machine",
    ],
}


def iter_images(folder: Path):
    for p in folder.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            yield p


def build_dataset(base_dir: Path, source_name: str, target_name: str, rebuild: bool) -> None:
    source_dir = base_dir / source_name
    target_dir = base_dir / target_name

    if not source_dir.exists():
        raise FileNotFoundError(f"Source folder not found: {source_dir}")

    if rebuild and target_dir.exists():
        shutil.rmtree(target_dir)

    target_dir.mkdir(parents=True, exist_ok=True)

    available_folders = {d.name for d in source_dir.iterdir() if d.is_dir()}
    used_sources = set()

    summary = {}

    for target_class, source_folders in CATEGORY_MAP.items():
        class_target = target_dir / target_class
        class_target.mkdir(parents=True, exist_ok=True)
        copied_count = 0

        for source_folder_name in source_folders:
            source_folder = source_dir / source_folder_name
            if not source_folder.exists():
                print(f"[WARN] Missing source folder: {source_folder_name}")
                continue

            used_sources.add(source_folder_name)
            for idx, src in enumerate(iter_images(source_folder)):
                # Prefix with original folder for traceability
                safe_prefix = source_folder_name.replace(" ", "_")
                dst = class_target / f"{safe_prefix}_{idx:05d}{src.suffix.lower()}"
                shutil.copy2(src, dst)
                copied_count += 1

        summary[target_class] = copied_count

    unused = sorted(available_folders - used_sources)

    print("\nDataset rebuild completed.")
    print(f"Source: {source_dir}")
    print(f"Target: {target_dir}")
    print("\nClass counts:")
    for cls, count in summary.items():
        print(f"- {cls}: {count}")

    if unused:
        print("\nUnused source folders:")
        for name in unused:
            print(f"- {name}")


def main():
    parser = argparse.ArgumentParser(description="Build project dataset into wet_waste/dry_waste/e_waste.")
    parser.add_argument("--base-dir", default=".", help="Base directory containing source and target folders")
    parser.add_argument("--source", default="balanced_waste_images", help="Source folder name")
    parser.add_argument("--target", default="dataset", help="Target folder name")
    parser.add_argument("--rebuild", action="store_true", help="Delete and rebuild target dataset")
    args = parser.parse_args()

    build_dataset(
        base_dir=Path(args.base_dir).resolve(),
        source_name=args.source,
        target_name=args.target,
        rebuild=args.rebuild,
    )


if __name__ == "__main__":
    main()
