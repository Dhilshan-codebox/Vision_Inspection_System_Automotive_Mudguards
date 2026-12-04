"""Validate and split real factory mudguard captures without part leakage.

Input must contain ``manifest.json`` (an array or {"images": [...]}) or
``manifest.csv``. Each row names path, part_id, view, label and metadata with
``metadata.is_synthetic: false``. Images are copied into the dataset root and
the three split manifests are written to ``annotations/``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional

from PIL import Image, UnidentifiedImageError

from src.data.contracts import CANONICAL_CLASSES, CAMERA_VIEWS, UnifiedSample, UnifiedSplitManifest, normalize_label
from src.data.manifest import ManifestBuilder

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


class IngestionError(ValueError):
    """Raised when a raw dataset fails a required integrity/provenance check."""


def load_rows(input_dir: Path) -> list[dict[str, Any]]:
    json_path, csv_path = input_dir / "manifest.json", input_dir / "manifest.csv"
    if json_path.is_file():
        data = json.loads(json_path.read_text(encoding="utf-8"))
        rows = data.get("images") if isinstance(data, dict) else data
        if not isinstance(rows, list):
            raise IngestionError("manifest.json must be a list or an object with an 'images' list")
        return rows
    if csv_path.is_file():
        rows = []
        with csv_path.open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                metadata = row.get("metadata")
                if metadata:
                    try:
                        row["metadata"] = json.loads(metadata)
                    except json.JSONDecodeError as exc:
                        raise IngestionError(f"Invalid metadata JSON in CSV row for {row.get('path')}: {exc}") from exc
                elif row.get("is_synthetic", "").strip().lower() in {"true", "false"}:
                    row["metadata"] = {"is_synthetic": row["is_synthetic"].strip().lower() == "true"}
                rows.append(row)
        return rows
    raise IngestionError(f"Expected {json_path.name} or {csv_path.name} in {input_dir}")


def validate_and_build_samples(input_dir: Path, rows: list[dict[str, Any]], min_parts_per_class: int):
    if not rows:
        raise IngestionError("Input manifest contains no image rows")
    samples: list[UnifiedSample] = []
    part_classes: dict[str, str] = {}
    distribution: Counter[tuple[str, str]] = Counter()
    class_parts: dict[str, set[str]] = defaultdict(set)
    seen_paths: set[str] = set()
    errors: list[str] = []

    for index, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            errors.append(f"row {index}: expected an object")
            continue
        rel = str(row.get("path", "")).strip()
        part_id = str(row.get("part_id", "")).strip()
        view = str(row.get("view", row.get("view_id", ""))).strip().lower().removeprefix("cam_").removeprefix("view_")
        label = normalize_label(str(row.get("label", "")))
        metadata = row.get("metadata")
        if not rel or not part_id or not view or not label:
            errors.append(f"row {index}: path, part_id, view, and label are required")
            continue
        if Path(rel).is_absolute() or ".." in Path(rel).parts:
            errors.append(f"row {index} ({rel}): path must stay inside the input directory")
            continue
        if rel in seen_paths:
            errors.append(f"row {index} ({rel}): duplicate path")
            continue
        seen_paths.add(rel)
        if not isinstance(metadata, dict) or "is_synthetic" not in metadata or metadata["is_synthetic"] is not False:
            errors.append(f"row {index} ({rel}): metadata.is_synthetic must explicitly be false")
            continue
        if view not in CAMERA_VIEWS:
            errors.append(f"row {index} ({rel}): invalid view {view!r}; expected {CAMERA_VIEWS}")
            continue
        if label not in CANONICAL_CLASSES:
            errors.append(f"row {index} ({rel}): invalid label {label!r}; expected {CANONICAL_CLASSES}")
            continue
        image_path = (input_dir / rel).resolve()
        try:
            image_path.relative_to(input_dir.resolve())
        except ValueError:
            errors.append(f"row {index} ({rel}): resolved path escapes input directory")
            continue
        if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_SUFFIXES:
            errors.append(f"row {index} ({rel}): image file is missing or has unsupported extension")
            continue
        try:
            with Image.open(image_path) as image:
                image.verify()
            with Image.open(image_path) as image:
                width, height = image.size
                image.load()
                if width < 640 or height < 480:
                    raise IngestionError(f"{width}x{height} is below minimum 640x480")
        except (OSError, UnidentifiedImageError, Image.DecompressionBombError, IngestionError) as exc:
            errors.append(f"row {index} ({rel}): unreadable/invalid image: {exc}")
            continue

        previous_label = part_classes.setdefault(part_id, label)
        if previous_label != label:
            errors.append(f"part_id {part_id!r} has conflicting labels {previous_label!r} and {label!r}")
            continue
        sample_id = len(samples) + 1
        samples.append(UnifiedSample(
            image_id=sample_id,
            file_name=rel.replace("\\", "/"),
            part_id=part_id,
            view=view,
            label=label,
            width=width,
            height=height,
        ))
        distribution[(label, view)] += 1
        class_parts[label].add(part_id)

    for label in CANONICAL_CLASSES:
        count = len(class_parts[label])
        if count < min_parts_per_class:
            errors.append(f"class {label!r} has {count} physical parts; requires at least {min_parts_per_class}")
    if errors:
        raise IngestionError("Dataset validation failed:\n- " + "\n- ".join(errors))
    return samples, distribution, class_parts


def split_by_part(samples: list[UnifiedSample], seed: int = 42) -> dict[str, list[UnifiedSample]]:
    """Stratify per class, keeping every view of each part in one split."""
    import random

    groups: dict[str, list[UnifiedSample]] = defaultdict(list)
    for sample in samples:
        groups[sample.part_id].append(sample)
    by_class: dict[str, list[str]] = defaultdict(list)
    for part_id, group in groups.items():
        labels = {sample.label for sample in group}
        if len(labels) != 1:
            raise IngestionError(f"part_id {part_id!r} has multiple labels")
        by_class[next(iter(labels))].append(part_id)
    split_parts = {name: set() for name in ("train", "val", "test")}
    for class_index, label in enumerate(CANONICAL_CLASSES):
        part_ids = sorted(by_class[label])
        random.Random(seed + class_index).shuffle(part_ids)
        count = len(part_ids)
        if count < 3:
            raise IngestionError(f"class {label!r} needs at least 3 parts for train/val/test")
        train_count = max(1, int(count * 0.70))
        val_count = max(1, int(count * 0.15))
        if train_count + val_count >= count:
            train_count = count - 2
            val_count = 1
        split_parts["train"].update(part_ids[:train_count])
        split_parts["val"].update(part_ids[train_count:train_count + val_count])
        split_parts["test"].update(part_ids[train_count + val_count:])
    result = {name: [sample for sample in samples if sample.part_id in part_ids] for name, part_ids in split_parts.items()}
    assert_no_part_leakage(result)
    return result


def assert_no_part_leakage(splits: dict[str, list[UnifiedSample]]) -> None:
    owners: dict[str, str] = {}
    for split_name, records in splits.items():
        for sample in records:
            if sample.part_id in owners:
                raise IngestionError(f"part_id leakage: {sample.part_id!r} in {owners[sample.part_id]} and {split_name}")
            owners[sample.part_id] = split_name


def print_distribution(distribution: Counter, class_parts: dict[str, set[str]]) -> None:
    print("\nClass/view distribution (images; physical parts per class)")
    print(f"{'class':24} {'side':>8} {'front':>8} {'top':>8} {'parts':>8}")
    for label in CANONICAL_CLASSES:
        counts = [distribution[(label, view)] for view in CAMERA_VIEWS]
        print(f"{label:24} {counts[0]:8d} {counts[1]:8d} {counts[2]:8d} {len(class_parts[label]):8d}")


def write_splits(samples, splits, output_root: Path, annotations_dir: Path) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    annotations_dir.mkdir(parents=True, exist_ok=True)
    for split_name, records in splits.items():
        manifest = UnifiedSplitManifest(split=split_name, dataset_source="factory_real", samples=records)
        ManifestBuilder.save_unified_manifest(manifest, annotations_dir / f"{split_name}.json")
    provenance = {
        "dataset_source": "factory_real",
        "dataset_origin": "real_factory",
        "source_manifest_rows": len(samples),
        "physical_parts": len({sample.part_id for sample in samples}),
        "production_validation_eligible": True,
        "note": "Source images were validated as non-synthetic; provenance still requires human/data governance verification.",
    }
    (annotations_dir / "dataset_info.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Audit and split real factory mudguard images by physical part")
    parser.add_argument("--input-dir", type=Path, default=Path("data/real_raw"))
    parser.add_argument("--output-root", type=Path, default=Path("."), help="Root where raw images are already addressable; defaults to project root")
    parser.add_argument("--annotations-dir", type=Path, default=Path("annotations"))
    parser.add_argument("--min-parts-per-class", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    try:
        rows = load_rows(args.input_dir)
        samples, distribution, class_parts = validate_and_build_samples(args.input_dir, rows, args.min_parts_per_class)
        print_distribution(distribution, class_parts)
        splits = split_by_part(samples, args.seed)
        # Store manifest image paths relative to output_root; copy with source-relative layout.
        for sample in samples:
            source = (args.input_dir / sample.file_name).resolve()
            destination = (args.output_root / sample.file_name).resolve()
            destination.parent.mkdir(parents=True, exist_ok=True)
            if source != destination:
                if destination.exists() and hashlib.sha256(destination.read_bytes()).digest() != hashlib.sha256(source.read_bytes()).digest():
                    raise IngestionError(f"Refusing to overwrite a different existing image: {destination}")
                if not destination.exists():
                    shutil.copy2(source, destination)
        write_splits(samples, splits, args.output_root, args.annotations_dir)
        print("\nWrote leak-free factory_real manifests:")
        for split_name, records in splits.items():
            print(f"  {args.annotations_dir / (split_name + '.json')}: {len(records)} images, {len({r.part_id for r in records})} parts")
        return 0
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
