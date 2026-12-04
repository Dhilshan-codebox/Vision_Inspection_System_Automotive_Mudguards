#!/usr/bin/env python3
"""
Seed Dataset Generator for AI Mudguard Quality Inspection.

Generates a multi-view automotive mudguard dataset in `data/raw/` where each physical
part (`part_0001`, `part_0002`, ...) is captured across 3 camera views (`side`, `front`, `top`):
    part_{part_id:04d}_cam_{view}.png

Writes unified, schema-validated manifests (`annotations/train.json`, `annotations/val.json`,
`annotations/test.json`) using deterministic group-stratified splitting by `part_id` (70/15/15).
"""

import argparse
import json
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np
from PIL import Image, ImageDraw

from src.data.contracts import (
    BBoxAnnotation,
    CAMERA_VIEWS,
    CANONICAL_CLASSES,
    UnifiedSample,
    UnifiedSplitManifest,
)
from src.data.manifest import ManifestBuilder


def generate_mudguard_base(width: int = 640, height: int = 640, view: str = "side") -> Image.Image:
    """Generate a realistic automotive mudguard body panel with view-dependent geometry."""
    img = Image.new("RGB", (width, height), color=(30, 32, 36))
    draw = ImageDraw.Draw(img)

    if view == "front":
        points = [(180, 560), (190, 220), (260, 120), (380, 120), (450, 220), (460, 560)]
    elif view == "top":
        points = [(120, 440), (140, 200), (320, 150), (500, 200), (520, 440), (320, 480)]
    else:  # side
        points = [
            (80, 560), (90, 300), (160, 160), (280, 100), (400, 100),
            (520, 160), (560, 300), (570, 560), (510, 560), (500, 340),
            (440, 240), (320, 200), (200, 240), (140, 340), (130, 560),
        ]

    draw.polygon(points, fill=(165, 170, 175), outline=(130, 135, 140))
    inner_points = [(p[0] + (2 if p[0] < 320 else -2), p[1] + 2) for p in points]
    draw.polygon(inner_points, fill=(175, 180, 185), outline=(140, 145, 150))
    return img


def add_defect(img: Image.Image, defect_type: str, seed: int = 42) -> Tuple[Image.Image, Optional[List[float]]]:
    """Render synthetic defect pattern on mudguard surface and return (image, bbox [x, y, w, h])."""
    draw = ImageDraw.Draw(img)
    rng = np.random.RandomState(seed)

    if defect_type == "scratch":
        x1 = int(rng.randint(220, 350))
        y1 = int(rng.randint(220, 380))
        length = int(rng.randint(60, 120))
        angle = float(rng.uniform(-0.6, 0.6))
        x2 = int(x1 + length * np.cos(angle))
        y2 = int(y1 + length * np.sin(angle))
        draw.line([(x1, y1), (x2, y2)], fill=(25, 25, 25), width=3)
        draw.line([(x1 + 1, y1 + 1), (x2 + 1, y2 + 1)], fill=(230, 230, 230), width=1)
        min_x, max_x = min(x1, x2) - 4, max(x1, x2) + 4
        min_y, max_y = min(y1, y2) - 4, max(y1, y2) + 4
        return img, [float(min_x), float(min_y), float(max_x - min_x), float(max_y - min_y)]

    if defect_type == "dent":
        cx = int(rng.randint(260, 380))
        cy = int(rng.randint(240, 380))
        radius = int(rng.randint(25, 45))
        for r in range(radius, 0, -2):
            alpha = int(140 - (radius - r) * 1.5)
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(alpha, alpha + 5, alpha + 10))
        draw.arc([cx - radius, cy - radius, cx + radius, cy + radius], start=210, end=330, fill=(225, 230, 235), width=2)
        return img, [float(cx - radius), float(cy - radius), float(radius * 2), float(radius * 2)]

    if defect_type == "paint_defect":
        cx = int(rng.randint(240, 400))
        cy = int(rng.randint(240, 380))
        box_w = int(rng.randint(40, 70))
        box_h = int(rng.randint(40, 70))
        for _ in range(35):
            sx = cx + int(rng.randint(-box_w // 2, box_w // 2))
            sy = cy + int(rng.randint(-box_h // 2, box_h // 2))
            c = int(rng.randint(30, 80))
            draw.point((sx, sy), fill=(c, c, c))
            draw.point((sx + 1, sy), fill=(c + 20, c + 20, c + 20))
        return img, [float(cx - box_w // 2), float(cy - box_h // 2), float(box_w), float(box_h)]

    if defect_type == "paint_misalignment":
        x_start = int(rng.randint(200, 300))
        y_start = int(rng.randint(260, 360))
        w = int(rng.randint(80, 140))
        h = int(rng.randint(20, 40))
        draw.rectangle([x_start, y_start, x_start + w, y_start + h], fill=(90, 95, 100), outline=(60, 65, 70))
        return img, [float(x_start), float(y_start), float(w), float(h)]

    return img, None


def generate_dataset(
    output_dir: str = "data/raw",
    annotations_dir: str = "annotations",
    parts_per_class: int = 30,
    seed: int = 42,
) -> dict:
    """
    Generate multi-view seed dataset (parts_per_class * 5 classes * 3 views)
    and write unified split manifests (train.json, val.json, test.json).
    """
    raw_path = Path(output_dir)
    raw_path.mkdir(parents=True, exist_ok=True)
    ann_path = Path(annotations_dir)
    ann_path.mkdir(parents=True, exist_ok=True)

    samples: List[UnifiedSample] = []
    img_id = 1
    part_counter = 1

    for cls_name in CANONICAL_CLASSES:
        for _ in range(parts_per_class):
            part_id = f"part_{part_counter:04d}"
            for view in CAMERA_VIEWS:
                filename = f"{part_id}_cam_{view}.png"
                file_path = raw_path / filename

                img = generate_mudguard_base(640, 640, view=view)
                item_seed = (seed + part_counter * 31 + CAMERA_VIEWS.index(view)) & 0x7FFFFFFF
                img, bbox = add_defect(img, cls_name, seed=item_seed)
                img.save(file_path, "PNG")

                annotations: List[BBoxAnnotation] = []
                if cls_name != "good" and bbox is not None:
                    annotations.append(
                        BBoxAnnotation(
                            category=cls_name,
                            bbox=bbox,
                            area=float(bbox[2] * bbox[3]),
                            iscrowd=0,
                        )
                    )

                samples.append(
                    UnifiedSample(
                        image_id=img_id,
                        file_name=filename,
                        part_id=part_id,
                        view=view,
                        label=cls_name,
                        width=640,
                        height=640,
                        annotations=annotations,
                    )
                )
                img_id += 1
            part_counter += 1

    splits = ManifestBuilder.group_stratified_split(
        samples, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=seed
    )

    with open(ann_path / "dataset_info.json", "w", encoding="utf-8") as info_file:
        json.dump({
            "dataset_origin": "synthetic_seed",
            "generator": "scripts/generate_seed_dataset.py",
            "seed": seed,
            "parts_per_class": parts_per_class,
            "production_validation_eligible": False,
        }, info_file, indent=2)

    counts = {}
    for split_name, split_samples in splits.items():
        manifest = UnifiedSplitManifest(split=split_name, samples=split_samples)
        out_file = ann_path / f"{split_name}.json"
        ManifestBuilder.save_unified_manifest(manifest, out_file)
        counts[split_name] = len(split_samples)
        print(f"Saved {split_name} manifest to {out_file} ({len(split_samples)} images)")

    total = sum(counts.values())
    print(f"Successfully generated {total} multi-view images ({part_counter - 1} parts) in '{raw_path}'.")
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate multi-view mudguard seed dataset")
    parser.add_argument("--output-dir", type=str, default="data/raw")
    parser.add_argument("--annotations-dir", type=str, default="annotations")
    parser.add_argument("--parts-per-class", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate_dataset(
        output_dir=args.output_dir,
        annotations_dir=args.annotations_dir,
        parts_per_class=args.parts_per_class,
        seed=args.seed,
    )
