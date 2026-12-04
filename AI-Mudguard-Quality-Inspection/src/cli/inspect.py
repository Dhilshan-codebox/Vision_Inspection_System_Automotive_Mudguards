#!/usr/bin/env python3
"""
CLI Entry Point: Run Mudguard AI Multi-Perspective Quality Inspection.
Usage:
    mudguard-inspect --image path/to/mudguard.png --view side --part-id part_0001
    mudguard-inspect --mock-good
"""

import argparse
import json
import os
import sys
import numpy as np
from PIL import Image

from src.pipeline.inspection_pipeline import InspectionPipeline


def create_synthetic_image(defect_type: str = "good") -> np.ndarray:
    """Create a synthetic test mudguard image for CLI demonstration."""
    h, w = 640, 640
    img = np.full((h, w, 3), 120, dtype=np.uint8)
    img[::8, ::8, :] = 130

    if defect_type == "scratch":
        img[300:306, 150:500, :] = [20, 20, 20]
        img[320:324, 180:420, :] = [25, 25, 25]
    elif defect_type == "dent":
        y, x = np.ogrid[:640, :640]
        mask = (x - 320) ** 2 + (y - 320) ** 2 <= 90 ** 2
        img[mask] = (img[mask] * 0.45).astype(np.uint8)
    return img


def main():
    parser = argparse.ArgumentParser(description="Mudguard AI Quality Intelligence - Inspection CLI")
    parser.add_argument("--image", type=str, default=None, help="Path to input RGB image file")
    parser.add_argument("--depth", type=str, default=None, help="Optional path to 3D depth map (.npy)")
    parser.add_argument("--view", type=str, default="side", help="Camera / Viewpoint identifier (side, front, top)")
    parser.add_argument("--part-id", type=str, default="part_0001", help="Physical mudguard part identifier")
    parser.add_argument("--config", type=str, default="configs/baseline_rgb.yaml", help="Path to pipeline YAML config")
    parser.add_argument("--output", type=str, default=None, help="Optional path to save JSON inspection report")
    parser.add_argument("--mock-good", action="store_true", help="Run with synthetic clean normal mudguard image")
    parser.add_argument("--mock-scratch", action="store_true", help="Run with synthetic scratched mudguard image")
    parser.add_argument("--mock-dent", action="store_true", help="Run with synthetic dented mudguard image")

    args = parser.parse_args()

    config_path = args.config if os.path.exists(args.config) else "configs/pipeline.yaml"
    pipeline = InspectionPipeline.from_config_file(config_path) if os.path.exists(config_path) else InspectionPipeline()

    if args.mock_scratch:
        image_np = create_synthetic_image("scratch")
        image_path = "mock://synthetic_scratch.png"
    elif args.mock_dent:
        image_np = create_synthetic_image("dent")
        image_path = "mock://synthetic_dent.png"
    elif args.mock_good or args.image is None:
        image_np = create_synthetic_image("good")
        image_path = "mock://synthetic_clean.png"
    else:
        if not os.path.exists(args.image):
            print(f"Error: Image file not found: {args.image}", file=sys.stderr)
            sys.exit(1)
        image_np = np.array(Image.open(args.image).convert("RGB"))
        image_path = args.image

    depth_np = np.load(args.depth) if args.depth and os.path.exists(args.depth) else None

    metadata = {
        "view_id": args.view,
        "part_id": args.part_id,
        "file_path": image_path,
    }
    result = pipeline.inspect_image(image=image_np, depth_map=depth_np, metadata=metadata)

    print("=" * 65)
    print("       MUDGUARD AI QUALITY INTELLIGENCE - INSPECTION REPORT")
    print("=" * 65)
    print(f"Inspection ID  : {result.inspection_id}")
    print(f"Part / View    : {args.part_id} / {args.view}")
    print(f"Decision       : {result.decision.value}")
    if result.prediction:
        print(f"Predicted Class: {result.prediction.label} (Confidence: {result.prediction.confidence:.2%})")
    print("=" * 65)

    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(result.model_dump(), f, indent=2, default=str)
        print(f"Saved full JSON inspection report to: {args.output}")
    return result


if __name__ == "__main__":
    main()

