"""
Manifest Builder & Manager for Dataset Serialization and Ingestion.
Supports JSON and CSV manifest save, load, and round-trip verification.
"""

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Union
import numpy as np

from src.data.contracts import (
    DatasetManifest,
    ManifestRecord,
    SeverityLevel,
    UnifiedSample,
    UnifiedSplitManifest,
)


class ManifestBuilder:
    """Utility class for building, saving, and loading dataset manifests."""

    @staticmethod
    def build_manifest(
        records: List[ManifestRecord],
        dataset_name: str = "mudguard_dataset",
        version: str = "1.0.0",
    ) -> DatasetManifest:
        """Constructs a DatasetManifest from a list of ManifestRecord instances."""
        classes = sorted(list({r.label for r in records}))
        return DatasetManifest(
            dataset_name=dataset_name,
            version=version,
            records=records,
            total_images=len(records),
            classes_found=classes,
        )

    @staticmethod
    def save_json(manifest: DatasetManifest, output_path: Union[str, Path]):
        """Serializes manifest to JSON."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(manifest.model_dump_json(indent=2))

    @staticmethod
    def load_json(input_path: Union[str, Path]) -> DatasetManifest:
        """Deserializes manifest from JSON."""
        with open(Path(input_path), "r", encoding="utf-8") as f:
            data = f.read()
        return DatasetManifest.model_validate_json(data)

    @staticmethod
    def save_csv(manifest: DatasetManifest, output_path: Union[str, Path]):
        """Serializes manifest to CSV."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "path", "label", "split", "part_id", "view_id", "severity",
            "image_hash", "width", "height", "channels", "is_valid"
        ]
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in manifest.records:
                row = r.model_dump()
                row["severity"] = r.severity.value if isinstance(r.severity, SeverityLevel) else str(r.severity)
                writer.writerow(row)

    @staticmethod
    def load_csv(input_path: Union[str, Path]) -> DatasetManifest:
        """Deserializes manifest records from CSV."""
        records = []
        with open(Path(input_path), "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                records.append(
                    ManifestRecord(
                        path=row["path"],
                        label=row["label"],
                        split=row.get("split", "train"),
                        part_id=row.get("part_id") or None,
                        view_id=row.get("view_id") or None,
                        severity=SeverityLevel(row["severity"]) if row.get("severity") in SeverityLevel._value2member_map_ else SeverityLevel.NONE,
                        image_hash=row.get("image_hash") or None,
                        width=int(row["width"]) if row.get("width") else None,
                        height=int(row["height"]) if row.get("height") else None,
                        channels=int(row["channels"]) if row.get("channels") else 3,
                        is_valid=row.get("is_valid", "True").lower() == "true",
                    )
                )
        return ManifestBuilder.build_manifest(records)

    @staticmethod
    def save_unified_manifest(manifest: UnifiedSplitManifest, output_path: Union[str, Path]):
        """Serializes a UnifiedSplitManifest to JSON."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(manifest.model_dump_json(indent=2))

    @staticmethod
    def load_unified_manifest(input_path: Union[str, Path]) -> UnifiedSplitManifest:
        """Loads and validates a UnifiedSplitManifest from JSON."""
        with open(Path(input_path), "r", encoding="utf-8") as f:
            return UnifiedSplitManifest.model_validate_json(f.read())

    @staticmethod
    def unified_to_records(manifest: UnifiedSplitManifest) -> List[ManifestRecord]:
        """Converts UnifiedSplitManifest samples into ManifestRecord objects."""
        records: List[ManifestRecord] = []
        for s in manifest.samples:
            records.append(
                ManifestRecord(
                    path=s.file_name,
                    label=s.label,
                    split=manifest.split,
                    part_id=s.part_id,
                    view_id=f"cam_{s.view}",
                    severity=SeverityLevel.NONE if s.label == "good" else SeverityLevel.MEDIUM,
                    width=s.width,
                    height=s.height,
                    is_valid=True,
                )
            )
        return records

    @staticmethod
    def group_stratified_split(
        samples: List[UnifiedSample],
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        seed: int = 42,
    ) -> Dict[str, List[UnifiedSample]]:
        """
        Deterministically split samples into train/val/test grouped strictly by part_id
        and stratified by class label so views of the same physical part never leak across splits.
        """
        rng = np.random.RandomState(seed)
        part_groups: Dict[str, List[UnifiedSample]] = defaultdict(list)
        for s in samples:
            part_groups[s.part_id].append(s)

        class_to_parts: Dict[str, List[str]] = defaultdict(list)
        for part_id, group in part_groups.items():
            # Use primary label of the part (deterministic)
            primary_label = group[0].label
            class_to_parts[primary_label].append(part_id)

        splits: Dict[str, List[UnifiedSample]] = {"train": [], "val": [], "test": []}
        for label in sorted(class_to_parts.keys()):
            parts = sorted(class_to_parts[label])
            rng.shuffle(parts)
            n = len(parts)
            n_train = max(1, int(round(n * train_ratio)))
            n_val = max(1, int(round(n * val_ratio))) if n >= 3 else 0
            if n_train + n_val >= n and n >= 3:
                n_train = max(1, n - 2)
                n_val = 1

            train_parts = parts[:n_train]
            val_parts = parts[n_train : n_train + n_val]
            test_parts = parts[n_train + n_val :]

            for pid in train_parts:
                splits["train"].extend(part_groups[pid])
            for pid in val_parts:
                splits["val"].extend(part_groups[pid])
            for pid in test_parts:
                splits["test"].extend(part_groups[pid])

        return splits


ManifestManager = ManifestBuilder
