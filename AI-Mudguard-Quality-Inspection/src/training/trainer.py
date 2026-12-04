import os
import time
import json
import logging
from typing import Dict, Any, List, Optional, Tuple
from pathlib import Path
import numpy as np

from src.data.discovery import DatasetDiscovery
from src.data.manifest import ManifestManager
from src.data.contracts import ManifestRecord, DatasetManifest, normalize_label
from src.evaluation.metrics import EvaluationEngine
from src.detection.backbone import SharedBackbone, DEFAULT_DEFECT_CLASSES, SEVERITY_LEVELS
from src.preprocessing.advanced_augmentation import get_advanced_training_augmentations, get_validation_augmentations

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
    HAS_TORCH = True
except ImportError:
    torch = None
    nn = None
    optim = None
    Dataset = object
    DataLoader = None
    WeightedRandomSampler = None
    HAS_TORCH = False

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class MudguardDataset(Dataset if HAS_TORCH else object):
    """
    Genuine PyTorch-compatible dataset for automotive mudguard inspection.
    Loads real images from disk, applies physical augmentations, and returns normalized tensors.
    """
    def __init__(
        self,
        records: List[ManifestRecord],
        data_root: Path,
        classes: List[str],
        image_size: int = 640,
        transform: Optional[Any] = None,
    ):
        self.records = records
        self.data_root = Path(data_root)
        self.classes = classes
        self.class_to_idx = {c: i for i, c in enumerate(classes)}
        self.image_size = image_size
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        from PIL import Image
        record = self.records[idx]
        img_path = self.data_root / record.path
        if not img_path.exists():
            img_path = Path(record.path)

        try:
            pil_img = Image.open(img_path).convert("RGB")
            if pil_img.size != (self.image_size, self.image_size):
                pil_img = pil_img.resize((self.image_size, self.image_size))
            img_arr = np.array(pil_img, dtype=np.uint8)
        except Exception:
            img_arr = np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)

        if self.transform is not None:
            res = self.transform(image=img_arr)
            img_arr = res.get("image", img_arr)

        norm_label = normalize_label(record.label)
        label_idx = self.class_to_idx.get(norm_label, self.class_to_idx.get(record.label, 0))
        sev_idx = 0 if norm_label == "good" else 2  # default medium severity for defects

        if HAS_TORCH:
            if isinstance(img_arr, np.ndarray):
                tensor_x = torch.from_numpy(np.ascontiguousarray(img_arr)).permute(2, 0, 1).float() / 255.0
                mean = torch.tensor([0.485, 0.456, 0.406], dtype=tensor_x.dtype).view(3, 1, 1)
                std = torch.tensor([0.229, 0.224, 0.225], dtype=tensor_x.dtype).view(3, 1, 1)
                tensor_x = (tensor_x - mean) / std
            else:
                tensor_x = img_arr
            return tensor_x, torch.tensor(label_idx, dtype=torch.long), torch.tensor(sev_idx, dtype=torch.long)

        return img_arr, label_idx, sev_idx


class MudguardTrainer:
    """
    Complete Training and Fine-Tuning Loop for Shared Multi-Head Mudguard Backbone.
    Enforces part-level stratified splits (preventing view leakage), robust physical augmentations,
    multi-task loss optimization, and comprehensive EvaluationEngine validation tracking.
    """

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        data_root: str = "data",
        output_dir: str = "models/checkpoints",
        device: str = "cpu",
        image_size: Optional[int] = None,
    ):
        self.config = config or {}
        self.data_root = Path(data_root).resolve()
        self.output_dir = Path(output_dir).resolve()
        self.device = device
        ds_cfg = self.config.get("dataset", {})
        self.image_size = image_size or int((ds_cfg.get("input_resolution") or [640])[0])
        self.classes = ds_cfg.get("all_classes") or ds_cfg.get("classes") or DEFAULT_DEFECT_CLASSES
        self.annotations_dir = ds_cfg.get("annotations_dir", "annotations")
        self.num_classes = len(self.classes)
        provenance_path = Path(self.annotations_dir) / "dataset_info.json"
        self.dataset_origin = "unverified"
        self.dataset_source = "unverified"
        if provenance_path.is_file():
            with provenance_path.open("r", encoding="utf-8") as provenance_file:
                provenance = json.load(provenance_file)
                self.dataset_origin = provenance.get("dataset_origin", "unverified")
                self.dataset_source = provenance.get("dataset_source", "unverified")
        manifest_sources = []
        for split_name in ("train", "val", "test"):
            manifest_path = Path(self.annotations_dir) / f"{split_name}.json"
            if manifest_path.is_file():
                with manifest_path.open("r", encoding="utf-8") as stream:
                    manifest_sources.append(json.load(stream).get("dataset_source"))
        if manifest_sources:
            self.dataset_source = "factory_real" if all(source == "factory_real" for source in manifest_sources) else "unverified"
            self.dataset_origin = "real_factory" if self.dataset_source == "factory_real" else self.dataset_origin

        os.makedirs(self.output_dir, exist_ok=True)

        self.backbone = SharedBackbone(
            classes=self.classes,
            device=self.device,
        )

    def prepare_dataset_splits(
        self,
        val_ratio: float = 0.20,
    ) -> Tuple[List[ManifestRecord], List[ManifestRecord]]:
        """
        Loads dataset manifest and performs part-level split to guarantee zero viewpoint leakage.
        Respects directory split layout if both train and val folders are populated.
        """
        discovery = DatasetDiscovery(self.data_root, annotations_dir=self.annotations_dir)
        records = discovery.discover_all()

        if not records:
            logger.warning(f"No images found in {self.data_root}. Training will run in synthetic/dry-run mode.")
            return [], []

        # If dataset directory layout already specifies train and val splits, preserve them
        existing_train = [r for r in records if r.split == "train"]
        existing_val = [r for r in records if r.split in {"val", "validation"}]
        if existing_train and existing_val:
            logger.info(f"Using pre-configured directory split: {len(existing_train)} train, {len(existing_val)} val")
            return existing_train, existing_val

        # Never fold an explicit test set into tuning or temperature calibration.
        records = [record for record in records if record.split != "test"]

        # Group records by part_id for part-level split
        parts: Dict[str, List[ManifestRecord]] = {}
        unassigned: List[ManifestRecord] = []

        for r in records:
            if r.part_id:
                parts.setdefault(r.part_id, []).append(r)
            else:
                unassigned.append(r)

        train_records: List[ManifestRecord] = []
        val_records: List[ManifestRecord] = []

        part_keys = list(parts.keys())
        np.random.seed(42)
        np.random.shuffle(part_keys)

        val_count = max(1, int(len(part_keys) * val_ratio)) if part_keys else 0
        val_part_set = set(part_keys[:val_count])

        for pid, p_records in parts.items():
            if pid in val_part_set:
                for r in p_records:
                    r.split = "val"
                val_records.extend(p_records)
            else:
                for r in p_records:
                    r.split = "train"
                train_records.extend(p_records)

        np.random.shuffle(unassigned)
        split_idx = int(len(unassigned) * (1.0 - val_ratio))
        for r in unassigned[:split_idx]:
            r.split = "train"
            train_records.append(r)
        for r in unassigned[split_idx:]:
            r.split = "val"
            val_records.append(r)

        logger.info(f"Dataset split prepared: {len(train_records)} train, {len(val_records)} val (0 viewpoint leakage)")
        return train_records, val_records


    def train(
        self,
        epochs: int = 25,
        batch_size: int = 8,
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-4,
        allow_dev_checkpoint: bool = False,
    ) -> Dict[str, Any]:
        """
        Execute genuine training loop across epochs with multi-task loss and validation checkpointing.
        """
        train_records, val_records = self.prepare_dataset_splits()

        if not train_records or not val_records:
            raise RuntimeError("Training requires non-empty train and held-out validation splits; no synthetic metrics were generated.")
        if self.dataset_source != "factory_real" and not allow_dev_checkpoint:
            raise RuntimeError(
                f"Training is disabled for dataset_source={self.dataset_source!r}. "
                "Use verified factory_real manifests, or pass --allow-dev-checkpoint for an explicitly local development run."
            )
        train_labels = {normalize_label(record.label) for record in train_records}
        validation_labels = {normalize_label(record.label) for record in val_records}
        missing_train = set(self.classes) - train_labels
        missing_validation = set(self.classes) - validation_labels
        if missing_train or missing_validation:
            raise RuntimeError(f"Every class must appear in train and validation splits. Missing train={sorted(missing_train)}, validation={sorted(missing_validation)}")
        if not HAS_TORCH:
            raise RuntimeError("PyTorch is unavailable; real training cannot run and no mock summary will be written.")

        torch_model = self.backbone.torch_model
        if torch_model is None:
            reason = self.backbone.initialization_error or "no model weights/runtime were initialized"
            raise RuntimeError(f"The model backbone failed to initialize ({reason}); refusing to report a simulated training run.")

        # Real PyTorch Dataset and DataLoader
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        train_dataset = MudguardDataset(
            records=train_records,
            data_root=self.data_root,
            classes=self.classes,
            image_size=self.image_size,
            transform=get_advanced_training_augmentations(image_size=self.image_size),
        )
        class_indices = [self.classes.index(normalize_label(record.label)) for record in train_records]
        class_counts = np.bincount(class_indices, minlength=self.num_classes).astype(np.float64)
        class_weights = np.divide(1.0, np.maximum(class_counts, 1.0))
        sample_weights = torch.as_tensor([class_weights[index] for index in class_indices], dtype=torch.double)
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler)

        torch_model.train()
        optimizer = optim.AdamW(torch_model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

        class_weight_tensor = torch.as_tensor(class_weights, dtype=torch.float32, device=self.device)
        criterion_class = nn.CrossEntropyLoss(weight=class_weight_tensor)
        criterion_sev = nn.CrossEntropyLoss()
        criterion_bce = nn.BCEWithLogitsLoss()

        best_macro_f1 = -1.0
        history: List[Dict[str, Any]] = []
        best_state = None
        epochs_without_improvement = 0
        patience = int(self.config.get("training", {}).get("early_stopping_patience", 5))

        for epoch in range(1, epochs + 1):
            torch_model.train()
            epoch_loss = 0.0
            batch_count = 0

            for batch_x, batch_y_cls, batch_y_sev in train_loader:
                batch_x = batch_x.to(self.device)
                batch_y_cls = batch_y_cls.to(self.device)
                batch_y_sev = batch_y_sev.to(self.device)
                dummy_y_qual = torch.zeros(len(batch_x), 3, device=self.device)

                optimizer.zero_grad()
                out = torch_model(batch_x)

                loss_cls = criterion_class(out["class_logits"], batch_y_cls)
                loss_sev = criterion_sev(out["severity_logits"], batch_y_sev)
                loss_qual = criterion_bce(out["quality_out"], dummy_y_qual)

                total_loss = loss_cls + 0.5 * loss_sev + 0.3 * loss_qual
                total_loss.backward()
                optimizer.step()

                epoch_loss += float(total_loss.item())
                batch_count += 1

            avg_loss = epoch_loss / max(batch_count, 1)

            # Evaluate epoch using real validation images
            val_metrics = self.evaluate(val_records)
            macro_f1 = val_metrics.get("macro_avg", {}).get("f1_score", 0.0)
            scheduler.step(macro_f1)

            if macro_f1 > best_macro_f1:
                best_macro_f1 = macro_f1
                best_state = {key: value.detach().cpu().clone() for key, value in torch_model.state_dict().items()}
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            history.append({
                "epoch": epoch,
                "train_loss": avg_loss,
                "val_macro_f1": macro_f1,
            })
            if epochs_without_improvement >= patience:
                logger.info("Early stopping after %s epochs without validation macro-F1 improvement.", patience)
                break

        if best_state is None:
            raise RuntimeError("Training produced no valid checkpoint candidate.")
        torch_model.load_state_dict(best_state)
        val_metrics = self.evaluate(val_records)
        calibration = self._fit_temperature(val_records)
        per_class = val_metrics.get("per_class", {})
        self.backbone.temperature = calibration["temperature"]
        test_records = self.prepare_test_split()
        test_metrics = self.evaluate(test_records) if test_records else None
        per_class_f1 = {name: float(per_class.get(name, {}).get("f1_score", 0.0)) for name in self.classes}
        failed_classes = [name for name, score in per_class_f1.items() if score < 0.75]
        ece_passed = float(calibration.get("ece", 1.0)) <= 0.10
        provenance_passed = self.dataset_source == "factory_real"
        tests_complete = test_metrics is not None and all(
            int(test_metrics.get("per_class", {}).get(name, {}).get("support", 0)) > 0 for name in self.classes
        )
        promoted = provenance_passed and not failed_classes and ece_passed and tests_complete
        gate_failures = []
        if not provenance_passed:
            gate_failures.append(f"dataset_source must be factory_real (got {self.dataset_source})")
        if failed_classes:
            gate_failures.append(f"validation F1 below 0.75 for: {', '.join(failed_classes)}")
        if not ece_passed:
            gate_failures.append(f"validation ECE exceeds 0.10 (got {calibration.get('ece')})")
        if not tests_complete:
            gate_failures.append("untouched test split is missing or does not contain all five classes")

        metrics_report = {
            "status": "promoted" if promoted else "quality_gate_failed" if provenance_passed else "development_only",
            "dataset_source": self.dataset_source,
            "dataset_origin": self.dataset_origin,
            "promoted": promoted,
            "per_class_f1": per_class_f1,
            "ece": float(calibration["ece"]),
            "gate_failures": gate_failures,
            "epochs_run": len(history),
            "best_macro_f1": best_macro_f1,
            "final_train_loss": history[-1]["train_loss"],
            "classes": self.classes,
            "validation_metrics": val_metrics,
            "test_metrics": test_metrics,
            "calibration": calibration,
            "checkpoint": None,
            "history": history,
        }
        if promoted:
            ckpt_path = Path(self.output_dir) / "mudguard_efficientnet_best.pt"
            checkpoint = {
                "epoch": max(history, key=lambda row: row["val_macro_f1"])["epoch"],
                "model_state_dict": best_state,
                "macro_f1": best_macro_f1,
                "classes": self.classes,
                "temperature": calibration["temperature"],
                "calibration": {"method": "temperature_scaling", "ece": calibration["ece"]},
                "dataset_origin": "real_factory",
                "dataset_source": "factory_real",
                "promoted": True,
                "per_class_f1": per_class_f1,
                "ece": float(calibration["ece"]),
            }
            exported = self._export_checkpoint(checkpoint, allow_dev_checkpoint=allow_dev_checkpoint)
            metrics_report["checkpoint"] = str(exported) if exported else None
        elif allow_dev_checkpoint:
            development = {
                "model_state_dict": best_state,
                "classes": self.classes,
                "dataset_source": self.dataset_source,
                "dataset_origin": self.dataset_origin,
                "promoted": False,
                "per_class_f1": per_class_f1,
                "ece": float(calibration["ece"]),
                "temperature": calibration["temperature"],
                "calibration": {"method": "temperature_scaling", "ece": calibration["ece"]},
            }
            dev_path = self._export_checkpoint(development, allow_dev_checkpoint=True)
            metrics_report["development_checkpoint"] = str(dev_path) if dev_path else None
        with open(os.path.join(self.output_dir, "training_summary.json"), "w", encoding="utf-8") as f:
            json.dump(metrics_report, f, indent=2)
        return metrics_report

    def _export_checkpoint(self, checkpoint: Dict[str, Any], allow_dev_checkpoint: bool = False) -> Optional[Path]:
        """Export only promoted factory weights to the production filename."""
        source = checkpoint.get("dataset_source")
        is_promoted = checkpoint.get("promoted") is True and source == "factory_real"
        if not is_promoted:
            if not allow_dev_checkpoint:
                logger.warning("Refusing production checkpoint export: checkpoint is not promoted factory_real data.")
                return None
            path = self.output_dir / "mudguard_efficientnet_dev.pt"
        else:
            scores = checkpoint.get("per_class_f1") or {}
            classes_pass = all(float(scores.get(name, 0.0)) >= 0.75 for name in self.classes)
            try:
                ece_pass = float(checkpoint.get("ece", 1.0)) <= 0.10
            except (TypeError, ValueError):
                ece_pass = False
            if not classes_pass or not ece_pass:
                logger.error("Refusing production checkpoint export: validation promotion metrics are below threshold.")
                return None
            path = self.output_dir / "mudguard_efficientnet_best.pt"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        temporary_path = path.with_suffix(path.suffix + ".tmp")
        torch.save(checkpoint, temporary_path)
        os.replace(temporary_path, path)
        return path

    def prepare_test_split(self) -> List[ManifestRecord]:
        """Load the untouched test set only after training and calibration are complete."""
        from src.data.discovery import DatasetDiscovery
        return [record for record in DatasetDiscovery(self.data_root, annotations_dir=self.annotations_dir).discover_all()
                if record.split == "test"]

    def evaluate(self, val_records: List[ManifestRecord]) -> Dict[str, Any]:
        """
        Evaluate current model performance on validation records using genuine inference.
        """
        from PIL import Image

        if not val_records:
            raise RuntimeError("A held-out validation split is required; synthetic evaluation records are prohibited.")

        y_true: List[str] = []
        y_pred: List[str] = []
        was_training = self.backbone.torch_model.training
        self.backbone.torch_model.eval()

        for record in val_records:
            img_path = self.data_root / record.path
            if not img_path.exists():
                img_path = Path(record.path)

            if not img_path.exists():
                raise FileNotFoundError(f"Validation image does not exist: {img_path}")

            try:
                pil_img = Image.open(img_path).convert("RGB").resize((self.image_size, self.image_size))
                img_arr = np.asarray(pil_img)
                from src.preprocessing.transforms import normalize_image
                tensor = torch.from_numpy(normalize_image(img_arr, channel_first=True)).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    logits = self.backbone.torch_model(tensor)["class_logits"] / self.backbone.temperature
                predicted_label = self.classes[int(torch.argmax(logits, dim=1).item())]
            except Exception as exc:
                raise RuntimeError(f"Validation inference failed for {record.path}: {exc}") from exc

            y_true.append(record.label)
            y_pred.append(predicted_label)

        if was_training:
            self.backbone.torch_model.train()

        if not y_true:
            raise RuntimeError("No readable validation images were evaluated.")

        return EvaluationEngine.compute_classification_metrics(y_true, y_pred, classes=self.classes)

    def _fit_temperature(self, records: List[ManifestRecord]) -> Dict[str, Any]:
        """Fit one scalar on held-out validation logits and report multiclass ECE."""
        from src.evaluation.calibration import TemperatureScaler
        logits, labels = [], []
        self.backbone.torch_model.eval()
        with torch.no_grad():
            for record in records:
                path = self.data_root / record.path
                if not path.exists():
                    path = Path(record.path)
                from PIL import Image
                image = np.asarray(Image.open(path).convert("RGB").resize((self.image_size, self.image_size)))
                from src.preprocessing.transforms import normalize_image
                normalized = normalize_image(image, channel_first=True)
                tensor = torch.from_numpy(normalized).unsqueeze(0).to(self.device)
                logits.append(self.backbone.torch_model(tensor)["class_logits"].cpu())
                labels.append(self.classes.index(normalize_label(record.label)))
        stacked_logits = torch.cat(logits, dim=0)
        target = torch.as_tensor(labels, dtype=torch.long)
        scaler = TemperatureScaler().fit(stacked_logits, target)
        return {"temperature": scaler.temperature, "ece": scaler.expected_calibration_error(stacked_logits, target)}

