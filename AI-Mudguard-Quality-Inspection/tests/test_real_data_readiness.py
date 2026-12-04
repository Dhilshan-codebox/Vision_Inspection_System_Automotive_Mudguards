import pytest
from PIL import Image

from src.cli.ingest_real_data import (
    IngestionError,
    assert_no_part_leakage,
    split_by_part,
    validate_and_build_samples,
)
from src.data.contracts import UnifiedSample
from src.training.trainer import MudguardTrainer


def _sample(part_id="P-001", label="good"):
    return UnifiedSample(
        image_id=1,
        file_name="frame.png",
        part_id=part_id,
        view="side",
        label=label,
        width=640,
        height=480,
    )


def test_ingestion_blocks_split_when_classes_are_missing(tmp_path):
    Image.new("RGB", (640, 480), "gray").save(tmp_path / "good.png")
    rows = [{
        "path": "good.png",
        "part_id": "P-001",
        "view": "side",
        "label": "good",
        "metadata": {"is_synthetic": False},
    }]
    samples, _, _ = validate_and_build_samples(tmp_path, rows, min_parts_per_class=0)
    with pytest.raises(IngestionError, match="needs at least 3 parts"):
        split_by_part(samples)


def test_ingestion_rejects_missing_or_synthetic_provenance(tmp_path):
    Image.new("RGB", (640, 480), "gray").save(tmp_path / "frame.png")
    base = {"path": "frame.png", "part_id": "P-001", "view": "side", "label": "good"}
    for metadata in ({}, {"is_synthetic": True}):
        row = {**base, "metadata": metadata}
        with pytest.raises(IngestionError, match="metadata.is_synthetic"):
            validate_and_build_samples(tmp_path, [row], min_parts_per_class=0)


def test_split_audit_rejects_cross_split_part_leakage():
    sample = _sample()
    with pytest.raises(IngestionError, match="part_id leakage"):
        assert_no_part_leakage({"train": [sample], "val": [sample], "test": []})


def test_synthetic_training_data_cannot_export_production_checkpoint(tmp_path):
    trainer = object.__new__(MudguardTrainer)
    trainer.output_dir = tmp_path
    trainer.classes = ["good", "dent", "paint_defect", "paint_misalignment", "scratch"]
    path = trainer._export_checkpoint({"dataset_source": "synthetic", "promoted": False}, allow_dev_checkpoint=False)
    assert path is None
    assert not (tmp_path / "mudguard_efficientnet_best.pt").exists()


def test_synthetic_training_is_refused_without_explicit_development_flag():
    trainer = object.__new__(MudguardTrainer)
    trainer.dataset_source = "synthetic"
    trainer.prepare_dataset_splits = lambda: ([object()], [object()])
    with pytest.raises(RuntimeError, match="--allow-dev-checkpoint"):
        trainer.train()


def test_api_rejects_unpromoted_checkpoint_with_http_503(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from fastapi.testclient import TestClient
    from src.api import server
    import src.core.config

    checkpoint_path = tmp_path / "unpromoted.pt"
    torch.save({"dataset_source": "synthetic", "promoted": False}, checkpoint_path)
    monkeypatch.setattr(src.core.config, "load_pipeline_config", lambda *_: {"backbone": {"checkpoint_path": str(checkpoint_path)}})
    monkeypatch.setattr(server, "ENABLE_MOCK_MODE", False)
    monkeypatch.setattr(server, "_pipeline", None)
    client = TestClient(server.app)
    response = client.post(
        "/api/v1/inspect/batch",
        files={
            "file_side": ("side.png", b"unused", "image/png"),
            "file_front": ("front.png", b"unused", "image/png"),
            "file_top": ("top.png", b"unused", "image/png"),
        },
        data={"part_id": "P-001"},
    )
    assert response.status_code == 503
    assert response.json()["error"] == "UNPROMOTED_OR_SYNTHETIC_MODEL"
