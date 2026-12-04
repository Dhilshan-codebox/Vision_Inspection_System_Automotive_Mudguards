# Mudguard model and auxiliary CardDD localizer

## Model provenance and role

`Danishali273/Car-Damage-Type-Segmentation` is an auxiliary exterior car-damage segmentation model. It is **not** `benallaldev/carddd`. Its six reported classes are `crack`, `dent`, `glass_shatter`, `lamp_broken`, `scratch`, and `tire_flat`. This project uses it only to offer a bounding-box hint when its dent or scratch output matches the native mudguard model's class decision. It cannot detect `paint_misalignment`; its crack-to-`paint_defect` mapping is approximate and must not decide the mudguard class.

The primary inspection decision comes from the project's native five-class model: `good`, `dent`, `paint_defect`, `paint_misalignment`, and `scratch`. The native checkpoint is configured as `models/checkpoints/mudguard_efficientnet_best.pt`. Startup and health checks fail closed when this checkpoint is missing or cannot load. The current checkout does not contain that checkpoint, so live inspection is unready until genuine training produces it.

## Training and calibration

Train with a labeled and group-separated mudguard dataset:

```powershell
python -m src.cli.train --config configs/pipeline.yaml --data-dir data/raw --epochs 25 --output-dir models/checkpoints
```

Training uses class-weighted loss, balanced sampling, validation macro-F1 early stopping, and fits a scalar temperature on validation logits. `training_summary.json` is written only after real training and reports per-class metrics and expected calibration error (ECE). The existing legacy summary reported one epoch and macro F1 `0.0667`; it is invalidated and is not presented as evidence of a trained checkpoint. No current mudguard validation metrics or calibrated checkpoint are available in this checkout.

The latest development run used the generated 60-image validation split for nine epochs. It reported macro F1 **1.000**, per-class F1 **1.000** for all five classes, fitted temperature **0.05**, and ECE **0.0418**. The split consists of synthetic rendered mudguards and scripted defects, so these scores measure only separation of the generated patterns. The summary is tagged `development_only`, and no checkpoint was exported. There are no factory validation metrics yet.

Production readiness requires a separate, representative, human-labeled validation set from all three deployed camera views, a held-out test set, nonzero per-class recall/F1, calibrated confidence evaluation, and review of false-accept and false-reject rates. The API rejects checkpoints whose metadata does not identify a verified `real_factory` dataset.

## Install and run

Install dependencies and start the API after the checkpoint exists:

```powershell
python -m pip install -e ".[api,vision]"
python -m uvicorn src.api.server:app --host 127.0.0.1 --port 8000
```

To opt into deliberately simulated API responses for development, set `ENABLE_MOCK_MODE=true`. Mock responses are tagged `runtime_mode=explicit_mock` and `is_simulated=true`. The browser's Demo Sandbox Mode is a separate explicit switch and is off by default.

## Production readiness checklist

- [ ] Real `mudguard_efficientnet_best.pt` exists and passes strict loading.
- [ ] Validation and test data are real, representative, labeled, and split by physical part.
- [ ] Five-class per-class precision/recall/F1, confusion matrix, false-accept/reject rates, and ECE are reviewed.
- [ ] Temperature calibration is fitted on validation only and recorded in the checkpoint.
- [ ] All three camera views, station lighting, tolerances, latency, and out-of-distribution cases are verified.
- [ ] CORS origins and deployment security settings are configured for the actual deployment.
- [ ] Ultralytics licensing is reviewed for the intended use and distribution model.
