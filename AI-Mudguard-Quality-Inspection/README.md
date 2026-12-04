# AI Mudguard Quality Inspection

## Project Title
AI Quality Intelligence & Closed-Loop Vision Inspection System for Automotive Mudguards

## Project Objective
Develop a real‑time, production‑grade computer‑vision system that automatically detects, classifies, and localizes manufacturing defects in automotive mudguards, providing confidence scores, severity assessments, and actionable quality decisions.

## Known Defect Classes
- Scratch
- Dent
- Paint Defect
- Paint Misalignment

## Current Dataset Status
- **Total images**: 450 synthetic seed images across 150 parts and three views per part.
- **Splits**: 315 train, 60 validation, and 75 test images, grouped by part.
- These are generated polygon mudguards and scripted defect patterns, not verified factory images. Their metrics are development-only.
- Dataset provenance is recorded in `annotations/dataset_info.json`.

## Planned System Capabilities
- Defect detection & classification
- Defect localization
- Confidence scoring & false‑positive/negative analysis
- Severity assessment & PASS/REVIEW/FAIL decisions
- Unknown defect / anomaly detection
- Human‑in‑the‑loop feedback loop
- Quality analytics & batch traceability
- Predictive quality analysis
- Real‑time, low‑latency inference (edge‑ready)
- Multi‑camera & PLC integration (future)

## High‑Level Architecture
```mermaid
flowchart TD
    A[Industrial Camera / Image Input]
    B[Preprocessing]
    C[AI Vision Engine]
    D[Quality Decision Engine]
    E[PASS]
    F[REVIEW]
    G[FAIL]
    H[Anomaly Detection]
    I[Quality Analytics]
    J[Predictive Quality]
    A --> B
    B --> C
    C --> D
    C --> H
    D --> E
    D --> F
    D --> G
    D --> I
    H --> F
    I --> J
```

## Folder Structure Explanation
- **data/** – Raw, processed, and split datasets plus sample images.
- **annotations/** – Annotation files for each data split.
- **configs/** – YAML configuration files (dataset, model, inference).
- **src/** – Core Python package containing modules for data handling, preprocessing, training, evaluation, inference, anomaly detection, quality decision, predictive analytics, and utilities.
- **models/** – Checkpoints, exported models, and best‑performing weights.
- **notebooks/** – Exploratory Jupyter notebooks.
- **dashboard/** – Front‑end visualization and analytics (future Streamlit/React).
- **api/** – FastAPI backend (future).
- **tests/** – Unit and integration tests.
- **outputs/** – Model predictions, metrics, visualizations, and reports.
- **logs/** – Application and training logs.
- **docs/** – Architecture, dataset, model, and deployment documentation.
- **scripts/** – Helper scripts for data download, preprocessing, etc.
- **run.py** – Entry point for training/inference pipelines.
- **requirements.txt / requirements-dev.txt** – Dependency lists.
- **pyproject.toml** – Build configuration.

## Development Phases
1. **Dataset Audit & Annotation** – Verify task type, create proper annotation format.
2. **Data Management & Preprocessing** – Build dataset loaders, augmentations.
3. **Model Selection & Training** – Experiment with YOYO‑compatible detectors.
4. **Evaluation & Metrics** – Implement comprehensive metrics and confusion analysis.
5. **Inference Engine** – Real‑time image/video pipelines.
6. **Anomaly Detection & Quality Decision** – Rule‑based and ML‑based severity scoring.
7. **Analytics & Predictive Quality** – Historical analysis and forecasting.
8. **API & Dashboard** – Deploy FastAPI service and UI.
9. **Edge Deployment** – Optimize for ONNX/TensorRT and integrate with PLC.

## Current Status
- React inspection console and FastAPI service are implemented.
- The browser supports manual three-view capture and experimental continuous line triggering with a camera-delta baseline.
- No production-ready mudguard checkpoint exists. The API stays unready until a promoted checkpoint trained on verified factory data is supplied.
- The CardDD model is an optional auxiliary localizer; native mudguard inference owns the five-class decision.

## Important Limitations
- **The checked-in images are synthetic** and cannot establish production accuracy or confidence calibration.
- **No verified real-factory checkpoint is available.** Live API inference therefore returns `503 MODEL_UNAVAILABLE`.
- **Continuous trigger detection uses a visual baseline and configurable threshold.** It needs station-specific validation and is not a PLC or safety-rated interlock.
- **The CardDD localizer is not validated on mudguards** and does not cover `paint_misalignment`.

> **Note**: *Treat the console as a development prototype until representative factory validation and deployment checks pass.*

## API service and Docker

The production container runs the FastAPI service. It requires a promoted native five-class mudguard checkpoint at `models/checkpoints/mudguard_efficientnet_best.pt`; the API reports `503 MODEL_UNAVAILABLE` when the checkpoint is missing and `503 UNPROMOTED_OR_SYNTHETIC_MODEL` when its provenance or promotion metrics are invalid. It does not substitute mock inspection results. Configure browser origins with the comma-separated `CORS_ALLOWED_ORIGINS` environment variable. Explicit API simulation is available only with `ENABLE_MOCK_MODE=true`.

Build and run from the repository root after creating the checkpoint:

```powershell
docker build -t mudguard-inspection-api .
docker run --rm -p 8000:8000 -e CORS_ALLOWED_ORIGINS=http://localhost:5173 mudguard-inspection-api
```

The image installs the `prod` dependency set and starts `uvicorn src.api.server:app`. Its health check calls `/health` and stays unhealthy until the model is ready.

For local development, install dependencies with `python -m pip install -e ".[api,vision]"` and run `python -m uvicorn src.api.server:app --host 127.0.0.1 --port 8000`.

## Real factory data ingestion and promotion

Place captures under `data/real_raw` and provide `manifest.json` (an `images` array) or `manifest.csv`. Each row must include `path`, `part_id`, `view` (`side`, `front`, or `top`), `label` (the five canonical classes), and `metadata.is_synthetic: false`. The CLI verifies image integrity and minimum 640×480 resolution, prints class/view counts, requires 20 physical parts per class by default, and writes group-stratified manifests to `annotations/{train,val,test}.json`. All views from one part stay in one split.

```powershell
mudguard-ingest --input-dir data/real_raw --min-parts-per-class 20
mudguard-train --config configs/pipeline.yaml --data-dir . --epochs 25 --batch-size 8
```

Training writes the production checkpoint only when each class reaches validation F1 ≥ 0.75, temperature scaling completes with ECE ≤ 0.10, and an untouched test split covering all classes is reported. Checkpoints embed `dataset_source=factory_real`, `promoted=true`, per-class F1, and ECE. `--allow-dev-checkpoint` writes only `mudguard_efficientnet_dev.pt`; the API refuses it. The provenance field is an auditable declaration from the supplied manifest, so the source dataset still needs genuine factory image and annotation governance.
