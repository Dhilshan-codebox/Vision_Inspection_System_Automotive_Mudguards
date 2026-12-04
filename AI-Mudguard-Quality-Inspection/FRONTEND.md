# Frontend — AI Mudguard Quality Inspection Console

A production-ready **React + Vite + Tailwind CSS** web UI for the
`AI-Mudguard-Quality-Inspection` backend.  The design follows a strict
"Clean Industrial Minimalism" aesthetic — high-contrast, daylight-friendly,
and optimised for factory-floor keyboard/mouse workflows.

---

## Quick Start

```powershell
# From the repo root
cd frontend

# 1. Install dependencies
npm install

# 2. Start the development server (http://localhost:5173)
npm run dev

# 3. Production build (output → frontend/dist/)
npm run build
npm run preview    # preview the production bundle locally
```

The UI can show seeded sample records without the backend. Those records are
simulated and are labeled as such in the console. Live inspections require a
ready backend and a promoted factory checkpoint.

---

## Connecting to the FastAPI Backend

The frontend calls the Python `InspectionPipeline` via a FastAPI REST server
(`src/api/server.py`).

### 1 — Install API extras

```powershell
# From the repo root (Python environment)
pip install -e ".[api]"
# installs fastapi, uvicorn[standard], python-multipart
```

### 2 — Start the API server

```powershell
uvicorn src.api.server:app --host 0.0.0.0 --port 8000 --reload
```

The interactive API docs are available at:
- Swagger UI → http://localhost:8000/api/docs
- ReDoc      → http://localhost:8000/api/redoc

### 3 — Point the frontend at the backend

```powershell
# frontend/.env
VITE_API_BASE_URL=http://localhost:8000/api/v1
```

Then restart the dev server (`npm run dev`).

> **Note:** When the backend is unavailable, live inspections fail visibly and
> the console remains in an unready state. Sandbox simulation must be enabled
> explicitly; simulated results are never presented as factory predictions.

---

## REST API Reference

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/api/v1/health` | Liveness probe |
| `GET` | `/api/v1/models` | List available model variants |
| `POST` | `/api/v1/inspect` | Single-camera inspection |
| `POST` | `/api/v1/inspect/batch` | **Recommended** — 3-camera fused inspection |

### `POST /api/v1/inspect/batch` — Multi-View Fused Inspection

**FormData fields:**

| Field | Type | Description |
|-------|------|-------------|
| `file_side` | `File` | Side-camera image (JPEG/PNG) |
| `file_front` | `File` | Front-camera image |
| `file_top` | `File` | Top-camera image |
| `part_id` | `string` | e.g. `PART-0014` |
| `model_id` | `string` | `efficientnet_b0_baseline` or `multi_perspective_v2` |

**Response (JSON):**

```json
{
  "part_id": "PART-0014",
  "timestamp": "2025-01-15T10:23:45.123Z",
  "decision": "FAIL",
  "fused_label": "dent",
  "confidence": 0.912,
  "severity": "high",
  "latency_ms": 48.3,
  "has_contradiction": false,
  "agreement_score": 1.0,
  "views": {
    "side":  { "label": "dent",  "confidence": 0.941, "bbox": [245, 230, 365, 318], "file_name": "...", "latency_ms": 15.2 },
    "front": { "label": "dent",  "confidence": 0.898, "bbox": [261, 245, 350, 309], "file_name": "...", "latency_ms": 16.9 },
    "top":   { "label": "dent",  "confidence": 0.897, "bbox": [240, 220, 360, 322], "file_name": "...", "latency_ms": 16.2 }
  },
  "review_status": "PENDING",
  "flagged_for_al": false
}
```

**Canonical defect classes** (all `snake_case`):

| Class | Decision | Severity |
|-------|----------|----------|
| `good` | PASS | none |
| `scratch` | FAIL | low |
| `paint_misalignment` | FAIL | low |
| `paint_defect` | FAIL | medium |
| `dent` | FAIL | high |

---

## UI Feature Overview

### Tab 1 — Inspection Station *(default)*

| Feature | Details |
|---------|---------|
| **3-Camera Grid** | `cam_side`, `cam_front`, `cam_top` displayed side-by-side per `part_id` |
| **Bounding Box Overlay** | SVG overlay with corner ticks, label tags, colour-coded by verdict |
| **View Mode** | Toggle between *All 3 Views* and single-camera focus |
| **Simulate Next Part** | Pushes a new deterministic part from the line |
| **Upload 3-View Part** | Drop 3 local images → runs live inspection (or offline fallback) |
| **Verdict Panel** | Fused badge (PASS/REVIEW/REJECT), confidence %, severity, cross-view breakdown, operator controls |

### Tab 2 — Audit Log

Sortable, searchable table of all inspected parts with filter pills:
**All · Passed · Defective · Flagged**.  Click any row to load it back
into the Inspection Station.

### Tab 3 — Active Learning Queue

Triage list of low-confidence / contradicted / operator-flagged parts.
Confirm labels, mark as *Ready for Retraining*, and export a
`train_relabel_manifest.json` that matches the backend's
`UnifiedSplitManifest` schema (`annotations/train.json`).

---

## Design Tokens

| Token | Value | Usage |
|-------|-------|-------|
| Canvas | `#F8FAFC` | App background |
| Card | `#FFFFFF` / `1px solid #E2E8F0` | Elevated panels |
| Text Primary | `#0F172A` | Labels, headings |
| Text Secondary | `#64748B` | Metadata, captions |
| Pass (good) | `#10B981` | Emerald — PASS badges, bbox |
| Defect | `#E11D48` | Rose — REJECT badges, defect bbox |
| Review | `#F59E0B` | Amber — REVIEW badges, contradiction warnings |
| Font UI | Inter | Navigation, labels |
| Font Data | JetBrains Mono | `part_id`, confidence %, latency ms, bbox coords |

---

## Folder Structure

```text
frontend/
├── index.html                       HTML shell (loads Inter + JetBrains Mono fonts)
├── package.json                     Vite 5 · React 18 · Tailwind 3 · Lucide React
├── vite.config.js
├── tailwind.config.js
├── postcss.config.js
├── .env.example                     → copy to .env, set VITE_API_BASE_URL
└── src/
    ├── api/
    │   └── inspectionClient.js      REST client + automatic mock fallback
    ├── components/
    │   ├── HeaderBar.jsx            56px top bar: brand, tabs, latency pill, model selector
    │   ├── MultiViewStage.jsx       3-camera grid + toolbar + upload panel
    │   ├── BoundingBoxCanvas.jsx    SVG defect box overlay
    │   ├── VerdictPanel.jsx         Fused verdict, severity, cross-view, operator controls
    │   ├── InspectionTable.jsx      Audit log table with search + filter
    │   └── ActiveLearningQueue.jsx  Triage workspace + manifest export
    ├── data/
    │   └── mockParts.js             6 seed parts (all 5 classes) + SVG renderer
    ├── App.jsx                      Root state management + layout
    └── main.jsx                     ReactDOM entrypoint
```
