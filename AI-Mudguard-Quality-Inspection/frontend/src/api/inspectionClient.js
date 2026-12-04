import { CANONICAL_CLASSES, CAMERA_VIEWS, renderMudguardSvg } from '../data/mockParts';

const API_BASE =
  (typeof import.meta !== 'undefined' && import.meta.env?.VITE_API_BASE_URL) ||
  'http://localhost:8000/api/v1';

/**
 * Inspects a 3-view part (side, front, top) against the FastAPI backend.
 *
 * Primary path: POST /api/v1/inspect/batch  — sends all three images at once,
 * receives a server-side fused verdict in a single round-trip.
 *
 * Simulation: available only through the explicit Demo Sandbox Mode switch.
 */
export async function checkApiHealth() {
  let response;
  try {
    response = await fetch(`${API_BASE}/health`);
  } catch {
    const error = new Error('Inspection backend is offline. Start the API, then retry the connection.');
    error.code = 'BACKEND_OFFLINE';
    throw error;
  }
  const payload = await response.json().catch(() => ({}));
  if (!response.ok || !['healthy', 'degraded'].includes(payload.status)) {
    const nested = payload.detail && typeof payload.detail === 'object' ? payload.detail : {};
    const error = new Error(payload.detail?.detail || payload.detail || 'Inspection backend is not ready.');
    error.code = payload.error || nested.error || 'MODEL_UNAVAILABLE';
    throw error;
  }
  return payload;
}

export async function inspectThreeViews({ partId, files, modelId = 'native_mudguard_5class', demoSandboxMode = false }) {
  if (demoSandboxMode) return simulateThreeViews({ partId, files });
  const start = performance.now();

  let res;
  try {
    // --- Live backend: multi-view batch endpoint ---
    const formData = new FormData();
    formData.append('file_side', files.side);
    formData.append('file_front', files.front);
    formData.append('file_top', files.top);
    formData.append('part_id', partId);
    formData.append('model_id', modelId);

    res = await fetch(`${API_BASE}/inspect/batch`, {
      method: 'POST',
      body: formData,
    });
  } catch {
    const error = new Error('Inspection backend is offline. No verdict was generated.');
    error.code = 'BACKEND_OFFLINE';
    throw error;
  }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = data.detail || data;
    const error = new Error(typeof detail === 'object' ? detail.detail : detail || `Inspection failed (HTTP ${res.status}).`);
    error.code = data.error || (typeof detail === 'object' ? detail.error : null) || (res.status === 503 ? 'MODEL_UNAVAILABLE' : 'INSPECTION_FAILED');
    throw error;
  }

  const validLabels = new Set(CANONICAL_CLASSES);
  const validDecisions = new Set(['PASS', 'FAIL', 'REVIEW']);
  if (!data.part_id || !validLabels.has(data.fused_label) || !validDecisions.has(data.decision) ||
      !Number.isFinite(Number(data.confidence)) || Number(data.confidence) < 0 || Number(data.confidence) > 1 ||
      !data.views || !['side', 'front', 'top'].every((view) => {
        const item = data.views[view];
        return item && validLabels.has(item.label) && Number.isFinite(Number(item.confidence)) && Number(item.confidence) >= 0 && Number(item.confidence) <= 1;
      })) {
    const error = new Error('Inspection backend returned an incomplete or invalid model response. No verdict was accepted.');
    error.code = 'INVALID_MODEL_RESPONSE';
    throw error;
  }

    // Attach local object URLs for image preview (backend doesn't serve images)
    const views = {};
    for (const view of CAMERA_VIEWS) {
      const viewData = data.views?.[view] || {};
      const file = files[view];
      const previewUrl = file ? URL.createObjectURL(file) : null;
      const normLabel = String(viewData.label).toLowerCase().replace(/\s+/g, '_');
      views[view] = {
        camera_id: `cam_${view}`,
        file_name: viewData.file_name || `${partId.toLowerCase().replace('-', '_')}_cam_${view}.png`,
        label: normLabel,
        confidence: Number(viewData.confidence),
        bbox: viewData.bbox ?? null,
        image_url: previewUrl,
        latency_ms: Number(viewData.latency_ms ?? 0),
      };
    }

    return {
      mode: 'live',
      part: {
        part_id: data.part_id || partId,
        timestamp: data.timestamp || new Date().toISOString(),
        decision: data.decision,
        fused_label: data.fused_label,
        confidence: Number(data.confidence),
        severity: data.severity || 'none',
        latency_ms: Number((data.latency_ms || performance.now() - start).toFixed(1)),
        agreement_score: Number(data.agreement_score ?? 1.0),
        has_contradiction: Boolean(data.has_contradiction),
        review_status: data.review_status || 'PENDING',
        flagged_for_al: Boolean(data.flagged_for_al),
        runtime_mode: data.runtime_mode || 'live_inference',
        model_checkpoint: data.model_checkpoint || 'unreported',
        is_calibrated: Boolean(data.is_calibrated),
        is_simulated: Boolean(data.is_simulated),
        operator_note: '',
        views,
      },
    };
}

function simulateThreeViews({ partId, files }) {
    const views = {};
    const seed = partId.split('').reduce((a, c) => a + c.charCodeAt(0), 0);
    const simulatedLabel = CANONICAL_CLASSES[seed % CANONICAL_CLASSES.length];
    const isDefect = simulatedLabel !== 'good';
    const simBbox = isDefect ? [230, 220, 360, 320] : null;

    for (const view of CAMERA_VIEWS) {
      const file = files[view];
      const previewUrl = file
        ? URL.createObjectURL(file)
        : renderMudguardSvg(view, simulatedLabel, simBbox);
      const viewLabel = view === 'front' && isDefect ? 'good' : simulatedLabel;

      views[view] = {
        camera_id: `cam_${view}`,
        file_name: `${partId.toLowerCase().replace('-', '_')}_cam_${view}.png`,
        label: viewLabel,
        confidence: viewLabel === 'good' ? 0.964 : 0.912,
        bbox: viewLabel === 'good' ? null : simBbox,
        image_url: previewUrl,
        is_simulated: true,
      };
    }

    return {
      mode: 'simulation',
      part: {
        part_id: partId,
        timestamp: new Date().toISOString(),
        decision: isDefect ? 'FAIL' : 'PASS',
        fused_label: simulatedLabel,
        confidence: isDefect ? 0.912 : 0.964,
        severity: isDefect ? 'medium' : 'none',
        latency_ms: 16.8,
        agreement_score: isDefect ? 0.67 : 1.0,
        has_contradiction: false,
        review_status: 'PENDING_REVIEW',
        flagged_for_al: false,
        operator_note: '',
        runtime_mode: 'explicit_mock',
        model_checkpoint: 'none',
        is_calibrated: false,
        is_simulated: true,
        views,
      },
    };
}

/**
 * Generates a synthetic next-part trigger on the line.
 */
export function simulateNextPartTrigger(nextIndex) {
  const partId = `PART-${String(nextIndex).padStart(4, '0')}`;
  const cls = CANONICAL_CLASSES[nextIndex % CANONICAL_CLASSES.length];
  const isDefect = cls !== 'good';
  const bbox = isDefect ? [240, 225, 365, 325] : null;

  const views = {};
  for (const view of CAMERA_VIEWS) {
    const viewLabel = view === 'top' && isDefect && nextIndex % 2 === 0 ? 'good' : cls;
    const viewBbox = viewLabel === 'good' ? null : bbox;
    views[view] = {
      camera_id: `cam_${view}`,
      file_name: `${partId.toLowerCase().replace('-', '_')}_cam_${view}.png`,
      label: viewLabel,
      confidence: viewLabel === 'good' ? 0.972 : 0.896,
      bbox: viewBbox,
      image_url: renderMudguardSvg(view, viewLabel, viewBbox),
      is_simulated: true,
    };
  }

  return {
    part_id: partId,
    timestamp: new Date().toISOString(),
    decision: isDefect ? 'FAIL' : 'PASS',
    fused_label: cls,
    confidence: isDefect ? 0.896 : 0.972,
    severity: cls === 'dent' || cls === 'paint_misalignment' ? 'high' : isDefect ? 'medium' : 'none',
    latency_ms: Number((13.5 + (nextIndex % 7) * 1.1).toFixed(1)),
    agreement_score: isDefect && nextIndex % 2 === 0 ? 0.67 : 1.0,
    has_contradiction: false,
    review_status: 'PENDING_REVIEW',
    flagged_for_al: false,
    operator_note: '',
    runtime_mode: 'explicit_mock',
    model_checkpoint: 'none',
    is_calibrated: false,
    is_simulated: true,
    views,
  };
}

/**
 * Exports corrected Active Learning parts in the exact `annotations/train.json`
 * UnifiedSplitManifest schema (`annotations: []` for `good`).
 */
export function buildUnifiedManifestExport(flaggedParts) {
  let imgId = 1;
  const samples = [];

  for (const part of flaggedParts) {
    const label = part.confirmed_label || part.fused_label || 'good';
    for (const view of CAMERA_VIEWS) {
      const vData = part.views[view];
      const bbox = vData?.bbox;
      let annotations = [];

      if (label !== 'good' && bbox && bbox.length === 4) {
        const [x1, y1, x2, y2] = bbox;
        const w = Math.max(1, x2 - x1);
        const h = Math.max(1, y2 - y1);
        annotations = [
          {
            category: label,
            bbox: [x1, y1, w, h],
            area: Number((w * h).toFixed(1)),
            iscrowd: 0,
          },
        ];
      }

      samples.push({
        image_id: imgId++,
        file_name: vData?.file_name || `${part.part_id.toLowerCase().replace('-', '_')}_cam_${view}.png`,
        part_id: part.part_id.toLowerCase().replace('-', '_'),
        view,
        label,
        width: 640,
        height: 640,
        annotations,
      });
    }
  }

  return {
    version: '2.0.0',
    split: 'train',
    classes: ['dent', 'good', 'paint_defect', 'paint_misalignment', 'scratch'],
    samples,
    created_at: new Date().toISOString(),
  };
}
