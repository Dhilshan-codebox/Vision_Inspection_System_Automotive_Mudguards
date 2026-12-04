import React from 'react';
import { CheckCircle2, Download, Eye, AlertTriangle } from 'lucide-react';
import { CANONICAL_CLASSES, CAMERA_VIEWS } from '../data/mockParts';
import { buildUnifiedManifestExport } from '../api/inspectionClient';
import { isActiveLearningCandidate } from '../data/mockParts';

export function ActiveLearningQueue({
  parts,
  onUpdateLabel,
  onMarkReadyForRetraining,
  onOpenPartInStation,
}) {
  const flaggedParts = parts.filter(isActiveLearningCandidate);
  const readyCount = flaggedParts.filter((p) => p.ready_for_retraining).length;

  const handleExportManifest = () => {
    const readyItems = flaggedParts.filter((p) => p.ready_for_retraining);
    const manifest = buildUnifiedManifestExport(readyItems);

    const blob = new Blob([JSON.stringify(manifest, null, 2)], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'train_relabel_manifest.json';
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-4">
      {/* Header Toolbar */}
      <div className="bg-white border border-[#E2E8F0] rounded-md p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <h2 className="text-sm font-semibold text-[#0F172A]">
            Active Learning & Relabeling Triage Queue
          </h2>
          <p className="text-xs text-[#64748B] mt-0.5">
            Parts flagged by low model confidence, cross-view contradiction, or operator override.
          </p>
        </div>

        <div className="flex items-center gap-3">
          <span className="text-xs font-mono text-[#64748B] tabular-nums">
            Ready: <strong className="text-[#0F172A]">{readyCount}</strong> / {flaggedParts.length}
          </span>
          <button
            type="button"
            onClick={handleExportManifest}
            disabled={readyCount === 0}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded text-xs font-medium bg-[#0F172A] text-white hover:bg-slate-800 disabled:opacity-50 transition-colors"
          >
            <Download className="w-3.5 h-3.5" />
            <span>Export {readyCount ? `${readyCount} Ready` : 'Manifest JSON'}</span>
          </button>
        </div>
      </div>

      {/* Triage List */}
      <div className="space-y-3">
        {flaggedParts.map((part) => {
          const activeClass = part.confirmed_label || part.fused_label;
          return (
            <div
              key={part.part_id}
              className="bg-white border border-[#E2E8F0] rounded-md p-4 flex flex-col lg:flex-row lg:items-center justify-between gap-4"
            >
              {/* Left: Thumbnails + Metadata */}
              <div className="flex items-start gap-4">
                <div className="flex gap-1.5 shrink-0">
                  {CAMERA_VIEWS.map((view) => (
                    <img
                      key={view}
                      src={part.views[view]?.image_url}
                      alt={`${part.part_id} ${view}`}
                      className="w-14 h-14 rounded border border-[#E2E8F0] bg-[#1E293B] object-cover"
                    />
                  ))}
                </div>

                <div className="space-y-1">
                  <div className="flex items-center gap-2">
                    <span className="font-mono text-xs font-semibold text-[#0F172A]">
                      {part.part_id}
                    </span>
                    <span className="px-2 py-0.5 rounded border text-[11px] font-mono bg-amber-50 text-[#F59E0B] border-amber-200">
                      Pred: {part.fused_label} ({(part.confidence * 100).toFixed(1)}%)
                    </span>
                    {part.has_contradiction && (
                      <span className="inline-flex items-center gap-1 text-[11px] font-mono text-[#F59E0B]">
                        <AlertTriangle className="w-3 h-3" /> Contradiction
                      </span>
                    )}
                    {!part.has_contradiction && part.agreement_score < 1 && (
                      <span className="inline-flex items-center gap-1 text-[11px] font-mono text-[#F59E0B]">
                        <AlertTriangle className="w-3 h-3" /> View disagreement
                      </span>
                    )}
                    {part.confidence < 0.75 && (
                      <span className="px-2 py-0.5 rounded border text-[11px] font-mono bg-amber-50 text-amber-800 border-amber-200">
                        Low confidence
                      </span>
                    )}
                  </div>

                  <p className="text-xs text-[#64748B]">
                    {part.operator_note || 'Flagged for human-in-the-loop verification.'}
                  </p>
                </div>
              </div>

              {/* Right: Relabel & Ready Controls */}
              <div className="flex flex-wrap items-center gap-2.5 shrink-0">
                <select
                  value={activeClass}
                  onChange={(e) => onUpdateLabel(part.part_id, e.target.value)}
                  aria-label={`True class for ${part.part_id}`}
                  className="text-xs font-mono bg-[#F8FAFC] border border-[#E2E8F0] rounded px-2.5 py-1.5 text-[#0F172A]"
                >
                  {CANONICAL_CLASSES.map((cls) => (
                    <option key={cls} value={cls}>
                      {cls}
                    </option>
                  ))}
                </select>

                <button
                  type="button"
                  onClick={() => onMarkReadyForRetraining(part.part_id)}
                  className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded text-xs font-medium border transition-colors ${
                    part.ready_for_retraining
                      ? 'bg-emerald-50 text-[#10B981] border-emerald-200'
                      : 'bg-white text-[#0F172A] border-[#E2E8F0] hover:bg-slate-50'
                  }`}
                >
                  <CheckCircle2 className="w-3.5 h-3.5" />
                  <span>
                    {part.ready_for_retraining ? 'Ready for Retraining' : 'Mark Ready'}
                  </span>
                </button>

                <button
                  type="button"
                  onClick={() => onOpenPartInStation(part.part_id)}
                  className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded text-xs font-medium text-[#64748B] hover:text-[#0F172A] border border-[#E2E8F0]"
                >
                  <Eye className="w-3.5 h-3.5" />
                  <span>View</span>
                </button>
              </div>
            </div>
          );
        })}

        {flaggedParts.length === 0 && (
          <div className="bg-white border border-[#E2E8F0] rounded-md p-10 text-center text-xs text-[#64748B]">
            Active Learning queue is clear. Flag uncertain or overridden parts from the Inspection Station.
          </div>
        )}
      </div>
    </div>
  );
}
