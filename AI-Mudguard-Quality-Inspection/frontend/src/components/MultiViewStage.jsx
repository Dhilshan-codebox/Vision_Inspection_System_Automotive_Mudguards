import React, { useState } from 'react';
import { Camera, Eye, EyeOff, Maximize2, Play, Upload, X } from 'lucide-react';
import { BoundingBoxCanvas } from './BoundingBoxCanvas';
import { LiveCameraCapture } from './LiveCameraCapture';
import { CAMERA_VIEWS } from '../data/mockParts';

export function MultiViewStage({
  part,
  showBoxes,
  onToggleBoxes,
  viewMode,
  onViewModeChange,
  onSimulateNext,
  onUploadThreeViews,
  isInspecting,
  demoSandboxMode,
  backendReady,
}) {
  const [uploadOpen, setUploadOpen] = useState(false);
  const [liveCameraOpen, setLiveCameraOpen] = useState(false);
  const [selectedFiles, setSelectedFiles] = useState({
    side: null,
    front: null,
    top: null,
  });
  const [customPartId, setCustomPartId] = useState('');

  if (!part) return null;

  const visibleViews = viewMode === 'all' ? CAMERA_VIEWS : [viewMode];

  const handleFileChange = (view, file) => {
    setSelectedFiles((prev) => ({ ...prev, [view]: file || null }));
  };

  const handleUploadSubmit = async (e) => {
    e.preventDefault();
    if (!selectedFiles.side || !selectedFiles.front || !selectedFiles.top) return;
    if (!demoSandboxMode && !backendReady) return;
    await onUploadThreeViews({
      partId: customPartId.trim() || undefined,
      files: selectedFiles,
    });
    setUploadOpen(false);
    setSelectedFiles({ side: null, front: null, top: null });
    setCustomPartId('');
  };

  const getBadgeStyle = (label) => {
    if (label === 'good') return 'bg-emerald-50 text-[#10B981] border-emerald-200';
    if (part.decision === 'REVIEW') return 'bg-amber-50 text-[#F59E0B] border-amber-200';
    return 'bg-rose-50 text-[#E11D48] border-rose-200';
  };

  return (
    <div className="space-y-3">
      {/* Toolbar */}
      <div className="bg-white border border-[#E2E8F0] rounded-md px-4 py-2.5 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <span className="text-xs font-mono font-semibold text-[#0F172A] px-2 py-0.5 rounded bg-[#F8FAFC] border border-[#E2E8F0]">
            {part.part_id}
          </span>

          {/* View Mode Selector */}
          <div className="flex items-center bg-[#F8FAFC] border border-[#E2E8F0] rounded p-0.5 text-xs">
            {[
              { id: 'all', label: 'All 3 Views' },
              { id: 'side', label: 'Side' },
              { id: 'front', label: 'Front' },
              { id: 'top', label: 'Top' },
            ].map((m) => (
              <button
                key={m.id}
                type="button"
                onClick={() => onViewModeChange(m.id)}
                className={`px-2.5 py-1 rounded text-xs font-medium transition-colors ${
                  viewMode === m.id
                    ? 'bg-white text-[#0F172A] border border-[#E2E8F0]'
                    : 'text-[#64748B] hover:text-[#0F172A]'
                }`}
              >
                {m.label}
              </button>
            ))}
          </div>
        </div>

        {/* Action Controls */}
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => { setLiveCameraOpen((open) => !open); setUploadOpen(false); }}
            className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded text-xs font-medium border transition-colors ${liveCameraOpen ? 'bg-rose-50 text-rose-800 border-rose-200' : 'bg-white text-[#0F172A] border-[#E2E8F0] hover:bg-slate-50'}`}
          >
            <Camera className="w-3.5 h-3.5" />
            <span>Live Camera</span>
          </button>
          <button
            type="button"
            onClick={onToggleBoxes}
            className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded text-xs font-medium border transition-colors ${
              showBoxes
                ? 'bg-[#0F172A] text-white border-[#0F172A]'
                : 'bg-white text-[#0F172A] border-[#E2E8F0] hover:bg-slate-50'
            }`}
          >
            {showBoxes ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
            <span>Bounding Boxes</span>
          </button>

          <button
            type="button"
            onClick={() => setUploadOpen((prev) => !prev)}
            className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded text-xs font-medium bg-white text-[#0F172A] border border-[#E2E8F0] hover:bg-slate-50 transition-colors"
          >
            <Upload className="w-3.5 h-3.5" />
            <span>Upload 3-View Part</span>
          </button>

          <button
            type="button"
            onClick={onSimulateNext}
            disabled={isInspecting || !demoSandboxMode}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded text-xs font-medium bg-[#0F172A] text-white hover:bg-slate-800 disabled:opacity-50 transition-colors"
          >
            <Play className="w-3.5 h-3.5" />
            <span>{demoSandboxMode ? 'Simulate Next Part' : 'Enable Sandbox to Simulate'}</span>
          </button>
        </div>
      </div>

      {liveCameraOpen && (
        <LiveCameraCapture
          partId={part.part_id}
          onInspect={onUploadThreeViews}
          isInspecting={isInspecting}
          canInspect={backendReady || demoSandboxMode}
          onClose={() => setLiveCameraOpen(false)}
        />
      )}

      {/* 3-View Local Upload Panel */}
      {uploadOpen && (
        <form
          onSubmit={handleUploadSubmit}
          className="bg-white border border-[#E2E8F0] rounded-md p-4 space-y-3"
        >
          <div className="flex items-center justify-between">
            <div>
              <h3 className="text-xs font-semibold text-[#0F172A] uppercase tracking-wider">
                Upload 3-Camera Mudguard Part
              </h3>
              <p className="text-xs text-[#64748B] mt-0.5">
                Drop or select Side, Front, and Top frames grouped under one <span className="font-mono">part_id</span>.
              </p>
            </div>
            <button
              type="button"
              onClick={() => setUploadOpen(false)}
              className="text-[#64748B] hover:text-[#0F172A] p-1"
            >
              <X className="w-4 h-4" />
            </button>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-4 gap-3">
            <div>
              <label className="block text-[11px] font-medium text-[#64748B] mb-1">
                Part ID (Optional)
              </label>
              <input
                type="text"
                value={customPartId}
                onChange={(e) => setCustomPartId(e.target.value)}
                placeholder="e.g. PART-0021"
                className="w-full text-xs font-mono border border-[#E2E8F0] rounded px-2.5 py-1.5 bg-[#F8FAFC] text-[#0F172A]"
              />
            </div>
            {CAMERA_VIEWS.map((view) => (
              <div key={view}>
                <label className="block text-[11px] font-medium text-[#64748B] mb-1 uppercase font-mono">
                  cam_{view}
                </label>
                <input
                  type="file"
                  accept="image/*"
                  required
                  onChange={(e) => handleFileChange(view, e.target.files?.[0])}
                  className="w-full text-[11px] text-[#64748B] file:mr-2 file:py-1 file:px-2 file:rounded file:border file:border-[#E2E8F0] file:text-xs file:font-medium file:bg-[#F8FAFC] file:text-[#0F172A]"
                />
              </div>
            ))}
          </div>

          <div className="flex justify-end gap-2">
            <button
              type="button"
              onClick={() => setUploadOpen(false)}
              className="px-3 py-1.5 text-xs font-medium text-[#64748B] hover:text-[#0F172A]"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={!selectedFiles.side || !selectedFiles.front || !selectedFiles.top || isInspecting || (!backendReady && !demoSandboxMode)}
              className="px-3.5 py-1.5 text-xs font-medium bg-[#0F172A] text-white rounded hover:bg-slate-800 disabled:opacity-50"
            >
              {isInspecting ? 'Inspecting...' : 'Run 3-View Inspection'}
            </button>
          </div>
        </form>
      )}

      {/* Synchronized 3-Camera Grid */}
      <div
        className={`grid gap-3 ${
          viewMode === 'all' ? 'grid-cols-1 md:grid-cols-3' : 'grid-cols-1 max-w-2xl'
        }`}
      >
        {visibleViews.map((viewKey) => {
          const camData = part.views[viewKey];
          if (!camData) return null;

          return (
            <div
              key={viewKey}
              className="bg-white border border-[#E2E8F0] rounded-md overflow-hidden flex flex-col"
            >
              {/* Camera Header */}
              <div className="px-3 py-2 border-b border-[#E2E8F0] flex items-center justify-between bg-[#F8FAFC]">
                <div className="flex items-center gap-2 min-w-0">
                  <span className="text-xs font-mono font-semibold text-[#0F172A] uppercase">
                    {viewKey}
                  </span>
                  <span className="text-[11px] font-mono text-[#64748B] truncate">
                    {camData.file_name}
                  </span>
                </div>
                {viewMode === 'all' && (
                  <button
                    type="button"
                    onClick={() => onViewModeChange(viewKey)}
                    className="text-[#64748B] hover:text-[#0F172A] p-0.5"
                    title={`Focus ${viewKey} camera`}
                  >
                    <Maximize2 className="w-3.5 h-3.5" />
                  </button>
                )}
              </div>

              {/* Viewport Canvas */}
              <div className="relative aspect-square bg-[#1E293B] overflow-hidden">
                <img
                  src={camData.image_url}
                  alt={`${part.part_id} ${viewKey} view`}
                  className="w-full h-full object-contain"
                />
                <BoundingBoxCanvas
                  bbox={camData.bbox}
                  label={camData.label}
                  confidence={camData.confidence}
                  showBoxes={showBoxes}
                  decision={part.decision}
                />
              </div>

              {/* Per-Camera Readout Footer */}
              <div className="px-3 py-2 border-t border-[#E2E8F0] flex items-center justify-between text-xs">
                <span
                  className={`px-2 py-0.5 rounded border font-mono text-[11px] font-medium ${getBadgeStyle(
                    camData.label
                  )}`}
                >
                  {camData.label}
                </span>

                <div className="flex items-center gap-2 font-mono tabular-nums text-[11px] text-[#64748B]">
                  {camData.bbox && showBoxes && (
                    <span className="hidden xl:inline text-[10px]">
                      [{camData.bbox.map((v) => Math.round(v)).join(',')}]
                    </span>
                  )}
                  <span className="font-semibold text-[#0F172A]">
                    {(camData.confidence * 100).toFixed(1)}%
                  </span>
                </div>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
