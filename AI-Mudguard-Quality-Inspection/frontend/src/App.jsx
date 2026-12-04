import React, { useState, useMemo, useEffect } from 'react';
import { INITIAL_MOCK_PARTS, isActiveLearningCandidate } from './data/mockParts';
import { checkApiHealth, inspectThreeViews, simulateNextPartTrigger } from './api/inspectionClient';
import { HeaderBar } from './components/HeaderBar';
import { MultiViewStage } from './components/MultiViewStage';
import { VerdictPanel } from './components/VerdictPanel';
import { InspectionTable } from './components/InspectionTable';
import { ActiveLearningQueue } from './components/ActiveLearningQueue';

export function App() {
  const [parts, setParts] = useState(() => INITIAL_MOCK_PARTS.map((part) => ({
    ...part,
    runtime_mode: 'explicit_mock',
    is_simulated: true,
    views: Object.fromEntries(Object.entries(part.views || {}).map(([view, data]) => [view, { ...data, is_simulated: true }])),
  })));
  const [activePartId, setActivePartId] = useState(INITIAL_MOCK_PARTS[0].part_id);
  const [activeTab, setActiveTab] = useState('station'); // 'station' | 'audit' | 'triage'
  const [activeModel, setActiveModel] = useState('native_mudguard_5class');
  const [runtimeMode, setRuntimeMode] = useState('Awaiting verified inference');
  const [showBoxes, setShowBoxes] = useState(true);
  const [viewMode, setViewMode] = useState('all'); // 'all' | 'side' | 'front' | 'top'
  const [isInspecting, setIsInspecting] = useState(false);
  const [demoSandboxMode, setDemoSandboxMode] = useState(false);
  const [backendReady, setBackendReady] = useState(false);
  const [backendError, setBackendError] = useState('Checking inspection backend…');

  const retryConnection = async () => {
    setBackendError('Checking inspection backend…');
    try {
      const health = await checkApiHealth();
      setBackendReady(health.status === 'healthy');
      setBackendError(health.status === 'healthy' ? '' : 'Backend is in explicit sandbox mode; live model inspection is unavailable.');
    } catch (error) {
      setBackendReady(false);
      setBackendError(`${error.code || 'BACKEND_OFFLINE'}: ${error.message}`);
    }
  };

  useEffect(() => { retryConnection(); }, []);

  const activePart = useMemo(
    () => parts.find((p) => p.part_id === activePartId) || parts[0],
    [parts, activePartId]
  );

  const flaggedCount = useMemo(
    () => parts.filter(isActiveLearningCandidate).length,
    [parts]
  );

  const avgLatencyMs = useMemo(() => {
    if (parts.length === 0) return 0;
    return parts.reduce((sum, p) => sum + p.latency_ms, 0) / parts.length;
  }, [parts]);

  const yieldPct = useMemo(() => {
    if (parts.length === 0) return 100;
    const passCount = parts.filter((p) => p.decision === 'PASS').length;
    return (passCount / parts.length) * 100;
  }, [parts]);

  const handleSimulateNext = () => {
    if (!demoSandboxMode) return;
    const nextIdx = 20 + parts.length;
    const newPart = { ...simulateNextPartTrigger(nextIdx), runtime_mode: 'explicit_mock', is_simulated: true };
    setParts((prev) => [newPart, ...prev]);
    setActivePartId(newPart.part_id);
  };

  const handleUploadThreeViews = async ({ partId, files }) => {
    setIsInspecting(true);
    try {
      if (!demoSandboxMode && !backendReady) throw new Error(backendError || 'Backend is unavailable. Retry the connection before inspecting.');
      const targetId = partId || `PART-${String(20 + parts.length).padStart(4, '0')}`;
      const { mode, part } = await inspectThreeViews({ partId: targetId, files, modelId: activeModel, demoSandboxMode });
      setRuntimeMode(
        mode === 'live'
          ? part.runtime_mode === 'explicit_mock' ? 'Explicit Mock Sandbox'
            : activeModel === 'carddd_yolo26' ? 'Native 5-Class + CardDD Locator' : 'Native 5-Class Model'
          : 'Local Demo'
      );
      setParts((prev) => [part, ...prev]);
      setActivePartId(part.part_id);
      setBackendError('');
      return true;
    } catch (error) {
      setBackendError(`${error.code || 'INSPECTION_ERROR'}: ${error.message}`);
      return false;
    } finally {
      setIsInspecting(false);
    }
  };

  const handleApproveVerdict = (partId) => {
    setParts((prev) =>
      prev.map((p) => (p.part_id === partId ? { ...p, review_status: 'APPROVED' } : p))
    );
  };

  const handleOverrideClass = (partId, newClass) => {
    setParts((prev) =>
      prev.map((p) =>
        p.part_id === partId
          ? {
              ...p,
              fused_label: newClass,
              confirmed_label: newClass,
              decision: newClass === 'good' ? 'PASS' : 'FAIL',
              severity: newClass === 'good' ? 'none' : p.severity === 'none' ? 'medium' : p.severity,
              review_status: 'OVERRIDDEN',
              flagged_for_al: true,
              operator_note: p.operator_note || `Operator overrode class to ${newClass}`,
            }
          : p
      )
    );
  };

  const handleFlagForActiveLearning = (partId, note) => {
    setParts((prev) =>
      prev.map((p) =>
        p.part_id === partId
          ? {
              ...p,
              flagged_for_al: true,
              review_status: 'FLAGGED_AL',
              operator_note: note || p.operator_note || 'Flagged by operator for active learning.',
            }
          : p
      )
    );
  };

  const handleUpdateQueueLabel = (partId, confirmedLabel) => {
    setParts((prev) =>
      prev.map((p) => (p.part_id === partId ? { ...p, confirmed_label: confirmedLabel } : p))
    );
  };

  const handleMarkReadyForRetraining = (partId) => {
    setParts((prev) =>
      prev.map((p) =>
        p.part_id === partId ? { ...p, ready_for_retraining: !p.ready_for_retraining } : p
      )
    );
  };

  const handleSelectPartFromTable = (partId) => {
    setActivePartId(partId);
    setActiveTab('station');
  };

  return (
    <div className="min-h-screen flex flex-col bg-[#F8FAFC] text-[#0F172A]">
      <HeaderBar
        activeTab={activeTab}
        onTabChange={setActiveTab}
        activeModel={activeModel}
        onModelChange={(m) => {
          setActiveModel(m);
          setRuntimeMode('Awaiting verified inference');
        }}
        runtimeMode={runtimeMode}
        avgLatencyMs={avgLatencyMs}
        flaggedCount={flaggedCount}
        demoSandboxMode={demoSandboxMode}
        onDemoSandboxChange={setDemoSandboxMode}
        backendReady={backendReady}
      />

      {demoSandboxMode ? (
        <div role="alert" className="bg-rose-700 text-white text-center font-bold tracking-wide px-4 py-3">
          SIMULATED SANDBOX DATA — NOT LIVE CAMERA OR MODEL OUTPUT
        </div>
      ) : (
        <div role="status" className="bg-amber-50 border-b border-amber-200 text-amber-900 text-xs px-5 py-2 flex items-center justify-between gap-3">
          <span><strong>SEEDED SAMPLE RECORDS ARE SIMULATED.</strong> {backendError || (backendReady ? 'Live backend connected; only new successful inspections are model results.' : 'Live inspection unavailable.')}</span>
          <button type="button" onClick={retryConnection} className="rounded border border-amber-400 bg-white px-2.5 py-1 font-semibold">Retry Connection</button>
        </div>
      )}

      {/* Mobile Tab Bar */}
      <div className="md:hidden bg-white border-b border-[#E2E8F0] px-4 py-2 flex gap-2 overflow-x-auto">
        {[
          { id: 'station', label: 'Station' },
          { id: 'audit', label: 'Audit Log' },
          { id: 'triage', label: `Active Learning (${flaggedCount})` },
        ].map((t) => (
          <button
            key={t.id}
            type="button"
            onClick={() => setActiveTab(t.id)}
            className={`px-3 py-1 rounded text-xs font-medium whitespace-nowrap ${
              activeTab === t.id ? 'bg-[#0F172A] text-white' : 'text-[#64748B] bg-[#F8FAFC]'
            }`}
          >
            {t.label}
          </button>
        ))}
      </div>

      {/* Main Workspace */}
      <main className="flex-1 max-w-[1440px] w-full mx-auto px-4 sm:px-6 py-5">
        {activeTab === 'station' && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
            <div className="lg:col-span-9">
              <MultiViewStage
                part={activePart}
                showBoxes={showBoxes}
                onToggleBoxes={() => setShowBoxes((prev) => !prev)}
                viewMode={viewMode}
                onViewModeChange={setViewMode}
                onSimulateNext={handleSimulateNext}
                onUploadThreeViews={handleUploadThreeViews}
                isInspecting={isInspecting}
                demoSandboxMode={demoSandboxMode}
                backendReady={backendReady}
              />
            </div>

            <div className="lg:col-span-3">
              <VerdictPanel
                part={activePart}
                onApprove={handleApproveVerdict}
                onOverrideClass={handleOverrideClass}
                onFlagForActiveLearning={handleFlagForActiveLearning}
              />
            </div>
          </div>
        )}

        {activeTab === 'audit' && (
          <InspectionTable parts={parts} onSelectPart={handleSelectPartFromTable} />
        )}

        {activeTab === 'triage' && (
          <ActiveLearningQueue
            parts={parts}
            onUpdateLabel={handleUpdateQueueLabel}
            onMarkReadyForRetraining={handleMarkReadyForRetraining}
            onOpenPartInStation={handleSelectPartFromTable}
          />
        )}
      </main>

      {/* Minimalist Edge Health Strip */}
      <footer className="bg-white border-t border-[#E2E8F0] px-5 py-2 text-[11px] font-mono text-[#64748B]">
        <div className="max-w-[1440px] mx-auto flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-4">
            <span>
              RUNTIME: <strong className="text-[#0F172A]">{runtimeMode}</strong>
            </span>
            <span className="tabular-nums">
              AVG 3-VIEW LATENCY: <strong className="text-[#0F172A]">{avgLatencyMs.toFixed(1)} ms</strong>
            </span>
            <span className="flex items-center gap-1.5">
              <span className={`w-1.5 h-1.5 rounded-full ${backendReady ? 'bg-[#10B981]' : 'bg-rose-600'}`} />
              Live inference: <strong className="text-[#0F172A]">{backendReady ? 'Ready' : 'Unavailable'}</strong>
            </span>
          </div>

          <div className="flex items-center gap-4 tabular-nums">
            <span>
              INSPECTED: <strong className="text-[#0F172A]">{parts.length}</strong>
            </span>
            <span>
              SESSION YIELD: <strong className="text-[#10B981]">{yieldPct.toFixed(1)}%</strong>
            </span>
          </div>
        </div>
      </footer>
    </div>
  );
}

export default App;
