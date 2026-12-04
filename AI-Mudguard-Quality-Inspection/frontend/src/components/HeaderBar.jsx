import React from 'react';
import { Activity, Camera, ClipboardList, Cpu, Layers } from 'lucide-react';

export function HeaderBar({
  activeTab,
  onTabChange,
  activeModel,
  onModelChange,
  runtimeMode,
  avgLatencyMs,
  flaggedCount,
  demoSandboxMode,
  onDemoSandboxChange,
  backendReady,
}) {
  const tabs = [
    { id: 'station', label: 'Inspection Station', icon: Camera },
    { id: 'audit', label: 'Audit Log', icon: ClipboardList },
    {
      id: 'triage',
      label: 'Active Learning Queue',
      icon: Layers,
      badge: flaggedCount > 0 ? flaggedCount : null,
    },
  ];

  const fps = avgLatencyMs > 0 ? Math.round(1000 / avgLatencyMs) : 60;

  return (
    <header className="h-14 bg-white border-b border-[#E2E8F0] px-5 flex items-center justify-between sticky top-0 z-30">
      {/* Left: Brand & Line Status */}
      <div className="flex items-center gap-4">
        <div className="flex items-center gap-2.5">
          <div className="w-7 h-7 rounded bg-[#0F172A] text-white flex items-center justify-center">
            <Activity className="w-4 h-4" />
          </div>
          <div className="leading-tight">
            <span className="text-sm font-semibold tracking-tight text-[#0F172A] block">
              Mudguard Vision QC
            </span>
            <span className="text-[11px] font-mono text-[#64748B] flex items-center gap-1.5">
              <span className={`w-1.5 h-1.5 rounded-full ${backendReady ? 'bg-[#10B981]' : 'bg-rose-600'}`} />
              {backendReady ? 'MODEL READY' : 'MODEL UNREADY'}
            </span>
          </div>
        </div>

        {/* Navigation Tabs */}
        <nav className="hidden md:flex items-center gap-1 ml-4 border-l border-[#E2E8F0] pl-4">
          {tabs.map((tab) => {
            const Icon = tab.icon;
            const isActive = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => onTabChange(tab.id)}
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded text-xs font-medium transition-colors ${
                  isActive
                    ? 'bg-[#0F172A] text-white'
                    : 'text-[#64748B] hover:text-[#0F172A] hover:bg-slate-100'
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                <span>{tab.label}</span>
                {tab.badge !== null && tab.badge !== undefined && (
                  <span
                    className={`ml-0.5 px-1.5 py-0.2 rounded-full text-[10px] font-mono tabular-nums ${
                      isActive
                        ? 'bg-amber-400 text-[#0F172A]'
                        : 'bg-amber-100 text-amber-800'
                    }`}
                  >
                    {tab.badge}
                  </span>
                )}
              </button>
            );
          })}
        </nav>
      </div>

      {/* Right: Edge Latency Pill & Model Selector */}
      <div className="flex items-center gap-3">
        <div className="hidden sm:flex items-center gap-2 px-2.5 py-1 rounded border border-[#E2E8F0] bg-[#F8FAFC] text-xs font-mono tabular-nums">
          <Cpu className="w-3.5 h-3.5 text-[#64748B]" />
          <span className="text-[#0F172A] font-medium">{runtimeMode}</span>
          <span className="text-[#CBD5E1]">|</span>
          <span className="text-[#64748B]">{avgLatencyMs.toFixed(1)} ms</span>
          <span className="text-[#10B981] font-medium">({fps} FPS)</span>
        </div>

        <select
          value={activeModel}
          onChange={(e) => onModelChange(e.target.value)}
          aria-label="Active Model"
          className="text-xs font-medium bg-white border border-[#E2E8F0] rounded px-2.5 py-1.5 text-[#0F172A] focus:outline-none focus:border-slate-400"
        >
          <option value="native_mudguard_5class">Native Mudguard Five-Class Model</option>
          <option value="carddd_yolo26">Native Five-Class + CardDD Localizer</option>
        </select>
        <label className="inline-flex items-center gap-1.5 text-[11px] font-medium text-slate-700">
          <input type="checkbox" checked={demoSandboxMode} onChange={(event) => onDemoSandboxChange(event.target.checked)} />
          Demo Sandbox Mode
        </label>
      </div>
    </header>
  );
}
