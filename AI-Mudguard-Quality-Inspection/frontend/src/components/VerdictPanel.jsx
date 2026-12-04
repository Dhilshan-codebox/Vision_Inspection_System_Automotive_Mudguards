import React, { useState, useEffect } from 'react';
import { CheckCircle2, AlertTriangle, XCircle, Flag, ShieldCheck } from 'lucide-react';
import { CANONICAL_CLASSES, CAMERA_VIEWS } from '../data/mockParts';

export function VerdictPanel({ part, onApprove, onOverrideClass, onFlagForActiveLearning }) {
  const [overrideClass, setOverrideClass] = useState(part?.fused_label || 'good');
  const [note, setNote] = useState(part?.operator_note || '');

  useEffect(() => {
    if (part) {
      setOverrideClass(part.confirmed_label || part.fused_label || 'good');
      setNote(part.operator_note || '');
    }
  }, [part]);

  if (!part) return null;

  const isPass = part.decision === 'PASS';
  const isReview = part.decision === 'REVIEW';

  const verdictBadge = isPass ? (
    <div className="flex items-center gap-2 px-3 py-2 rounded bg-emerald-50 border border-emerald-200 text-[#10B981]">
      <CheckCircle2 className="w-4 h-4 shrink-0" />
      <span className="text-xs font-mono font-semibold uppercase tracking-wide">
        PASS ({part.fused_label})
      </span>
    </div>
  ) : isReview ? (
    <div className="flex items-center gap-2 px-3 py-2 rounded bg-amber-50 border border-amber-200 text-[#F59E0B]">
      <AlertTriangle className="w-4 h-4 shrink-0" />
      <span className="text-xs font-mono font-semibold uppercase tracking-wide">
        REVIEW ({part.fused_label})
      </span>
    </div>
  ) : (
    <div className="flex items-center gap-2 px-3 py-2 rounded bg-rose-50 border border-rose-200 text-[#E11D48]">
      <XCircle className="w-4 h-4 shrink-0" />
      <span className="text-xs font-mono font-semibold uppercase tracking-wide">
        REJECT ({part.fused_label})
      </span>
    </div>
  );

  return (
    <aside className="bg-white border border-[#E2E8F0] rounded-md p-4 space-y-5 flex flex-col justify-between">
      <div className="space-y-5">
        {/* Final Part Decision */}
        <div className="space-y-2.5">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[#64748B]">
              Fused Part Verdict
            </span>
            <span className="text-[11px] font-mono text-[#64748B] tabular-nums">
              {part.latency_ms.toFixed(1)} ms
            </span>
          </div>

          {verdictBadge}

          <div className="grid grid-cols-2 gap-2 pt-1">
            <div className="p-2.5 rounded bg-[#F8FAFC] border border-[#E2E8F0]">
              <span className="text-[10px] uppercase tracking-wider text-[#64748B] block">
                Confidence
              </span>
              <span className="text-base font-mono font-semibold text-[#0F172A] tabular-nums">
                {(part.confidence * 100).toFixed(1)}%
              </span>
            </div>

            <div className="p-2.5 rounded bg-[#F8FAFC] border border-[#E2E8F0]">
              <span className="text-[10px] uppercase tracking-wider text-[#64748B] block">
                Severity
              </span>
              <span className="text-base font-mono font-semibold text-[#0F172A] capitalize">
                {part.severity}
              </span>
            </div>
          </div>
        </div>

        {/* Cross-View Breakdown */}
        <div className="space-y-2 pt-3 border-t border-[#E2E8F0]">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[#64748B]">
              Cross-View Breakdown
            </span>
            <span className="text-[11px] font-mono text-[#64748B] tabular-nums">
              Agree: {Math.round(part.agreement_score * 100)}%
            </span>
          </div>

          <div className="space-y-1.5">
            {CAMERA_VIEWS.map((viewKey) => {
              const v = part.views[viewKey];
              if (!v) return null;
              const isGood = v.label === 'good';
              return (
                <div
                  key={viewKey}
                  className="flex items-center justify-between px-2.5 py-1.5 rounded bg-[#F8FAFC] border border-[#E2E8F0] text-xs"
                >
                  <span className="font-medium capitalize text-[#0F172A]">{viewKey}</span>
                  <div className="flex items-center gap-2 font-mono tabular-nums">
                    <span className={isGood ? 'text-[#10B981]' : 'text-[#E11D48]'}>{v.label}</span>
                    <span className="text-[#64748B]">{(v.confidence * 100).toFixed(1)}%</span>
                  </div>
                </div>
              );
            })}
          </div>

          {part.has_contradiction && (
            <div className="p-2.5 rounded bg-amber-50 border border-amber-200 text-xs text-amber-800 flex items-start gap-2">
              <AlertTriangle className="w-3.5 h-3.5 text-[#F59E0B] shrink-0 mt-0.5" />
              <span>Cross-view contradiction detected between camera angles.</span>
            </div>
          )}
        </div>

        {/* Operator Task Controls */}
        <div className="space-y-3 pt-3 border-t border-[#E2E8F0]">
          <span className="text-[11px] font-semibold uppercase tracking-wider text-[#64748B] block">
            Operator Controls
          </span>

          <button
            type="button"
            onClick={() => onApprove(part.part_id)}
            className="w-full inline-flex items-center justify-center gap-1.5 px-3 py-2 rounded text-xs font-medium bg-[#0F172A] text-white hover:bg-slate-800 transition-colors"
          >
            <ShieldCheck className="w-3.5 h-3.5" />
            <span>
              {part.review_status === 'APPROVED' ? 'Verdict Approved' : 'Approve Verdict'}
            </span>
          </button>

          {/* Override Class */}
          <div className="space-y-1.5">
            <label className="block text-[11px] text-[#64748B]">Override Class</label>
            <div className="flex gap-1.5">
              <select
                value={overrideClass}
                onChange={(e) => setOverrideClass(e.target.value)}
                className="flex-1 text-xs font-mono bg-[#F8FAFC] border border-[#E2E8F0] rounded px-2.5 py-1.5 text-[#0F172A] focus:outline-none focus:border-slate-400"
              >
                {CANONICAL_CLASSES.map((cls) => (
                  <option key={cls} value={cls}>
                    {cls}
                  </option>
                ))}
              </select>
              <button
                type="button"
                onClick={() => onOverrideClass(part.part_id, overrideClass)}
                className="px-2.5 py-1.5 rounded text-xs font-medium bg-white border border-[#E2E8F0] text-[#0F172A] hover:bg-slate-50 transition-colors"
              >
                Apply
              </button>
            </div>
          </div>

          {/* Flag for Active Learning */}
          <div className="space-y-1.5">
            <input
              type="text"
              value={note}
              onChange={(e) => setNote(e.target.value)}
              placeholder="Optional operator note..."
              className="w-full text-xs bg-[#F8FAFC] border border-[#E2E8F0] rounded px-2.5 py-1.5 text-[#0F172A] placeholder-[#64748B] focus:outline-none focus:border-slate-400"
            />
            <button
              type="button"
              onClick={() => onFlagForActiveLearning(part.part_id, note)}
              className="w-full inline-flex items-center justify-center gap-1.5 px-3 py-1.5 rounded text-xs font-medium bg-amber-50 text-amber-800 border border-amber-200 hover:bg-amber-100 transition-colors"
            >
              <Flag className="w-3.5 h-3.5 text-[#F59E0B]" />
              <span>Flag for Active Learning</span>
            </button>
          </div>
        </div>
      </div>
    </aside>
  );
}
