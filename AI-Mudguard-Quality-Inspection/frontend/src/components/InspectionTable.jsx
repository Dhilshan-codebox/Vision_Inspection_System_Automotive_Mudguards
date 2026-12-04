import React, { useState } from 'react';
import { Search, ArrowUpRight } from 'lucide-react';

export function InspectionTable({ parts, onSelectPart }) {
  const [search, setSearch] = useState('');
  const [filter, setFilter] = useState('ALL');

  const filtered = parts.filter((p) => {
    const matchesSearch =
      !search.trim() || p.part_id.toLowerCase().includes(search.trim().toLowerCase());

    if (!matchesSearch) return false;
    if (filter === 'PASSED') return p.decision === 'PASS';
    if (filter === 'DEFECTIVE') return p.decision === 'FAIL';
    if (filter === 'FLAGGED') return p.flagged_for_al || p.decision === 'REVIEW';
    return true;
  });

  const renderVerdictBadge = (part) => {
    if (part.decision === 'PASS') {
      return (
        <span className="inline-flex items-center px-2 py-0.5 rounded border text-[11px] font-mono font-medium bg-emerald-50 text-[#10B981] border-emerald-200">
          PASS ({part.fused_label})
        </span>
      );
    }
    if (part.decision === 'REVIEW') {
      return (
        <span className="inline-flex items-center px-2 py-0.5 rounded border text-[11px] font-mono font-medium bg-amber-50 text-[#F59E0B] border-amber-200">
          REVIEW ({part.fused_label})
        </span>
      );
    }
    return (
      <span className="inline-flex items-center px-2 py-0.5 rounded border text-[11px] font-mono font-medium bg-rose-50 text-[#E11D48] border-rose-200">
        REJECT ({part.fused_label})
      </span>
    );
  };

  return (
    <div className="space-y-4">
      {/* Toolbar */}
      <div className="bg-white border border-[#E2E8F0] rounded-md p-3.5 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div className="relative w-full sm:max-w-xs">
          <Search className="w-3.5 h-3.5 text-[#64748B] absolute left-3 top-1/2 -translate-y-1/2" />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search by part_id (e.g. PART-0014)..."
            className="w-full text-xs font-mono bg-[#F8FAFC] border border-[#E2E8F0] rounded pl-8 pr-3 py-1.5 text-[#0F172A] placeholder-[#64748B] focus:outline-none focus:border-slate-400"
          />
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {[
            { id: 'ALL', label: 'All' },
            { id: 'PASSED', label: 'Passed' },
            { id: 'DEFECTIVE', label: 'Defective' },
            { id: 'FLAGGED', label: 'Flagged' },
          ].map((pill) => (
            <button
              key={pill.id}
              type="button"
              onClick={() => setFilter(pill.id)}
              className={`px-3 py-1 rounded text-xs font-medium border transition-colors ${
                filter === pill.id
                  ? 'bg-[#0F172A] text-white border-[#0F172A]'
                  : 'bg-[#F8FAFC] text-[#64748B] border-[#E2E8F0] hover:text-[#0F172A]'
              }`}
            >
              {pill.label}
            </button>
          ))}
        </div>
      </div>

      {/* Audit Table */}
      <div className="bg-white border border-[#E2E8F0] rounded-md overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs border-collapse">
            <thead>
              <tr className="border-b border-[#E2E8F0] bg-[#F8FAFC] text-[11px] font-semibold uppercase tracking-wider text-[#64748B]">
                <th className="py-2.5 px-4">Part ID</th>
                <th className="py-2.5 px-4">Timestamp</th>
                <th className="py-2.5 px-4">Fused Verdict</th>
                <th className="py-2.5 px-4">Severity</th>
                <th className="py-2.5 px-4 text-right">Confidence</th>
                <th className="py-2.5 px-4 text-right">Latency (ms)</th>
                <th className="py-2.5 px-4">Review Status</th>
                <th className="py-2.5 px-4 text-right">Load</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#E2E8F0]">
              {filtered.map((part) => (
                <tr
                  key={part.part_id}
                  onClick={() => onSelectPart(part.part_id)}
                  className="hover:bg-slate-50 cursor-pointer transition-colors"
                >
                  <td className="py-3 px-4 font-mono font-semibold text-[#0F172A]">
                    {part.part_id}
                  </td>
                  <td className="py-3 px-4 font-mono text-[#64748B] tabular-nums">
                    {new Date(part.timestamp).toLocaleTimeString([], {
                      hour: '2-digit',
                      minute: '2-digit',
                      second: '2-digit',
                    })}
                  </td>
                  <td className="py-3 px-4">{renderVerdictBadge(part)}</td>
                  <td className="py-3 px-4 font-mono capitalize text-[#0F172A]">
                    {part.severity}
                  </td>
                  <td className="py-3 px-4 text-right font-mono tabular-nums font-medium text-[#0F172A]">
                    {(part.confidence * 100).toFixed(1)}%
                  </td>
                  <td className="py-3 px-4 text-right font-mono tabular-nums text-[#64748B]">
                    {part.latency_ms.toFixed(1)}
                  </td>
                  <td className="py-3 px-4">
                    <span className="font-mono text-[11px] text-[#64748B]">
                      {part.review_status}
                    </span>
                  </td>
                  <td className="py-3 px-4 text-right">
                    <span className="inline-flex items-center gap-1 text-xs font-medium text-[#0F172A]">
                      Inspect <ArrowUpRight className="w-3.5 h-3.5" />
                    </span>
                  </td>
                </tr>
              ))}
              {filtered.length === 0 && (
                <tr>
                  <td colSpan={8} className="py-10 text-center text-xs text-[#64748B]">
                    No inspected mudguards match the current filter.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
