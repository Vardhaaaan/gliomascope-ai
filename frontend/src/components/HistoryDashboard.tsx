import React from 'react';
import {
  Clock,
  Download,
  ExternalLink,
  History,
  Lock,
  Trash2,
} from 'lucide-react';
import { getReportDownloadUrl } from '../api/client';
import { HistoryItem, NavSection } from '../types/analysis';

interface HistoryDashboardProps {
  items: HistoryItem[];
  activeAnalysisId: string | null;
  onReopen: (analysisId: string) => void;
  onDelete: (analysisId: string) => void;
  onNavigate: (section: NavSection) => void;
}

export const HistoryDashboard: React.FC<HistoryDashboardProps> = ({
  items,
  activeAnalysisId,
  onReopen,
  onDelete,
  onNavigate,
}) => {
  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Session Analysis History</h1>
          <p className="text-sm text-slate-500 mt-0.5">
            Reopen any scan from this session to restore its visualizations, trust metrics, PDF export, and isolated AI Assistant context.
          </p>
        </div>
        <div className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-teal-50 border border-teal-200 text-teal-800 text-xs font-medium self-start sm:self-auto">
          <Lock className="w-3.5 h-3.5" />
          Ephemeral session memory only (no disk storage)
        </div>
      </div>

      {items.length === 0 ? (
        <div className="clinical-card p-10 text-center space-y-3">
          <History className="w-10 h-10 text-slate-300 mx-auto" />
          <h2 className="text-lg font-bold text-slate-900">No Scans Analyzed in This Session</h2>
          <p className="text-sm text-slate-500 max-w-md mx-auto">
            Uploaded brain MRIs appear here temporarily for your active browser session so you can compare results or export PDFs.
          </p>
          <button
            onClick={() => onNavigate('analyze')}
            className="px-4 py-2 rounded-xl bg-cyan-600 text-white text-sm font-semibold hover:bg-cyan-500"
          >
            Analyze First MRI
          </button>
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
          {items.map((item) => {
            const isActive = item.analysis_id === activeAnalysisId;
            const badgeClass =
              item.trust_color === 'green'
                ? 'bg-emerald-100 text-emerald-800'
                : item.trust_color === 'orange'
                ? 'bg-amber-100 text-amber-800'
                : 'bg-rose-100 text-rose-800';

            return (
              <div
                key={item.analysis_id}
                className={`clinical-card p-4 flex flex-col justify-between space-y-4 transition-all ${
                  isActive ? 'ring-2 ring-cyan-500 border-cyan-300' : ''
                }`}
              >
                <div className="flex items-start gap-3.5">
                  <img
                    src={item.thumbnail}
                    alt={item.filename}
                    className="w-16 h-16 rounded-xl object-cover bg-slate-950 border border-slate-200 shrink-0"
                  />
                  <div className="min-w-0 flex-1 space-y-1">
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-bold text-sm text-slate-900 truncate">{item.filename}</span>
                      {isActive && (
                        <span className="text-[10px] font-bold px-2 py-0.5 rounded-full bg-cyan-100 text-cyan-800 shrink-0">
                          ACTIVE
                        </span>
                      )}
                    </div>
                    <div className="text-xs font-semibold text-cyan-700">
                      {item.predicted_label} • {(item.confidence * 100).toFixed(1)}% score
                    </div>
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className={`px-2 py-0.5 rounded-full text-[10px] font-bold ${badgeClass}`}>
                        {item.trust_status}
                      </span>
                      {item.glioma_not_excluded && (
                        <span className="px-2 py-0.5 rounded-full text-[10px] font-bold bg-rose-100 text-rose-800">
                          GLIOMA NOT EXCLUDED
                        </span>
                      )}
                    </div>
                    <div className="text-[11px] text-slate-400 flex items-center gap-1 pt-0.5">
                      <Clock className="w-3 h-3" />
                      {item.created_at}
                    </div>
                  </div>
                </div>

                <div className="flex items-center justify-between gap-2 pt-2 border-t border-slate-100">
                  <button
                    onClick={() => onReopen(item.analysis_id)}
                    className="flex-1 inline-flex items-center justify-center gap-1.5 px-3 py-2 rounded-xl bg-slate-900 hover:bg-slate-800 text-white text-xs font-semibold transition-colors"
                  >
                    <ExternalLink className="w-3.5 h-3.5" />
                    Reopen Analysis
                  </button>
                  <a
                    href={getReportDownloadUrl(item.analysis_id)}
                    target="_blank"
                    rel="noreferrer"
                    className="p-2 rounded-xl border border-slate-200 hover:bg-slate-50 text-slate-700"
                    title="Download PDF Report"
                  >
                    <Download className="w-4 h-4" />
                  </a>
                  <button
                    onClick={() => onDelete(item.analysis_id)}
                    className="p-2 rounded-xl border border-slate-200 hover:bg-rose-50 hover:border-rose-200 text-slate-500 hover:text-rose-600"
                    title="Delete from session history"
                  >
                    <Trash2 className="w-4 h-4" />
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};
