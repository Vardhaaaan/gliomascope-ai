import React from 'react';
import {
  Activity,
  BarChart3,
  Bot,
  Brain,
  Eye,
  History,
  Home,
  Info,
  ShieldCheck,
  UploadCloud,
  X,
} from 'lucide-react';
import { AnalysisResult, HealthResponse, NavSection } from '../types/analysis';

interface SidebarProps {
  activeSection: NavSection;
  onSelect: (section: NavSection) => void;
  activeAnalysis: AnalysisResult | null;
  health: HealthResponse | null;
  mobileOpen: boolean;
  onCloseMobile: () => void;
}

const NAV_ITEMS: { id: NavSection; label: string; icon: React.FC<{ className?: string }> }[] = [
  { id: 'overview', label: 'Overview', icon: Home },
  { id: 'analyze', label: 'MRI Analysis', icon: UploadCloud },
  { id: 'results', label: 'Analysis Results', icon: BarChart3 },
  { id: 'xai', label: 'Explainable AI', icon: Eye },
  { id: 'trust', label: 'Trust Dashboard', icon: ShieldCheck },
  { id: 'assistant', label: 'AI Assistant', icon: Bot },
  { id: 'history', label: 'Analysis History', icon: History },
  { id: 'about', label: 'About Project', icon: Info },
];

export const Sidebar: React.FC<SidebarProps> = ({
  activeSection,
  onSelect,
  activeAnalysis,
  health,
  mobileOpen,
  onCloseMobile,
}) => {
  const content = (
    <div className="flex flex-col h-full bg-white border-r border-slate-200/90 w-72">
      {/* Brand Header */}
      <div className="px-5 py-5 border-b border-slate-100 flex items-center justify-between">
        <button
          onClick={() => {
            onSelect('overview');
            onCloseMobile();
          }}
          className="flex items-center gap-3 text-left group"
        >
          <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-cyan-600 to-teal-600 text-white flex items-center justify-center shadow-sm group-hover:scale-105 transition-transform">
            <Brain className="w-5 h-5" />
          </div>
          <div>
            <div className="font-bold text-slate-900 tracking-tight text-base leading-tight">
              GliomaScope <span className="text-cyan-600">AI</span>
            </div>
            <div className="text-[11px] font-medium text-slate-500">Explainable Neuro-MRI</div>
          </div>
        </button>
        <button
          onClick={onCloseMobile}
          className="lg:hidden p-1.5 rounded-lg text-slate-500 hover:bg-slate-100"
          aria-label="Close navigation"
        >
          <X className="w-5 h-5" />
        </button>
      </div>

      {/* Navigation Links */}
      <nav className="flex-1 px-3 py-4 space-y-1 overflow-y-auto">
        <div className="px-3 pb-2 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
          Clinical AI Workspace
        </div>
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const isActive = activeSection === item.id;
          const requiresScan = item.id === 'results' || item.id === 'xai' || item.id === 'trust';
          const disabledHint = requiresScan && !activeAnalysis;

          return (
            <button
              key={item.id}
              onClick={() => {
                onSelect(item.id);
                onCloseMobile();
              }}
              className={`w-full flex items-center justify-between px-3.5 py-2.5 rounded-xl text-sm font-medium transition-all ${
                isActive
                  ? 'bg-gradient-to-r from-cyan-50 to-teal-50 text-cyan-800 border border-cyan-200/70 shadow-sm'
                  : 'text-slate-600 hover:bg-slate-50 hover:text-slate-900 border border-transparent'
              }`}
            >
              <span className="flex items-center gap-3">
                <Icon
                  className={`w-4 h-4 ${
                    isActive ? 'text-cyan-600' : disabledHint ? 'text-slate-300' : 'text-slate-400'
                  }`}
                />
                <span>{item.label}</span>
              </span>
              {item.id === 'assistant' && (
                <span className="text-[10px] font-semibold px-1.5 py-0.5 rounded-full bg-teal-100 text-teal-800">
                  Gemini
                </span>
              )}
              {requiresScan && activeAnalysis && (
                <span className="w-1.5 h-1.5 rounded-full bg-cyan-500" />
              )}
            </button>
          );
        })}
      </nav>

      {/* Active Scan Summary & Backend Health */}
      <div className="p-4 border-t border-slate-100 space-y-3 bg-slate-50/70">
        {activeAnalysis ? (
          <div className="rounded-xl bg-white border border-slate-200 p-3 shadow-sm">
            <div className="flex items-center justify-between text-[11px] text-slate-500 mb-1">
              <span className="font-semibold uppercase tracking-wide">Active MRI Scan</span>
              <span className="font-mono text-slate-400">#{activeAnalysis.analysis_id.slice(0, 6)}</span>
            </div>
            <div className="text-xs font-semibold text-slate-900 truncate">{activeAnalysis.filename}</div>
            <div className="mt-1.5 flex items-center justify-between gap-2">
              <span className="text-xs font-medium text-cyan-700">
                {activeAnalysis.predicted_label} ({(activeAnalysis.confidence * 100).toFixed(1)}%)
              </span>
              <span
                className={`text-[10px] font-bold px-2 py-0.5 rounded-full ${
                  activeAnalysis.trust.color === 'green'
                    ? 'bg-emerald-100 text-emerald-800'
                    : activeAnalysis.trust.color === 'orange'
                    ? 'bg-amber-100 text-amber-800'
                    : 'bg-rose-100 text-rose-800'
                }`}
              >
                {activeAnalysis.trust.status === 'HIGH TRUST'
                  ? 'HIGH TRUST'
                  : activeAnalysis.trust.status === 'REVIEW SUGGESTED'
                  ? 'REVIEW'
                  : 'EXPERT'}
              </span>
            </div>
          </div>
        ) : (
          <div className="rounded-xl bg-white border border-dashed border-slate-200 p-3 text-xs text-slate-500">
            No MRI loaded yet. Upload a scan in <span className="font-medium text-slate-700">MRI Analysis</span>.
          </div>
        )}

        <div className="flex items-center justify-between text-[11px] text-slate-500 px-1">
          <span className="flex items-center gap-1.5">
            <Activity
              className={`w-3.5 h-3.5 ${
                health?.model_loaded ? 'text-emerald-500' : 'text-amber-500'
              }`}
            />
            {health ? (health.model_loaded ? `Model Ready (${health.device})` : 'Checkpoint Needed') : 'Connecting...'}
          </span>
          <span className="font-mono text-[10px] text-slate-400">ResNet-50 v2</span>
        </div>
      </div>
    </div>
  );

  return (
    <>
      <aside className="hidden lg:block shrink-0 h-screen sticky top-0">{content}</aside>
      {mobileOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <div className="fixed inset-0 bg-slate-900/40 backdrop-blur-xs" onClick={onCloseMobile} />
          <div className="relative z-10 h-full">{content}</div>
        </div>
      )}
    </>
  );
};
