import React from 'react';
import {
  AlertOctagon,
  BarChart3,
  Bot,
  Download,
  Eye,
  Info,
  ShieldAlert,
  ShieldCheck,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ErrorBar,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { getReportDownloadUrl } from '../api/client';
import { AnalysisResult, NavSection } from '../types/analysis';
import { DisclaimerBanner } from './DisclaimerBanner';

interface ResultsDashboardProps {
  analysis: AnalysisResult | null;
  onNavigate: (section: NavSection) => void;
}

export const ResultsDashboard: React.FC<ResultsDashboardProps> = ({ analysis, onNavigate }) => {
  if (!analysis) {
    return (
      <div className="clinical-card p-10 text-center space-y-3">
        <BarChart3 className="w-10 h-10 text-slate-300 mx-auto" />
        <h2 className="text-lg font-bold text-slate-900">No Analysis Results Yet</h2>
        <p className="text-sm text-slate-500 max-w-md mx-auto">
          Upload a brain MRI image in the MRI Analysis tab to view classification probabilities,
          glioma risk escalation, and trust metrics.
        </p>
        <button
          onClick={() => onNavigate('analyze')}
          className="px-4 py-2 rounded-xl bg-cyan-600 text-white text-sm font-semibold hover:bg-cyan-500"
        >
          Go to MRI Analysis
        </button>
      </div>
    );
  }

  const chartData = analysis.class_probabilities.map((cp) => ({
    name: cp.class_name,
    probabilityPct: Number((cp.probability * 100).toFixed(2)),
    stdPct: Number((cp.std * 100).toFixed(2)),
    isPredicted: cp.is_predicted,
    isGlioma: cp.is_glioma,
  }));

  const trustBadgeStyle =
    analysis.trust.color === 'green'
      ? 'bg-emerald-100 text-emerald-800 border-emerald-200'
      : analysis.trust.color === 'orange'
      ? 'bg-amber-100 text-amber-800 border-amber-200'
      : 'bg-rose-100 text-rose-800 border-rose-200';

  return (
    <div className="space-y-6">
      {/* Top Action Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h1 className="text-2xl font-bold text-slate-900">Prediction &amp; Classification Dashboard</h1>
            <span className={`px-2.5 py-0.5 rounded-full text-xs font-bold border ${trustBadgeStyle}`}>
              {analysis.trust.status}
            </span>
          </div>
          <p className="text-xs sm:text-sm text-slate-500 mt-1">
            Scan: <span className="font-medium text-slate-700">{analysis.filename}</span> • ID:{' '}
            <span className="font-mono">{analysis.analysis_id}</span> • {analysis.inference_time_ms} ms ({analysis.device_used})
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <button
            onClick={() => onNavigate('xai')}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl border border-slate-200 bg-white hover:bg-slate-50 text-xs font-semibold text-slate-700"
          >
            <Eye className="w-4 h-4 text-cyan-600" />
            Explainable AI
          </button>
          <button
            onClick={() => onNavigate('assistant')}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl border border-cyan-200 bg-cyan-50 hover:bg-cyan-100 text-xs font-semibold text-cyan-800"
          >
            <Bot className="w-4 h-4" />
            Explain with AI Assistant
          </button>
          <a
            href={getReportDownloadUrl(analysis.analysis_id)}
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-slate-900 hover:bg-slate-800 text-xs font-semibold text-white"
          >
            <Download className="w-4 h-4" />
            Download PDF Report
          </a>
        </div>
      </div>

      {/* Glioma-Not-Excluded Warning */}
      {analysis.glioma_not_excluded && (
        <div className="rounded-2xl border-2 border-rose-300 bg-rose-50 p-4 sm:p-5 flex items-start gap-3.5 shadow-sm">
          <AlertOctagon className="w-6 h-6 text-rose-600 shrink-0 mt-0.5" />
          <div className="space-y-1">
            <div className="font-bold text-rose-900 text-sm sm:text-base">
              GLIOMA NOT EXCLUDED — Safety Escalation Triggered
            </div>
            <p className="text-xs sm:text-sm text-rose-800 leading-relaxed">
              Although the highest-scoring category is <span className="font-semibold">{analysis.predicted_label}</span>,
              the model assigned a Glioma probability of{' '}
              <span className="font-bold">{(analysis.glioma_probability * 100).toFixed(1)}%</span>, which meets or
              exceeds the validation-tuned safety threshold ({(analysis.glioma_threshold * 100).toFixed(0)}%).
              Per the notebook&apos;s glioma-sensitive safety rule, this case is escalated to{' '}
              <span className="font-bold">EXPERT REVIEW REQUIRED</span>.
            </p>
          </div>
        </div>
      )}

      {/* KPI Summary Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <div className="clinical-card p-5">
          <div className="text-xs font-semibold uppercase tracking-wide text-slate-400">Predicted Category</div>
          <div className="mt-2 text-2xl font-extrabold text-slate-900">{analysis.predicted_label}</div>
          <div className="mt-1 text-xs font-medium text-cyan-700">{analysis.verdict}</div>
        </div>

        <div className="clinical-card p-5">
          <div className="text-xs font-semibold uppercase tracking-wide text-slate-400 flex items-center justify-between">
            <span>Model Confidence</span>
            <span className="text-[10px] font-mono bg-slate-100 text-slate-600 px-1.5 py-0.5 rounded">
              T={analysis.mc_dropout_passes}
            </span>
          </div>
          <div className="mt-2 text-2xl font-extrabold text-cyan-700">
            {(analysis.confidence * 100).toFixed(1)}%
          </div>
          <div className="mt-1 text-[11px] text-slate-500">
            MC-Dropout softmax score (±{(analysis.uncertainty.predicted_class_std * 100).toFixed(1)}%), not clinical certainty
          </div>
        </div>

        <div className="clinical-card p-5">
          <div className="text-xs font-semibold uppercase tracking-wide text-slate-400">Overall Tumor Prob.</div>
          <div className="mt-2 text-2xl font-extrabold text-slate-900">
            {(analysis.tumor_probability * 100).toFixed(1)}%
          </div>
          <div className="mt-1 text-[11px] text-slate-500">Computed as 1 − P(No Tumor) across 4 TTA views</div>
        </div>

        <div className="clinical-card p-5">
          <div className="text-xs font-semibold uppercase tracking-wide text-slate-400">Glioma Probability</div>
          <div
            className={`mt-2 text-2xl font-extrabold ${
              analysis.glioma_probability >= analysis.glioma_threshold ? 'text-rose-600' : 'text-slate-900'
            }`}
          >
            {(analysis.glioma_probability * 100).toFixed(1)}%
          </div>
          <div className="mt-1 text-[11px] text-slate-500">
            Escalation threshold: {(analysis.glioma_threshold * 100).toFixed(0)}%
          </div>
        </div>
      </div>

      {/* Probability Distribution Chart & Table */}
      <div className="grid grid-cols-1 lg:grid-cols-5 gap-6">
        <div className="lg:col-span-3 clinical-card p-6">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h2 className="text-base font-bold text-slate-900">4-Class Probability Distribution</h2>
              <p className="text-xs text-slate-500">
                Mean probability (%) with ±1 standard deviation across {analysis.mc_dropout_passes} MC-Dropout passes
              </p>
            </div>
          </div>

          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData} layout="vertical" margin={{ top: 6, right: 24, left: 16, bottom: 6 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" horizontal={false} />
                <XAxis type="number" domain={[0, 100]} unit="%" tick={{ fontSize: 12, fill: '#475569' }} />
                <YAxis type="category" dataKey="name" width={92} tick={{ fontSize: 12, fontWeight: 600, fill: '#0F172A' }} />
                <Tooltip
                  formatter={(value: number, _name: string, item: { payload?: { stdPct?: number } }) => [
                    `${value.toFixed(2)}% (±${item?.payload?.stdPct?.toFixed(2) ?? '0.00'}%)`,
                    'Model Probability',
                  ]}
                  contentStyle={{ borderRadius: '12px', borderColor: '#E2E8F0', fontSize: '12px' }}
                />
                <Bar dataKey="probabilityPct" radius={[0, 8, 8, 0]} barSize={28}>
                  {chartData.map((entry) => (
                    <Cell
                      key={entry.name}
                      fill={entry.isGlioma ? '#E11D48' : entry.isPredicted ? '#0891B2' : '#64748B'}
                    />
                  ))}
                  <ErrorBar dataKey="stdPct" width={4} strokeWidth={2} stroke="#0F172A" />
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div className="mt-3 flex items-start gap-2 text-xs text-slate-500 bg-slate-50 rounded-xl p-3">
            <Info className="w-4 h-4 text-cyan-600 shrink-0 mt-0.5" />
            <span>
              Model confidence reflects how closely the 224×224 cropped slice resembles patterns in the Kaggle training
              classes—never interpret it as the clinical probability that a patient has a disease.
            </span>
          </div>
        </div>

        {/* Detailed Breakdown & Trust Summary */}
        <div className="lg:col-span-2 clinical-card p-6 flex flex-col justify-between space-y-5">
          <div>
            <h2 className="text-base font-bold text-slate-900 mb-3">Class Breakdown</h2>
            <div className="space-y-3">
              {analysis.class_probabilities.map((cp) => (
                <div key={cp.class_key} className="space-y-1">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-semibold text-slate-800 flex items-center gap-1.5">
                      {cp.class_name}
                      {cp.is_predicted && (
                        <span className="px-1.5 py-0.5 rounded bg-cyan-100 text-cyan-800 text-[10px] font-bold">
                          TOP
                        </span>
                      )}
                    </span>
                    <span className="font-mono text-slate-700">
                      {(cp.probability * 100).toFixed(1)}% <span className="text-slate-400">±{(cp.std * 100).toFixed(1)}%</span>
                    </span>
                  </div>
                  <div className="w-full h-2 rounded-full bg-slate-100 overflow-hidden">
                    <div
                      className={`h-full rounded-full ${
                        cp.is_glioma ? 'bg-rose-500' : cp.is_predicted ? 'bg-cyan-600' : 'bg-slate-400'
                      }`}
                      style={{ width: `${Math.min(100, Math.max(2, cp.probability * 100))}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-xs font-bold text-slate-700 flex items-center gap-1.5">
                {analysis.trust.color === 'green' ? (
                  <ShieldCheck className="w-4 h-4 text-emerald-600" />
                ) : (
                  <ShieldAlert className="w-4 h-4 text-amber-600" />
                )}
                Trust Triage Summary
              </span>
              <button
                onClick={() => onNavigate('trust')}
                className="text-xs font-semibold text-cyan-700 hover:underline"
              >
                Inspect Trust Engine →
              </button>
            </div>
            <div className="text-xs text-slate-600">
              Status: <span className="font-semibold text-slate-900">{analysis.trust.status}</span>
            </div>
            {analysis.trust.flags.length > 0 ? (
              <ul className="text-xs text-rose-700 list-disc pl-4 space-y-0.5">
                {analysis.trust.flags.map((f) => (
                  <li key={f}>{f}</li>
                ))}
              </ul>
            ) : (
              <p className="text-xs text-emerald-700">All confidence, entropy, EAS, and faithfulness checks passed.</p>
            )}
          </div>
        </div>
      </div>

      <DisclaimerBanner compact />
    </div>
  );
};
