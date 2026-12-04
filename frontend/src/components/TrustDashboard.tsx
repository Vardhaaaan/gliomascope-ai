import React from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  ShieldAlert,
  ShieldCheck,
  ShieldQuestion,
} from 'lucide-react';
import { AnalysisResult, NavSection } from '../types/analysis';

interface TrustDashboardProps {
  analysis: AnalysisResult | null;
  onNavigate: (section: NavSection) => void;
}

const TRIAGE_DESCRIPTIONS = [
  {
    status: 'HIGH TRUST',
    badgeClass: 'bg-emerald-100 text-emerald-800 border-emerald-200',
    activeBorder: 'border-emerald-400 ring-2 ring-emerald-100',
    rule: '0 warning flags raised',
    desc: 'High model confidence (≥ 80%), low MC-Dropout entropy (≤ 0.35), consistent Grad-CAM++ & Occlusion maps (EAS ≥ 0.25), and positive Faithfulness Gain (≥ +0.05). Still intended for decision-support only.',
  },
  {
    status: 'REVIEW SUGGESTED',
    badgeClass: 'bg-amber-100 text-amber-800 border-amber-200',
    activeBorder: 'border-amber-400 ring-2 ring-amber-100',
    rule: 'Exactly 1 warning flag raised',
    desc: 'The primary prediction may still be informative, but one reliability criterion (confidence, entropy, explanation agreement, or faithfulness) fell below the notebook threshold. Secondary human inspection is advised.',
  },
  {
    status: 'EXPERT REVIEW REQUIRED',
    badgeClass: 'bg-rose-100 text-rose-800 border-rose-200',
    activeBorder: 'border-rose-400 ring-2 ring-rose-100',
    rule: '≥ 2 flags OR Glioma probability ≥ 25%',
    desc: 'Multiple reliability checks failed or the Glioma-sensitive safety threshold was triggered. The AI output should not be relied upon without direct specialist neuroradiology review.',
  },
];

export const TrustDashboard: React.FC<TrustDashboardProps> = ({ analysis, onNavigate }) => {
  if (!analysis) {
    return (
      <div className="clinical-card p-10 text-center space-y-3">
        <ShieldCheck className="w-10 h-10 text-slate-300 mx-auto" />
        <h2 className="text-lg font-bold text-slate-900">Trust &amp; Uncertainty Dashboard</h2>
        <p className="text-sm text-slate-500 max-w-md mx-auto">
          Analyze an MRI image to view Monte Carlo Dropout uncertainty, normalized entropy, EAS,
          Faithfulness Gain, and Trust Triage classification.
        </p>
        <button
          onClick={() => onNavigate('analyze')}
          className="px-4 py-2 rounded-xl bg-cyan-600 text-white text-sm font-semibold hover:bg-cyan-500"
        >
          Analyze MRI
        </button>
      </div>
    );
  }

  const { trust, uncertainty, explainability } = analysis;
  const t = trust.thresholds;

  const statusIcon =
    trust.status === 'HIGH TRUST' ? (
      <ShieldCheck className="w-7 h-7 text-emerald-600" />
    ) : trust.status === 'REVIEW SUGGESTED' ? (
      <ShieldQuestion className="w-7 h-7 text-amber-600" />
    ) : (
      <ShieldAlert className="w-7 h-7 text-rose-600" />
    );

  const heroStyles =
    trust.status === 'HIGH TRUST'
      ? 'border-emerald-200 bg-emerald-50/60'
      : trust.status === 'REVIEW SUGGESTED'
      ? 'border-amber-200 bg-amber-50/70'
      : 'border-rose-200 bg-rose-50/70';

  const metrics = [
    {
      label: 'Prediction Confidence',
      value: `${(analysis.confidence * 100).toFixed(1)}%`,
      threshold: `Required ≥ ${(t.min_confidence * 100).toFixed(0)}%`,
      passed: analysis.confidence >= t.min_confidence,
      progress: Math.min(100, analysis.confidence * 100),
      explain: `Mean probability from 4-view TTA + ${analysis.mc_dropout_passes} MC-Dropout passes (±${(uncertainty.predicted_class_std * 100).toFixed(1)}% std).`,
    },
    {
      label: 'Normalized Entropy',
      value: uncertainty.normalized_entropy.toFixed(3),
      threshold: `Required ≤ ${t.max_entropy.toFixed(2)}`,
      passed: uncertainty.normalized_entropy <= t.max_entropy,
      progress: Math.min(100, uncertainty.normalized_entropy * 100),
      explain: '0.000 = sharply concentrated probability; 1.000 = maximum spread across all 4 classes.',
    },
    {
      label: 'Explanation Agreement (EAS)',
      value: explainability.explanation_agreement_score.toFixed(3),
      threshold: `Required ≥ ${t.min_eas.toFixed(2)}`,
      passed: explainability.explanation_agreement_score >= t.min_eas,
      progress: Math.min(100, explainability.explanation_agreement_score * 100),
      explain: 'Intersection-over-Union of top 25% salient pixels between Grad-CAM++ and Occlusion Sensitivity.',
    },
    {
      label: 'Faithfulness Gain (FG)',
      value: `${explainability.faithfulness_gain >= 0 ? '+' : ''}${explainability.faithfulness_gain.toFixed(3)}`,
      threshold: `Required ≥ +${t.min_faithfulness_gain.toFixed(2)}`,
      passed: explainability.faithfulness_gain >= t.min_faithfulness_gain,
      progress: Math.min(100, Math.max(0, explainability.faithfulness_gain * 100)),
      explain: `Explained-region erasure drop (${explainability.explained_drop.toFixed(3)}) minus random-mask drop (${explainability.random_drop.toFixed(3)}).`,
    },
  ];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">Uncertainty &amp; Model Trust Dashboard</h1>
        <p className="text-sm text-slate-500 mt-0.5">
          Transparent reliability audit preserving exact <code className="font-mono text-xs bg-slate-100 px-1.5 py-0.5 rounded">trust_triage</code> thresholds from the notebook
        </p>
      </div>

      {/* Active Triage Banner */}
      <div className={`rounded-2xl border p-6 shadow-card ${heroStyles}`}>
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div className="flex items-start gap-3.5">
            <div className="p-2.5 rounded-xl bg-white shadow-xs">{statusIcon}</div>
            <div>
              <div className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                Trust Triage Decision
              </div>
              <div className="text-2xl font-extrabold text-slate-900 mt-0.5">{trust.status}</div>
              <p className="text-xs sm:text-sm text-slate-700 mt-1">
                {trust.flags.length === 0
                  ? 'All four reliability checks passed and Glioma escalation was not triggered.'
                  : `${trust.flags.length} warning flag${trust.flags.length > 1 ? 's' : ''} raised during model verification:`}
              </p>
            </div>
          </div>

          <div className="text-xs font-mono bg-white/90 border border-slate-200 rounded-xl px-4 py-3 space-y-1">
            <div>
              <span className="text-slate-500">MC-Dropout Passes:</span>{' '}
              <span className="font-bold text-slate-900">{analysis.mc_dropout_passes}</span>
            </div>
            <div>
              <span className="text-slate-500">Pred. Class Std:</span>{' '}
              <span className="font-bold text-slate-900">±{(uncertainty.predicted_class_std * 100).toFixed(2)}%</span>
            </div>
            <div>
              <span className="text-slate-500">Mean Class Std:</span>{' '}
              <span className="font-bold text-slate-900">±{(uncertainty.mean_std_across_classes * 100).toFixed(2)}%</span>
            </div>
          </div>
        </div>

        {trust.flags.length > 0 && (
          <div className="mt-4 flex flex-wrap gap-2">
            {trust.flags.map((flag) => (
              <span
                key={flag}
                className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-white border border-rose-200 text-rose-800 text-xs font-semibold"
              >
                <AlertTriangle className="w-3.5 h-3.5 text-rose-600" />
                {flag}
              </span>
            ))}
          </div>
        )}
      </div>

      {/* 4 Core Trust Metrics */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
        {metrics.map((m) => (
          <div key={m.label} className="clinical-card p-5 space-y-3">
            <div className="flex items-start justify-between gap-2">
              <div>
                <div className="text-sm font-bold text-slate-900">{m.label}</div>
                <div className="text-xs text-slate-500 font-mono mt-0.5">{m.threshold}</div>
              </div>
              <span
                className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-xs font-bold ${
                  m.passed ? 'bg-emerald-100 text-emerald-800' : 'bg-rose-100 text-rose-800'
                }`}
              >
                {m.passed ? (
                  <>
                    <CheckCircle2 className="w-3.5 h-3.5" /> PASS
                  </>
                ) : (
                  <>
                    <AlertTriangle className="w-3.5 h-3.5" /> FLAG
                  </>
                )}
              </span>
            </div>

            <div className="text-3xl font-extrabold font-mono text-slate-900">{m.value}</div>

            <div className="w-full h-2 rounded-full bg-slate-100 overflow-hidden">
              <div
                className={`h-full rounded-full ${m.passed ? 'bg-teal-500' : 'bg-rose-500'}`}
                style={{ width: `${Math.max(4, m.progress)}%` }}
              />
            </div>

            <p className="text-xs text-slate-600 leading-relaxed">{m.explain}</p>
          </div>
        ))}
      </div>

      {/* Three Trust Categories Explained */}
      <div className="clinical-card p-6 space-y-4">
        <h2 className="text-base font-bold text-slate-900">Trust Triage Categories Explained</h2>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {TRIAGE_DESCRIPTIONS.map((item) => {
            const isCurrent = trust.status === item.status;
            return (
              <div
                key={item.status}
                className={`rounded-2xl border p-4 space-y-2 transition-all ${
                  isCurrent ? item.activeBorder + ' bg-white' : 'border-slate-200 bg-slate-50/70 opacity-85'
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className={`px-2.5 py-0.5 rounded-full text-[11px] font-bold border ${item.badgeClass}`}>
                    {item.status}
                  </span>
                  {isCurrent && (
                    <span className="text-[10px] font-bold uppercase tracking-wider text-cyan-700">Current</span>
                  )}
                </div>
                <div className="text-xs font-mono font-semibold text-slate-700">{item.rule}</div>
                <p className="text-xs text-slate-600 leading-relaxed">{item.desc}</p>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
};
