import React from 'react';
import { motion } from 'framer-motion';
import {
  ArrowRight,
  Bot,
  Brain,
  Cpu,
  Eye,
  FileText,
  Layers,
  ShieldCheck,
  Sparkles,
  UploadCloud,
} from 'lucide-react';
import { NavSection } from '../types/analysis';
import { DisclaimerBanner } from './DisclaimerBanner';

interface LandingOverviewProps {
  onNavigate: (section: NavSection) => void;
}

const PIPELINE_STEPS = [
  {
    step: '01',
    title: 'CropBrain & 224×224',
    desc: 'Removes dark outer borders, squares the brain slice, and normalizes with ImageNet statistics.',
  },
  {
    step: '02',
    title: 'ResNet-50 + 4-View TTA',
    desc: 'Evaluates original, mirrored, and shifted views for stable 4-class classification.',
  },
  {
    step: '03',
    title: '30× MC-Dropout',
    desc: 'Measures prediction variance (±std) and normalized entropy across 30 stochastic passes.',
  },
  {
    step: '04',
    title: 'Grad-CAM++ & Occlusion',
    desc: 'Produces dual gradient and hide-and-see saliency maps with region localization.',
  },
  {
    step: '05',
    title: 'EAS, Faithfulness & Triage',
    desc: 'Checks XAI agreement, erasure faithfulness, and glioma-sensitive escalation thresholds.',
  },
];

const FEATURES = [
  {
    icon: Brain,
    title: '4-Class MRI Classification',
    desc: 'Distinguishes Glioma, Meningioma, Pituitary tumors, and No Tumor with Glioma-sensitive safety escalation at ≥ 25% probability.',
    accent: 'text-cyan-700 bg-cyan-50',
  },
  {
    icon: Eye,
    title: 'Dual-Method Explainable AI',
    desc: 'Combines closed-form Grad-CAM++ with gradient-free Occlusion Sensitivity, plus interactive zoom and side-by-side comparison.',
    accent: 'text-teal-700 bg-teal-50',
  },
  {
    icon: ShieldCheck,
    title: 'Quantitative Trust Engine',
    desc: 'Validates predictions via MC-Dropout entropy, Explanation Agreement Score (EAS), Faithfulness Gain, and transparent 3-tier Trust Triage.',
    accent: 'text-indigo-700 bg-indigo-50',
  },
  {
    icon: Bot,
    title: 'Context-Aware Gemini Assistant',
    desc: 'RAG-grounded medical education assistant that explains your active MRI result, heatmaps, trust flags, and neuro-oncology terms.',
    accent: 'text-sky-700 bg-sky-50',
  },
  {
    icon: FileText,
    title: 'Clinical-Style PDF Reports',
    desc: 'Generates downloadable academic PDF reports containing MRI overlays, probability distributions, trust metrics, and safety disclaimers.',
    accent: 'text-emerald-700 bg-emerald-50',
  },
  {
    icon: Layers,
    title: 'Ephemeral Session History',
    desc: 'Switch seamlessly between scans analyzed in your browser session without permanently storing medical images on disk.',
    accent: 'text-slate-700 bg-slate-100',
  },
];

export const LandingOverview: React.FC<LandingOverviewProps> = ({ onNavigate }) => {
  return (
    <div className="space-y-6">
      {/* Hero Banner */}
      <motion.section
        initial={{ opacity: 0, y: 12 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.35 }}
        className="relative overflow-hidden rounded-3xl bg-gradient-to-br from-navy-900 via-[#0C2240] to-[#0B4A6F] text-white p-7 sm:p-10 shadow-elevated"
      >
        <div className="absolute -right-24 -top-24 w-80 h-80 rounded-full bg-cyan-400/15 blur-3xl pointer-events-none" />
        <div className="absolute -left-16 -bottom-24 w-72 h-72 rounded-full bg-teal-400/10 blur-3xl pointer-events-none" />

        <div className="relative z-10 max-w-3xl space-y-5">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-white/10 border border-white/15 text-cyan-200 text-xs font-medium backdrop-blur-sm">
            <Sparkles className="w-3.5 h-3.5" />
            Interpretable Brain MRI Decision-Support &amp; Educational Platform
          </div>

          <h1 className="text-3xl sm:text-4xl lg:text-5xl font-extrabold tracking-tight leading-tight">
            GliomaScope <span className="text-cyan-300">AI</span>
          </h1>

          <p className="text-lg sm:text-xl font-medium text-cyan-100/95">
            &ldquo;Understand Brain MRI Through Explainable Artificial Intelligence.&rdquo;
          </p>

          <p className="text-sm sm:text-base text-slate-300 leading-relaxed max-w-2xl">
            GliomaScope AI pairs a fine-tuned ResNet-50 classifier with Monte Carlo Dropout uncertainty,
            dual Explainable AI heatmaps (Grad-CAM++ &amp; Occlusion Sensitivity), quantitative explanation
            auditing, and a Gemini-powered educational assistant—turning complex deep learning outputs into
            transparent, human-understandable insights.
          </p>

          <div className="flex flex-wrap items-center gap-3 pt-2">
            <button
              onClick={() => onNavigate('analyze')}
              className="inline-flex items-center gap-2 px-5 py-3 rounded-xl bg-gradient-to-r from-cyan-500 to-teal-500 hover:from-cyan-400 hover:to-teal-400 text-slate-950 font-semibold text-sm shadow-lg shadow-cyan-950/30 transition-all"
            >
              <UploadCloud className="w-4 h-4" />
              Start MRI Analysis
              <ArrowRight className="w-4 h-4" />
            </button>

            <button
              onClick={() => onNavigate('assistant')}
              className="inline-flex items-center gap-2 px-5 py-3 rounded-xl bg-white/10 hover:bg-white/15 border border-white/20 text-white font-semibold text-sm backdrop-blur-sm transition-all"
            >
              <Bot className="w-4 h-4 text-cyan-300" />
              Ask AI Assistant
            </button>
          </div>
        </div>
      </motion.section>

      <DisclaimerBanner />

      {/* How the Pipeline Works */}
      <section className="clinical-card p-6 sm:p-7">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 mb-5">
          <div>
            <h2 className="text-lg font-bold text-slate-900 flex items-center gap-2">
              <Cpu className="w-5 h-5 text-cyan-600" />
              How GliomaScope AI Works
            </h2>
            <p className="text-xs sm:text-sm text-slate-500 mt-0.5">
              End-to-end inference pipeline preserved directly from <code className="font-mono text-xs bg-slate-100 px-1.5 py-0.5 rounded">GliomaScope_v2_Improved.ipynb</code>
            </p>
          </div>
          <button
            onClick={() => onNavigate('about')}
            className="text-xs font-semibold text-cyan-700 hover:text-cyan-800 inline-flex items-center gap-1 self-start sm:self-auto"
          >
            Technical Methodology <ArrowRight className="w-3.5 h-3.5" />
          </button>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-5 gap-3">
          {PIPELINE_STEPS.map((item) => (
            <div
              key={item.step}
              className="rounded-xl border border-slate-200/80 bg-slate-50/70 p-4 flex flex-col justify-between hover:border-cyan-300/80 transition-colors"
            >
              <div>
                <div className="text-xs font-mono font-bold text-cyan-700 mb-1.5">STEP {item.step}</div>
                <div className="font-semibold text-sm text-slate-900 mb-1">{item.title}</div>
                <p className="text-xs text-slate-600 leading-relaxed">{item.desc}</p>
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* Key Capabilities Grid */}
      <section className="space-y-3">
        <h2 className="text-lg font-bold text-slate-900 px-1">Core Capabilities &amp; AI Technology</h2>
        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
          {FEATURES.map((feat) => {
            const Icon = feat.icon;
            return (
              <div key={feat.title} className="clinical-card p-5 hover:shadow-elevated transition-shadow">
                <div className={`w-10 h-10 rounded-xl ${feat.accent} flex items-center justify-center mb-3.5`}>
                  <Icon className="w-5 h-5" />
                </div>
                <h3 className="font-bold text-slate-900 text-sm mb-1.5">{feat.title}</h3>
                <p className="text-xs sm:text-sm text-slate-600 leading-relaxed">{feat.desc}</p>
              </div>
            );
          })}
        </div>
      </section>
    </div>
  );
};
