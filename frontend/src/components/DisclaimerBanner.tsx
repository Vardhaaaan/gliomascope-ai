import React from 'react';
import { AlertTriangle, ShieldAlert } from 'lucide-react';
import { HealthResponse } from '../types/analysis';

export const DisclaimerBanner: React.FC<{ compact?: boolean }> = ({ compact = false }) => {
  return (
    <div
      className={`rounded-xl border border-amber-200/90 bg-amber-50/80 text-amber-950 ${
        compact ? 'px-3.5 py-2.5 text-xs' : 'px-4 py-3 text-xs sm:text-sm'
      } flex items-start gap-2.5`}
    >
      <AlertTriangle className="w-4 h-4 text-amber-600 shrink-0 mt-0.5" />
      <p className="leading-relaxed">
        <span className="font-semibold">Research &amp; Educational Prototype:</span> GliomaScope AI is an
        experimental AI research and educational tool. Its predictions and visual explanations are{' '}
        <span className="font-semibold">not a medical diagnosis</span>. Results must not be used independently
        to make medical decisions. Please consult a qualified radiologist or healthcare professional.
      </p>
    </div>
  );
};

export const ModelCheckpointBanner: React.FC<{ health: HealthResponse | null }> = ({ health }) => {
  if (!health || health.model_loaded) return null;

  return (
    <div className="rounded-2xl border border-rose-200 bg-rose-50/90 p-4 text-rose-950 shadow-sm">
      <div className="flex items-start gap-3">
        <ShieldAlert className="w-5 h-5 text-rose-600 shrink-0 mt-0.5" />
        <div className="space-y-2 text-xs sm:text-sm">
          <div className="font-semibold text-rose-900">
            Trained Checkpoint Missing: <code className="font-mono bg-rose-100 px-1.5 py-0.5 rounded">glioma_best.pt</code>
          </div>
          <p className="text-rose-800 leading-relaxed">
            {health.load_error ||
              'The trained ResNet-50 weights are not loaded on the backend. Predictions are disabled rather than simulated.'}
          </p>
          <div className="bg-slate-900 text-slate-100 rounded-xl p-3 font-mono text-xs overflow-x-auto">
            <div className="text-cyan-300 mb-1"># Export from GliomaScope_v2_Improved.ipynb in Google Colab:</div>
            <div>torch.save(model.state_dict(), &quot;glioma_best.pt&quot;)</div>
            <div className="text-slate-400 mt-1"># Place file at: {health.checkpoint_path}</div>
          </div>
        </div>
      </div>
    </div>
  );
};
