import React from 'react';
import { BookOpen, Cpu, FileCode2, ShieldAlert } from 'lucide-react';
import { HealthResponse } from '../types/analysis';
import { DisclaimerBanner } from './DisclaimerBanner';

interface AboutProjectProps {
  health: HealthResponse | null;
}

export const AboutProject: React.FC<AboutProjectProps> = ({ health }) => {
  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">About GliomaScope AI</h1>
        <p className="text-sm text-slate-500 mt-0.5">
          Preserved deep learning methodology, explainability formulas, and checkpoint deployment setup
        </p>
      </div>

      <DisclaimerBanner />

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Preserved Model Architecture */}
        <div className="clinical-card p-6 space-y-4">
          <h2 className="text-base font-bold text-slate-900 flex items-center gap-2">
            <Cpu className="w-5 h-5 text-cyan-600" />
            Preserved Model &amp; Inference Pipeline
          </h2>
          <ul className="space-y-2.5 text-xs sm:text-sm text-slate-600 leading-relaxed">
            <li>
              <span className="font-semibold text-slate-900">Backbone:</span> ResNet-50 (<code className="font-mono text-xs">IMAGENET1K_V2</code>) split into <code className="font-mono text-xs">features</code> (2048×7×7), <code className="font-mono text-xs">AdaptiveAvgPool2d(1)</code>, and a 2-layer <code className="font-mono text-xs">Dropout(0.4)</code> classification head.
            </li>
            <li>
              <span className="font-semibold text-slate-900">Classes:</span> <code className="font-mono text-xs">[&#39;glioma&#39;, &#39;meningioma&#39;, &#39;notumor&#39;, &#39;pituitary&#39;]</code> matching Kaggle Brain Tumor MRI Dataset ImageFolder order.
            </li>
            <li>
              <span className="font-semibold text-slate-900">Preprocessing:</span> <code className="font-mono text-xs">CropBrain(thr=15, margin=8)</code> background removal + square padding, <code className="font-mono text-xs">224×224</code> resize, ImageNet mean/std normalization.
            </li>
            <li>
              <span className="font-semibold text-slate-900">Uncertainty:</span> 4-view Test-Time Augmentation (original, horizontal flip, ±8px rolls) combined with <code className="font-mono text-xs">T=30</code> Monte Carlo Dropout passes and Normalized Entropy.
            </li>
            <li>
              <span className="font-semibold text-slate-900">Glioma Safety Rule:</span> When another class scores highest but <code className="font-mono text-xs">P(glioma) ≥ 0.25</code>, the case triggers <span className="font-semibold text-rose-700">GLIOMA NOT EXCLUDED</span> and escalates to <span className="font-semibold">EXPERT REVIEW REQUIRED</span>.
            </li>
          </ul>
        </div>

        {/* Explainability & Trust Rules */}
        <div className="clinical-card p-6 space-y-4">
          <h2 className="text-base font-bold text-slate-900 flex items-center gap-2">
            <BookOpen className="w-5 h-5 text-teal-600" />
            Explainability &amp; Trust Triage Rules
          </h2>
          <ul className="space-y-2.5 text-xs sm:text-sm text-slate-600 leading-relaxed">
            <li>
              <span className="font-semibold text-slate-900">Grad-CAM++:</span> Closed-form 2nd/3rd-order gradient weighting over the 7×7 ResNet feature maps, bilinearly upsampled to 224×224.
            </li>
            <li>
              <span className="font-semibold text-slate-900">Occlusion Sensitivity:</span> Gradient-free 32×32 sliding window (stride 16) measuring confidence drops when tissue regions are masked.
            </li>
            <li>
              <span className="font-semibold text-slate-900">Explanation Agreement Score (EAS):</span> IoU of the top 25% salient pixels between Grad-CAM++ and Occlusion Sensitivity (flagged if <code className="font-mono text-xs">&lt; 0.25</code>).
            </li>
            <li>
              <span className="font-semibold text-slate-900">Faithfulness Gain (FG):</span> Confidence drop from erasing top 20% explained pixels minus mean drop across 5 randomly rolled masks (flagged if <code className="font-mono text-xs">&lt; 0.05</code>).
            </li>
            <li>
              <span className="font-semibold text-slate-900">Trust Triage:</span> 0 flags = <span className="font-semibold text-emerald-700">HIGH TRUST</span>; 1 flag = <span className="font-semibold text-amber-700">REVIEW SUGGESTED</span>; ≥2 flags or Glioma escalation = <span className="font-semibold text-rose-700">EXPERT REVIEW REQUIRED</span>.
            </li>
          </ul>
        </div>
      </div>

      {/* Checkpoint Export Guide */}
      <div className="clinical-card p-6 space-y-3">
        <h2 className="text-base font-bold text-slate-900 flex items-center gap-2">
          <FileCode2 className="w-5 h-5 text-indigo-600" />
          Exporting &amp; Placing <code className="font-mono text-sm">glioma_best.pt</code> from Google Colab
        </h2>
        <p className="text-xs sm:text-sm text-slate-600">
          In <code className="font-mono text-xs bg-slate-100 px-1.5 py-0.5 rounded">GliomaScope_v2_Improved.ipynb</code>,
          Step 5 saves the best validation checkpoint as <code className="font-mono text-xs">glioma_best.pt</code>. To
          export it to your local or deployed server without retraining:
        </p>
        <pre className="rounded-xl bg-slate-900 text-slate-100 p-4 text-xs font-mono overflow-x-auto leading-relaxed">
{`# Option A: Download directly from Colab runtime
from google.colab import files
files.download("glioma_best.pt")

# Option B: Save to Google Drive (from notebook Cell 26)
from google.colab import drive
drive.mount('/content/drive')
torch.save(model.state_dict(), '/content/drive/MyDrive/glioma_best.pt')

# Place the downloaded file at:
#   ${health?.checkpoint_path || 'backend/weights/glioma_best.pt'}`}
        </pre>
        <div className="flex items-start gap-2 text-xs text-slate-500 pt-1">
          <ShieldAlert className="w-4 h-4 text-amber-600 shrink-0 mt-0.5" />
          <span>
            Status: {health?.model_loaded ? `Loaded on ${health.device}` : 'Waiting for glioma_best.pt checkpoint'}.
            Gemini Assistant: {health?.gemini_configured ? `Configured (${health.gemini_model})` : 'Requires GEMINI_API_KEY in backend/.env'}.
          </span>
        </div>
      </div>
    </div>
  );
};
