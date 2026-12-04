import React, { useState } from 'react';
import {
  AlertTriangle,
  Crosshair,
  Eye,
  Maximize2,
  SlidersHorizontal,
  X,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { AnalysisResult, NavSection } from '../types/analysis';

interface ExplainableAiPanelProps {
  analysis: AnalysisResult | null;
  onNavigate: (section: NavSection) => void;
}

type ViewKey =
  | 'original_mri'
  | 'cropped_mri'
  | 'gradcam_overlay'
  | 'gradcam_heatmap'
  | 'occlusion_overlay'
  | 'occlusion_heatmap'
  | 'localization_overlay';

const VIEW_LABELS: Record<ViewKey, string> = {
  original_mri: 'Original Uploaded MRI',
  cropped_mri: 'CropBrain Preprocessed (224×224)',
  gradcam_overlay: 'Grad-CAM++ Overlay',
  gradcam_heatmap: 'Grad-CAM++ Raw Heatmap',
  occlusion_overlay: 'Occlusion Sensitivity Overlay',
  occlusion_heatmap: 'Occlusion Raw Heatmap',
  localization_overlay: 'Grad-CAM++ + Localization Box',
};

export const ExplainableAiPanel: React.FC<ExplainableAiPanelProps> = ({ analysis, onNavigate }) => {
  const [gradcamMode, setGradcamMode] = useState<'overlay' | 'heatmap'>('overlay');
  const [occlusionMode, setOcclusionMode] = useState<'overlay' | 'heatmap'>('overlay');
  const [originalMode, setOriginalMode] = useState<'cropped' | 'original'>('cropped');
  const [leftCompare, setLeftCompare] = useState<ViewKey>('cropped_mri');
  const [rightCompare, setRightCompare] = useState<ViewKey>('localization_overlay');
  const [sliderPos, setSliderPos] = useState(50);
  const [zoomModal, setZoomModal] = useState<{ title: string; src: string } | null>(null);
  const [zoomScale, setZoomScale] = useState(1.5);

  if (!analysis) {
    return (
      <div className="clinical-card p-10 text-center space-y-3">
        <Eye className="w-10 h-10 text-slate-300 mx-auto" />
        <h2 className="text-lg font-bold text-slate-900">No Explainability Maps Available</h2>
        <p className="text-sm text-slate-500 max-w-md mx-auto">
          Run an MRI analysis first to inspect Grad-CAM++, Occlusion Sensitivity, and suspicious-region localization.
        </p>
        <button
          onClick={() => onNavigate('analyze')}
          className="px-4 py-2 rounded-xl bg-cyan-600 text-white text-sm font-semibold hover:bg-cyan-500"
        >
          Upload Brain MRI
        </button>
      </div>
    );
  }

  const { images, explainability } = analysis;
  const box = explainability.localization_box;

  const openZoom = (title: string, src: string) => {
    setZoomScale(1.5);
    setZoomModal({ title, src });
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Explainable AI Visualizations</h1>
          <p className="text-sm text-slate-500 mt-0.5">
            Dual interpretability views for <span className="font-semibold text-slate-700">{analysis.filename}</span> ({analysis.predicted_label})
          </p>
        </div>
        <div className="flex items-center gap-2 text-xs font-mono bg-white border border-slate-200 rounded-xl px-3 py-2">
          <span className="text-slate-500">EAS:</span>
          <span className="font-bold text-cyan-700">{explainability.explanation_agreement_score.toFixed(2)}</span>
          <span className="text-slate-300">|</span>
          <span className="text-slate-500">FG:</span>
          <span className="font-bold text-teal-700">
            {explainability.faithfulness_gain >= 0 ? '+' : ''}
            {explainability.faithfulness_gain.toFixed(3)}
          </span>
        </div>
      </div>

      {/* 4 Core Explainability Panels */}
      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-5">
        {/* A. Original & CropBrain */}
        <div className="clinical-card p-4 flex flex-col justify-between space-y-3">
          <div className="space-y-2">
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-bold uppercase tracking-wide text-slate-500">A. Input MRI</span>
              <div className="inline-flex rounded-lg bg-slate-100 p-0.5 text-[11px]">
                <button
                  onClick={() => setOriginalMode('cropped')}
                  className={`px-2 py-0.5 rounded-md font-medium ${
                    originalMode === 'cropped' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-500'
                  }`}
                >
                  Cropped
                </button>
                <button
                  onClick={() => setOriginalMode('original')}
                  className={`px-2 py-0.5 rounded-md font-medium ${
                    originalMode === 'original' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-500'
                  }`}
                >
                  Original
                </button>
              </div>
            </div>
            <div className="relative group rounded-xl overflow-hidden bg-slate-950 aspect-square border border-slate-200">
              <img
                src={originalMode === 'cropped' ? images.cropped_mri : images.original_mri}
                alt={originalMode === 'cropped' ? 'Processed brain crop' : 'Original MRI'}
                className="w-full h-full object-contain"
              />
              <button
                onClick={() =>
                  openZoom(
                    originalMode === 'cropped' ? 'CropBrain Processed (224×224)' : 'Original Uploaded MRI',
                    originalMode === 'cropped' ? images.cropped_mri : images.original_mri
                  )
                }
                className="absolute bottom-2 right-2 p-1.5 rounded-lg bg-slate-900/80 text-white opacity-90 hover:opacity-100 transition-opacity"
                title="Zoom image"
              >
                <Maximize2 className="w-4 h-4" />
              </button>
            </div>
          </div>
          <p className="text-xs text-slate-600 leading-relaxed">
            <span className="font-semibold text-slate-800">CropBrain</span> trims dark scanner margins and pads to a
            224×224 square so uploaded images align with the ResNet-50 training distribution.
          </p>
        </div>

        {/* B. Grad-CAM++ */}
        <div className="clinical-card p-4 flex flex-col justify-between space-y-3">
          <div className="space-y-2">
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-bold uppercase tracking-wide text-cyan-700">B. Grad-CAM++</span>
              <div className="inline-flex rounded-lg bg-slate-100 p-0.5 text-[11px]">
                <button
                  onClick={() => setGradcamMode('overlay')}
                  className={`px-2 py-0.5 rounded-md font-medium ${
                    gradcamMode === 'overlay' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-500'
                  }`}
                >
                  Overlay
                </button>
                <button
                  onClick={() => setGradcamMode('heatmap')}
                  className={`px-2 py-0.5 rounded-md font-medium ${
                    gradcamMode === 'heatmap' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-500'
                  }`}
                >
                  Heatmap
                </button>
              </div>
            </div>
            <div className="relative rounded-xl overflow-hidden bg-slate-950 aspect-square border border-slate-200">
              <img
                src={gradcamMode === 'overlay' ? images.gradcam_overlay : images.gradcam_heatmap}
                alt="Grad-CAM++ visualization"
                className="w-full h-full object-contain"
              />
              <button
                onClick={() =>
                  openZoom(
                    `Grad-CAM++ (${gradcamMode})`,
                    gradcamMode === 'overlay' ? images.gradcam_overlay : images.gradcam_heatmap
                  )
                }
                className="absolute bottom-2 right-2 p-1.5 rounded-lg bg-slate-900/80 text-white"
                title="Zoom image"
              >
                <Maximize2 className="w-4 h-4" />
              </button>
            </div>
          </div>
          <p className="text-xs text-slate-600 leading-relaxed">
            Uses 2nd/3rd-order gradients on the final 7×7 convolutional maps. Red/yellow regions had the strongest
            positive influence on the <span className="font-semibold">{analysis.predicted_label}</span> score.
          </p>
        </div>

        {/* C. Occlusion Sensitivity */}
        <div className="clinical-card p-4 flex flex-col justify-between space-y-3">
          <div className="space-y-2">
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-bold uppercase tracking-wide text-teal-700">C. Occlusion Map</span>
              <div className="inline-flex rounded-lg bg-slate-100 p-0.5 text-[11px]">
                <button
                  onClick={() => setOcclusionMode('overlay')}
                  className={`px-2 py-0.5 rounded-md font-medium ${
                    occlusionMode === 'overlay' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-500'
                  }`}
                >
                  Overlay
                </button>
                <button
                  onClick={() => setOcclusionMode('heatmap')}
                  className={`px-2 py-0.5 rounded-md font-medium ${
                    occlusionMode === 'heatmap' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-500'
                  }`}
                >
                  Heatmap
                </button>
              </div>
            </div>
            <div className="relative rounded-xl overflow-hidden bg-slate-950 aspect-square border border-slate-200">
              <img
                src={occlusionMode === 'overlay' ? images.occlusion_overlay : images.occlusion_heatmap}
                alt="Occlusion Sensitivity visualization"
                className="w-full h-full object-contain"
              />
              <button
                onClick={() =>
                  openZoom(
                    `Occlusion Sensitivity (${occlusionMode})`,
                    occlusionMode === 'overlay' ? images.occlusion_overlay : images.occlusion_heatmap
                  )
                }
                className="absolute bottom-2 right-2 p-1.5 rounded-lg bg-slate-900/80 text-white"
                title="Zoom image"
              >
                <Maximize2 className="w-4 h-4" />
              </button>
            </div>
          </div>
          <p className="text-xs text-slate-600 leading-relaxed">
            Slides a 32×32 blank patch across the MRI (stride 16) without gradients. Bright regions show where hiding
            tissue caused the largest confidence drop.
          </p>
        </div>

        {/* D. Localization Box */}
        <div className="clinical-card p-4 flex flex-col justify-between space-y-3">
          <div className="space-y-2">
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-bold uppercase tracking-wide text-indigo-700 flex items-center gap-1">
                <Crosshair className="w-3.5 h-3.5" /> D. Localization
              </span>
              {box ? (
                <span className="text-[11px] font-mono font-semibold px-2 py-0.5 rounded-full bg-indigo-50 text-indigo-700">
                  ~{box.area_percent.toFixed(1)}% area
                </span>
              ) : (
                <span className="text-[11px] font-medium px-2 py-0.5 rounded-full bg-slate-100 text-slate-600">
                  No Box
                </span>
              )}
            </div>
            <div className="relative rounded-xl overflow-hidden bg-slate-950 aspect-square border border-slate-200">
              <img
                src={images.localization_overlay}
                alt="Grad-CAM++ with localization box"
                className="w-full h-full object-contain"
              />
              <button
                onClick={() => openZoom('Grad-CAM++ + Localization Box', images.localization_overlay)}
                className="absolute bottom-2 right-2 p-1.5 rounded-lg bg-slate-900/80 text-white"
                title="Zoom image"
              >
                <Maximize2 className="w-4 h-4" />
              </button>
            </div>
          </div>

          <div className="space-y-1.5">
            {box ? (
              <div className="text-[11px] font-mono text-slate-700 bg-slate-50 rounded-lg px-2.5 py-1.5 border border-slate-200">
                Box: x={box.x}, y={box.y}, w={box.width}, h={box.height} ({box.area_percent.toFixed(1)}% slice)
              </div>
            ) : (
              <div className="text-[11px] text-slate-500">
                No localization box drawn (No Tumor predicted or no region ≥ 0.50).
              </div>
            )}
            <div className="rounded-lg bg-amber-50 border border-amber-200 px-2.5 py-1.5 text-[11px] text-amber-900 flex items-start gap-1.5">
              <AlertTriangle className="w-3.5 h-3.5 text-amber-600 shrink-0 mt-0.5" />
              <span>
                <span className="font-semibold">Not a tumor segmentation mask.</span> Bounding box reflects classifier
                attention only.
              </span>
            </div>
          </div>
        </div>
      </div>

      {/* Interactive Split-Curtain Comparison Lab */}
      <div className="clinical-card p-6 space-y-4">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-bold text-slate-900 flex items-center gap-2">
              <SlidersHorizontal className="w-4 h-4 text-cyan-600" />
              Interactive Comparison &amp; Overlay Inspector
            </h2>
            <p className="text-xs text-slate-500">
              Drag the split divider to directly compare original/cropped MRI anatomy against Grad-CAM++ or Occlusion maps.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <select
              value={leftCompare}
              onChange={(e) => setLeftCompare(e.target.value as ViewKey)}
              className="rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 font-medium text-slate-800"
            >
              {(Object.keys(VIEW_LABELS) as ViewKey[]).map((k) => (
                <option key={k} value={k}>
                  Left: {VIEW_LABELS[k]}
                </option>
              ))}
            </select>
            <select
              value={rightCompare}
              onChange={(e) => setRightCompare(e.target.value as ViewKey)}
              className="rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 font-medium text-slate-800"
            >
              {(Object.keys(VIEW_LABELS) as ViewKey[]).map((k) => (
                <option key={k} value={k}>
                  Right: {VIEW_LABELS[k]}
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6 items-center">
          {/* Curtain Slider */}
          <div className="lg:col-span-2 flex flex-col items-center">
            <div className="relative w-full max-w-md aspect-square rounded-2xl overflow-hidden bg-slate-950 border border-slate-200 select-none">
              <img
                src={images[rightCompare]}
                alt={VIEW_LABELS[rightCompare]}
                className="absolute inset-0 w-full h-full object-contain"
              />
              <div
                className="absolute inset-0 overflow-hidden"
                style={{ clipPath: `inset(0 ${100 - sliderPos}% 0 0)` }}
              >
                <img
                  src={images[leftCompare]}
                  alt={VIEW_LABELS[leftCompare]}
                  className="w-full h-full object-contain"
                />
              </div>
              <div
                className="absolute top-0 bottom-0 w-0.5 bg-white shadow-[0_0_8px_rgba(0,0,0,0.8)] pointer-events-none"
                style={{ left: `${sliderPos}%` }}
              />
              <span className="absolute top-2.5 left-2.5 px-2 py-0.5 rounded bg-slate-900/75 text-white text-[10px] font-semibold">
                {VIEW_LABELS[leftCompare]}
              </span>
              <span className="absolute top-2.5 right-2.5 px-2 py-0.5 rounded bg-slate-900/75 text-white text-[10px] font-semibold">
                {VIEW_LABELS[rightCompare]}
              </span>
            </div>

            <div className="w-full max-w-md mt-3 flex items-center gap-3">
              <span className="text-[11px] font-medium text-slate-500">Left</span>
              <input
                type="range"
                min={0}
                max={100}
                value={sliderPos}
                onChange={(e) => setSliderPos(Number(e.target.value))}
                className="flex-1 accent-cyan-600 cursor-pointer"
                aria-label="Comparison split slider"
              />
              <span className="text-[11px] font-medium text-slate-500">Right</span>
            </div>
          </div>

          {/* Colorbar & Reading Guide */}
          <div className="rounded-2xl bg-slate-50 border border-slate-200 p-4 space-y-3 text-xs text-slate-600">
            <div className="font-bold text-slate-900">How to Read These Maps</div>
            <div>
              <div className="h-3 w-full rounded-full bg-gradient-to-r from-blue-600 via-emerald-400 via-yellow-400 to-red-600 mb-1" />
              <div className="flex justify-between text-[10px] font-mono text-slate-500">
                <span>0.0 (Low)</span>
                <span>0.5</span>
                <span>1.0 (High Salience)</span>
              </div>
            </div>
            <ul className="space-y-1.5 list-disc pl-4 leading-relaxed">
              <li>
                <span className="font-semibold text-slate-800">High Agreement (EAS ≥ 0.25):</span> Both gradient and
                occlusion views converge on the same spatial zone.
              </li>
              <li>
                <span className="font-semibold text-slate-800">Positive Faithfulness (FG ≥ 0.05):</span> Erasing
                highlighted pixels drops confidence more than erasing random regions.
              </li>
              <li>
                <span className="font-semibold text-slate-800">Clinical Boundary Caution:</span> Highlighted regions
                show model attention—not confirmed tumor margins.
              </li>
            </ul>
          </div>
        </div>
      </div>

      {/* Zoom Modal */}
      {zoomModal && (
        <div
          className="fixed inset-0 z-50 bg-slate-950/80 backdrop-blur-xs flex items-center justify-center p-4"
          onClick={() => setZoomModal(null)}
        >
          <div
            className="bg-white rounded-2xl max-w-2xl w-full p-5 space-y-4 shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between">
              <h3 className="font-bold text-slate-900 text-sm sm:text-base">{zoomModal.title}</h3>
              <div className="flex items-center gap-2">
                <button
                  onClick={() => setZoomScale((z) => Math.max(1, Number((z - 0.25).toFixed(2))))}
                  className="p-1.5 rounded-lg border border-slate-200 hover:bg-slate-50"
                  title="Zoom out"
                >
                  <ZoomOut className="w-4 h-4" />
                </button>
                <span className="text-xs font-mono w-12 text-center">{Math.round(zoomScale * 100)}%</span>
                <button
                  onClick={() => setZoomScale((z) => Math.min(3, Number((z + 0.25).toFixed(2))))}
                  className="p-1.5 rounded-lg border border-slate-200 hover:bg-slate-50"
                  title="Zoom in"
                >
                  <ZoomIn className="w-4 h-4" />
                </button>
                <button
                  onClick={() => setZoomModal(null)}
                  className="p-1.5 rounded-lg text-slate-500 hover:bg-slate-100"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>
            </div>

            <div className="rounded-xl bg-slate-950 border border-slate-800 overflow-auto h-96 flex items-center justify-center p-4">
              <img
                src={zoomModal.src}
                alt={zoomModal.title}
                style={{ transform: `scale(${zoomScale})`, transformOrigin: 'center' }}
                className="transition-transform duration-150 max-h-full max-w-full object-contain"
              />
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
