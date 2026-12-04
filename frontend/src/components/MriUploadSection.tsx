import React, { useCallback, useRef, useState } from 'react';
import { motion } from 'framer-motion';
import {
  AlertCircle,
  CheckCircle2,
  FileImage,
  Loader2,
  Sparkles,
  Trash2,
  UploadCloud,
} from 'lucide-react';
import { analyzeMriImage } from '../api/client';
import { AnalysisResult, HealthResponse } from '../types/analysis';
import { ModelCheckpointBanner } from './DisclaimerBanner';

interface MriUploadSectionProps {
  health: HealthResponse | null;
  onAnalysisComplete: (result: AnalysisResult) => void;
}

const ACCEPTED_TYPES = ['image/jpeg', 'image/jpg', 'image/png'];
const MAX_MB = 15;

const INFERENCE_STAGES = [
  'Applying CropBrain domain alignment & 224×224 normalization…',
  'Running 4-view Test-Time Augmentation + 30 MC-Dropout passes…',
  'Computing Grad-CAM++ & Occlusion Sensitivity heatmaps…',
  'Evaluating EAS, Faithfulness Gain & Trust Triage rules…',
];

export const MriUploadSection: React.FC<MriUploadSectionProps> = ({ health, onAnalysisComplete }) => {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [imageDims, setImageDims] = useState<{ w: number; h: number } | null>(null);
  const [validationError, setValidationError] = useState<string | null>(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [stageIdx, setStageIdx] = useState(0);
  const [apiError, setApiError] = useState<string | null>(null);

  const validateAndLoadFile = useCallback((file: File) => {
    setValidationError(null);
    setApiError(null);

    const ext = file.name.split('.').pop()?.toLowerCase() || '';
    const validType = ACCEPTED_TYPES.includes(file.type) || ['jpg', 'jpeg', 'png'].includes(ext);
    if (!validType) {
      setValidationError('Invalid file type. Please upload a JPG, JPEG, or PNG brain MRI image.');
      return;
    }

    if (file.size > MAX_MB * 1024 * 1024) {
      setValidationError(`File size exceeds ${MAX_MB} MB limit (${(file.size / 1024 / 1024).toFixed(1)} MB).`);
      return;
    }

    if (previewUrl) URL.revokeObjectURL(previewUrl);
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => setImageDims({ w: img.width, h: img.height });
    img.src = url;

    setSelectedFile(file);
    setPreviewUrl(url);
  }, [previewUrl]);

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      validateAndLoadFile(e.dataTransfer.files[0]);
    }
  };

  const handleClear = () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setSelectedFile(null);
    setPreviewUrl(null);
    setImageDims(null);
    setValidationError(null);
    setApiError(null);
    if (inputRef.current) inputRef.current.value = '';
  };

  const handleAnalyze = async () => {
    if (!selectedFile || analyzing) return;
    setAnalyzing(true);
    setApiError(null);
    setStageIdx(0);

    const timer = window.setInterval(() => {
      setStageIdx((prev) => (prev < INFERENCE_STAGES.length - 1 ? prev + 1 : prev));
    }, 1100);

    try {
      const result = await analyzeMriImage(selectedFile);
      onAnalysisComplete(result);
    } catch (err) {
      setApiError(err instanceof Error ? err.message : 'Failed to analyze MRI image.');
    } finally {
      window.clearInterval(timer);
      setAnalyzing(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">Brain MRI Upload &amp; Analysis</h1>
        <p className="text-sm text-slate-600 mt-1">
          Upload an axial, sagittal, or coronal brain MRI slice (JPG, JPEG, or PNG) to run the full
          ResNet-50 classification, uncertainty estimation, and explainable AI pipeline.
        </p>
      </div>

      <ModelCheckpointBanner health={health} />

      <div className="grid grid-cols-1 lg:grid-cols-5 gap-6">
        {/* Upload Dropzone */}
        <div className="lg:col-span-3 clinical-card p-6 space-y-5">
          <div
            onDragEnter={(e) => {
              e.preventDefault();
              setDragActive(true);
            }}
            onDragOver={(e) => {
              e.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={handleDrop}
            onClick={() => !analyzing && inputRef.current?.click()}
            className={`cursor-pointer rounded-2xl border-2 border-dashed p-8 sm:p-10 text-center transition-all ${
              dragActive
                ? 'border-cyan-500 bg-cyan-50/70'
                : 'border-slate-300 hover:border-cyan-400 hover:bg-slate-50/80'
            } ${analyzing ? 'opacity-60 pointer-events-none' : ''}`}
          >
            <input
              ref={inputRef}
              type="file"
              accept=".jpg,.jpeg,.png,image/jpeg,image/png"
              className="hidden"
              onChange={(e) => {
                if (e.target.files?.[0]) validateAndLoadFile(e.target.files[0]);
              }}
            />

            <div className="w-14 h-14 mx-auto rounded-2xl bg-cyan-50 border border-cyan-100 text-cyan-600 flex items-center justify-center mb-4">
              <UploadCloud className="w-7 h-7" />
            </div>
            <p className="text-base font-semibold text-slate-900">
              Drag &amp; drop brain MRI image here
            </p>
            <p className="text-xs sm:text-sm text-slate-500 mt-1">
              or <span className="text-cyan-700 font-semibold underline underline-offset-2">browse files</span> from your device
            </p>
            <div className="mt-4 inline-flex flex-wrap items-center justify-center gap-2 text-[11px] text-slate-500">
              <span className="px-2.5 py-1 rounded-full bg-slate-100 font-medium">JPG / JPEG / PNG</span>
              <span className="px-2.5 py-1 rounded-full bg-slate-100 font-medium">Max {MAX_MB} MB</span>
              <span className="px-2.5 py-1 rounded-full bg-slate-100 font-medium">Auto CropBrain 224×224</span>
            </div>
          </div>

          {validationError && (
            <div className="rounded-xl border border-rose-200 bg-rose-50 p-3.5 text-xs sm:text-sm text-rose-800 flex items-start gap-2.5">
              <AlertCircle className="w-4 h-4 text-rose-600 shrink-0 mt-0.5" />
              <span>{validationError}</span>
            </div>
          )}

          {apiError && (
            <div className="rounded-xl border border-rose-200 bg-rose-50 p-3.5 text-xs sm:text-sm text-rose-800 flex items-start gap-2.5">
              <AlertCircle className="w-4 h-4 text-rose-600 shrink-0 mt-0.5" />
              <span>{apiError}</span>
            </div>
          )}

          {/* Action Bar */}
          <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
            <div className="text-xs text-slate-500 flex items-center gap-1.5">
              <CheckCircle2 className="w-4 h-4 text-teal-600" />
              Ephemeral session processing — images are not permanently stored.
            </div>
            <div className="flex items-center gap-2.5">
              {selectedFile && !analyzing && (
                <button
                  onClick={handleClear}
                  className="inline-flex items-center gap-1.5 px-3.5 py-2.5 rounded-xl border border-slate-200 text-slate-600 hover:bg-slate-50 text-xs font-semibold"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                  Clear
                </button>
              )}
              <button
                disabled={!selectedFile || analyzing || (health !== null && !health.model_loaded)}
                onClick={handleAnalyze}
                className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-gradient-to-r from-cyan-600 to-teal-600 hover:from-cyan-500 hover:to-teal-500 disabled:opacity-45 disabled:cursor-not-allowed text-white font-semibold text-sm shadow-sm transition-all"
              >
                {analyzing ? (
                  <>
                    <Loader2 className="w-4 h-4 animate-spin" />
                    Running Pipeline…
                  </>
                ) : (
                  <>
                    <Sparkles className="w-4 h-4" />
                    Analyze MRI
                  </>
                )}
              </button>
            </div>
          </div>

          {/* Live Inference Progress */}
          {analyzing && (
            <motion.div
              initial={{ opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              className="rounded-2xl border border-cyan-200 bg-cyan-50/70 p-4 space-y-3"
            >
              <div className="flex items-center justify-between text-xs font-semibold text-cyan-900">
                <span className="flex items-center gap-2">
                  <Loader2 className="w-4 h-4 animate-spin text-cyan-600" />
                  Executing ResNet-50 Inference &amp; XAI Engine
                </span>
                <span className="font-mono">{Math.round(((stageIdx + 1) / INFERENCE_STAGES.length) * 100)}%</span>
              </div>
              <div className="w-full h-2 rounded-full bg-cyan-100 overflow-hidden">
                <div
                  className="h-full bg-gradient-to-r from-cyan-500 to-teal-500 transition-all duration-500"
                  style={{ width: `${((stageIdx + 1) / INFERENCE_STAGES.length) * 100}%` }}
                />
              </div>
              <p className="text-xs text-cyan-800">{INFERENCE_STAGES[stageIdx]}</p>
            </motion.div>
          )}
        </div>

        {/* Preview Panel */}
        <div className="lg:col-span-2 clinical-card p-6 flex flex-col">
          <h2 className="text-sm font-bold text-slate-900 mb-3 flex items-center gap-2">
            <FileImage className="w-4 h-4 text-cyan-600" />
            Uploaded MRI Preview
          </h2>
          {previewUrl && selectedFile ? (
            <div className="flex-1 flex flex-col justify-between space-y-4">
              <div className="rounded-xl bg-slate-950 overflow-hidden border border-slate-800 flex items-center justify-center aspect-square max-h-72 mx-auto w-full">
                <img
                  src={previewUrl}
                  alt="Uploaded MRI preview"
                  className="max-h-full max-w-full object-contain"
                />
              </div>
              <div className="rounded-xl bg-slate-50 border border-slate-200 p-3.5 space-y-1.5 text-xs">
                <div className="flex justify-between gap-2">
                  <span className="text-slate-500">Filename</span>
                  <span className="font-semibold text-slate-900 truncate max-w-[180px]">{selectedFile.name}</span>
                </div>
                <div className="flex justify-between gap-2">
                  <span className="text-slate-500">File Size</span>
                  <span className="font-mono text-slate-800">{(selectedFile.size / 1024).toFixed(1)} KB</span>
                </div>
                {imageDims && (
                  <div className="flex justify-between gap-2">
                    <span className="text-slate-500">Resolution</span>
                    <span className="font-mono text-slate-800">
                      {imageDims.w} × {imageDims.h} px
                    </span>
                  </div>
                )}
                <div className="flex justify-between gap-2">
                  <span className="text-slate-500">Pipeline Input</span>
                  <span className="font-mono text-cyan-700">CropBrain → 224×224 RGB</span>
                </div>
              </div>
            </div>
          ) : (
            <div className="flex-1 rounded-xl border border-dashed border-slate-200 bg-slate-50/60 flex flex-col items-center justify-center text-center p-6 text-slate-400">
              <FileImage className="w-10 h-10 mb-2 text-slate-300" />
              <p className="text-xs font-medium text-slate-500">No image selected</p>
              <p className="text-[11px] mt-1">Select an MRI image to preview dimensions and validation status.</p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
