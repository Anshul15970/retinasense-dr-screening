import { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { AnimatePresence, motion } from 'framer-motion';
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  Cpu,
  Eye,
  Info,
  Loader2,
  RefreshCw,
} from 'lucide-react';
import { useAnalysis } from '../context/AnalysisContext';
import { predictRetinalImage, ApiError } from '../services/api';
import { ImageUploader, type SelectedImagePayload } from '../components/ImageUploader';
import { ImagePreview } from '../components/ImagePreview';
import { AnalysisLoader } from '../components/AnalysisLoader';
import { MedicalDisclaimer } from '../components/MedicalDisclaimer';
import { Tooltip } from '../components/Tooltip';

export function AnalyzePage() {
  const navigate = useNavigate();
  const {
    health,
    healthLoading,
    healthError,
    refreshHealth,
    selectedCheckpoint,
    setSelectedCheckpoint,
    setSessionResult,
  } = useAnalysis();

  const [selectedImage, setSelectedImage] = useState<SelectedImagePayload | null>(null);
  const [includeGradcam, setIncludeGradcam] = useState(true);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [apiError, setApiError] = useState<string | null>(null);

  const isBackendReady = !healthLoading && !healthError && health?.status === 'ready';

  const handleRunAnalysis = async () => {
    if (!selectedImage || !isBackendReady || isAnalyzing) return;
    setIsAnalyzing(true);
    setApiError(null);

    try {
      const prediction = await predictRetinalImage(selectedImage.file, {
        includeGradcam,
        checkpoint: selectedCheckpoint || undefined,
      });

      setSessionResult({
        prediction,
        originalImageDataUrl: selectedImage.dataUrl,
        fileName: selectedImage.file.name,
        fileSizeBytes: selectedImage.file.size,
      });

      navigate('/results');
    } catch (err) {
      if (err instanceof ApiError) {
        setApiError(err.message);
      } else {
        setApiError('An unexpected error occurred while running retinal screening.');
      }
    } finally {
      setIsAnalyzing(false);
    }
  };

  return (
    <div className="min-h-[calc(100vh-140px)] bg-[#F8F8F5] py-10 sm:py-14">
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
        {/* Page Header */}
        <motion.div
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.35 }}
          className="mb-8 flex flex-col justify-between gap-4 border-b border-[#E2E4DD] pb-6 md:flex-row md:items-end"
        >
          <div>
            <p className="text-xs font-semibold tracking-[0.14em] text-[#244C43] uppercase">
              Image Analysis Workspace
            </p>
            <h1 className="font-serif-editorial mt-2 text-3xl text-[#252C28] sm:text-4xl">
              Retinal Fundus Screening
            </h1>
            <p className="mt-2 max-w-2xl text-sm leading-relaxed text-[#58605A]">
              Upload a fundus photograph to inspect image quality, zoom into vascular
              detail, and run live EfficientNet-B1 diabetic retinopathy grading.
            </p>
          </div>

          <div className="flex items-center gap-2 text-xs text-[#616963]">
            <Tooltip content="Identical preprocessing to model evaluation: LAB CLAHE on luminance channel followed by 224×224 area resize and ImageNet normalization.">
              <span className="inline-flex items-center gap-1.5 rounded-lg border border-[#DCE0D8] bg-[#F3F2EC] px-3 py-1.5 font-mono-tabular">
                Input Pipeline: CLAHE → 224×224
                <Info className="h-3.5 w-3.5 text-[#6B736D]" />
              </span>
            </Tooltip>
          </div>
        </motion.div>

        {/* Main Workspace Grid */}
        <div className="grid gap-8 lg:grid-cols-12 lg:items-start">
          {/* Left Stage: Uploader or Zoomable Viewer */}
          <div className="relative lg:col-span-8">
            <AnimatePresence mode="wait">
              {!selectedImage ? (
                <motion.div
                  key="uploader"
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  exit={{ opacity: 0 }}
                  transition={{ duration: 0.2 }}
                >
                  <ImageUploader
                    onImageSelected={(payload) => {
                      setApiError(null);
                      setSelectedImage(payload);
                    }}
                  />
                </motion.div>
              ) : (
                <motion.div
                  key="preview"
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  exit={{ opacity: 0 }}
                  transition={{ duration: 0.2 }}
                >
                  <ImagePreview
                    image={selectedImage}
                    disabled={isAnalyzing}
                    onReplace={(payload) => {
                      setApiError(null);
                      setSelectedImage(payload);
                    }}
                    onRemove={() => {
                      setApiError(null);
                      setSelectedImage(null);
                    }}
                  />
                </motion.div>
              )}
            </AnimatePresence>

            <AnimatePresence>{isAnalyzing && <AnalysisLoader />}</AnimatePresence>
          </div>

          {/* Right Control & Configuration Rail */}
          <div className="space-y-5 lg:col-span-4">
            {/* Inference Engine Status Card */}
            <div className="rounded-2xl border border-[#DCE0D8] bg-[#FFFFFF] p-5 shadow-xs">
              <div className="flex items-center justify-between">
                <h2 className="font-heading flex items-center gap-2 text-sm font-semibold text-[#252C28]">
                  <Cpu className="h-4 w-4 text-[#244C43]" />
                  Inference Service
                </h2>
                <button
                  type="button"
                  onClick={() => void refreshHealth()}
                  disabled={healthLoading}
                  className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-xs font-medium text-[#244C43] hover:bg-[#EDF3EE] disabled:opacity-50"
                >
                  <RefreshCw
                    className={`h-3 w-3 ${healthLoading ? 'animate-spin' : ''}`}
                  />
                  Refresh
                </button>
              </div>

              {healthLoading && !health ? (
                <div className="mt-4 flex items-center gap-2.5 rounded-xl border border-[#E2E4DD] bg-[#F8F8F5] px-3.5 py-3 text-xs text-[#555D57]">
                  <Loader2 className="h-3.5 w-3.5 animate-spin text-[#244C43]" />
                  <span>Verifying FastAPI inference backend...</span>
                </div>
              ) : isBackendReady && health ? (
                <div className="mt-4 space-y-3.5 text-xs">
                  <div className="flex items-center justify-between rounded-xl border border-[#D4E2D7] bg-[#EDF5F0] px-3.5 py-2.5 text-[#1F4E3A]">
                    <span className="flex items-center gap-2 font-medium">
                      <span className="h-2 w-2 rounded-full bg-[#2D6A4F]" />
                      Model Ready
                    </span>
                    <span className="rounded bg-[#FFFFFF]/70 px-2 py-0.5 font-mono-tabular text-[11px] font-semibold uppercase">
                      {health.device}
                    </span>
                  </div>

                  {/* Checkpoint Selector */}
                  {health.available_checkpoints.length > 0 && (
                    <div>
                      <label
                        htmlFor="checkpoint-select"
                        className="block text-[11px] font-semibold tracking-wider text-[#68706A] uppercase"
                      >
                        Trained Checkpoint
                      </label>
                      <select
                        id="checkpoint-select"
                        value={selectedCheckpoint || health.checkpoint_name}
                        onChange={(e) => setSelectedCheckpoint(e.target.value)}
                        disabled={isAnalyzing}
                        className="mt-1.5 h-9 w-full rounded-lg border border-[#D5D9D1] bg-[#F8F8F5] px-3 font-mono-tabular text-xs text-[#303833] focus:border-[#244C43]"
                      >
                        {health.available_checkpoints.map((ckpt) => (
                          <option key={ckpt.id} value={ckpt.id}>
                            {ckpt.name}
                          </option>
                        ))}
                      </select>
                    </div>
                  )}

                  <dl className="space-y-2 border-t border-[#ECEEE8] pt-3 text-[#5A625C]">
                    <div className="flex justify-between">
                      <dt>Architecture</dt>
                      <dd className="font-mono-tabular font-medium text-[#252C28]">
                        {health.architecture}
                      </dd>
                    </div>
                    <div className="flex justify-between">
                      <dt>Tensor Input</dt>
                      <dd className="font-mono-tabular font-medium text-[#252C28]">
                        {health.input_dimensions[0]} × {health.input_dimensions[1]} px
                      </dd>
                    </div>
                  </dl>
                </div>
              ) : (
                <div className="mt-4 rounded-xl border border-[#E8C0B2] bg-[#FAEEEA] p-3.5 text-xs leading-relaxed text-[#853B24]">
                  <p className="flex items-center gap-2 font-semibold">
                    <span className="h-2 w-2 rounded-full bg-[#B85D3B]" />
                    Backend Unavailable
                  </p>
                  <p className="mt-1.5">
                    {healthError ||
                      'Could not confirm an active model session on the FastAPI backend.'}
                  </p>
                </div>
              )}
            </div>

            {/* Screening Execution Panel */}
            <div className="rounded-2xl border border-[#DCE0D8] bg-[#FFFFFF] p-5 shadow-xs">
              <h2 className="font-heading flex items-center gap-2 text-sm font-semibold text-[#252C28]">
                <Activity className="h-4 w-4 text-[#244C43]" />
                Screening Execution
              </h2>

              <label
                className={`mt-4 flex cursor-pointer items-start gap-3 rounded-xl border p-3.5 transition-colors ${
                  includeGradcam
                    ? 'border-[#244C43]/30 bg-[#F3F6F3]'
                    : 'border-[#E6E8E2] bg-[#F8F8F5] hover:border-[#C9D2C8]'
                }`}
              >
                <input
                  type="checkbox"
                  checked={includeGradcam}
                  onChange={(e) => setIncludeGradcam(e.target.checked)}
                  disabled={isAnalyzing}
                  className="mt-0.5 h-4 w-4 rounded border-[#B7C0B7] accent-[#244C43]"
                />
                <div className="text-xs">
                  <span className="flex items-center gap-1.5 font-semibold text-[#252C28]">
                    <Eye className="h-3.5 w-3.5 text-[#244C43]" />
                    Generate Grad-CAM Explanation
                  </span>
                  <span className="mt-1 block leading-relaxed text-[#5D655F]">
                    Computes gradient-weighted spatial saliency over the final
                    convolutional layer to inspect model attention.
                  </span>
                </div>
              </label>

              <button
                type="button"
                disabled={!selectedImage || !isBackendReady || isAnalyzing}
                onClick={() => void handleRunAnalysis()}
                className="mt-5 flex h-12 w-full items-center justify-center gap-2 rounded-lg bg-[#244C43] px-5 text-sm font-medium text-[#F8F8F5] shadow-xs transition-all hover:bg-[#1B3B34] hover:shadow-sm active:scale-[0.985] disabled:cursor-not-allowed disabled:bg-[#B8C2BA] disabled:text-[#F8F8F5] disabled:shadow-none"
              >
                {isAnalyzing ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" />
                    <span>Running Retinal Screening...</span>
                  </>
                ) : (
                  <>
                    <span>Run Severity Analysis</span>
                    <ArrowRight className="h-4 w-4" />
                  </>
                )}
              </button>

              {!selectedImage && (
                <p className="mt-2.5 text-center text-xs text-[#6E7670]">
                  Upload a JPG or PNG retinal fundus image to begin.
                </p>
              )}

              <AnimatePresence>
                {apiError && (
                  <motion.div
                    initial={{ opacity: 0, y: -4 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={{ opacity: 0, y: -4 }}
                    role="alert"
                    className="mt-4 flex items-start gap-2.5 rounded-xl border border-[#E5C2B7] bg-[#FAEEEA] p-3.5 text-xs leading-relaxed text-[#853B24]"
                  >
                    <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
                    <div>
                      <p className="font-semibold">Analysis Error</p>
                      <p className="mt-0.5">{apiError}</p>
                    </div>
                  </motion.div>
                )}
              </AnimatePresence>
            </div>

            <MedicalDisclaimer compact />
          </div>
        </div>
      </div>
    </div>
  );
}
