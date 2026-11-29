import { useState } from 'react';
import { Link } from 'react-router-dom';
import { AnimatePresence, motion } from 'framer-motion';
import { ArrowLeft, ChevronDown, FileSearch } from 'lucide-react';
import { useAnalysis } from '../context/AnalysisContext';
import { PredictionSummary } from '../components/PredictionSummary';
import { ProbabilityChart } from '../components/ProbabilityChart';
import { GradCAMViewer } from '../components/GradCAMViewer';
import { ReportGenerator } from '../components/ReportGenerator';
import { MedicalDisclaimer } from '../components/MedicalDisclaimer';

export function ResultsPage() {
  const { sessionResult } = useAnalysis();
  const [showDetailedTechnicals, setShowDetailedTechnicals] = useState(false);

  if (!sessionResult) {
    return (
      <div className="flex min-h-[calc(100vh-180px)] items-center justify-center bg-[#F8F8F5] px-4 py-16">
        <motion.div
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          className="max-w-md rounded-2xl border border-[#DCE0D8] bg-[#FFFFFF] p-8 text-center shadow-xs"
        >
          <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-xl border border-[#D4DDD4] bg-[#F3F2EC] text-[#244C43]">
            <FileSearch className="h-5 w-5" />
          </div>
          <h1 className="font-heading mt-4 text-xl font-semibold text-[#252C28]">
            No Screening Result Loaded
          </h1>
          <p className="mt-2 text-sm leading-relaxed text-[#5C645E]">
            Upload and analyze a retinal fundus photograph in the workspace to generate a
            real severity report and Grad-CAM visual attribution.
          </p>
          <Link
            to="/analyze"
            className="mt-6 inline-flex h-11 items-center gap-2 rounded-lg bg-[#244C43] px-5 text-sm font-medium text-[#F8F8F5] transition-colors hover:bg-[#1B3B34]"
          >
            Go to Analysis Workspace
          </Link>
        </motion.div>
      </div>
    );
  }

  const { prediction, originalImageDataUrl, fileName, fileSizeBytes } = sessionResult;

  return (
    <div className="min-h-[calc(100vh-140px)] bg-[#F8F8F5] py-10 sm:py-14">
      <div className="mx-auto max-w-7xl space-y-7 px-4 sm:px-6 lg:px-8">
        {/* Report Top Bar */}
        <div className="flex flex-col justify-between gap-4 border-b border-[#E2E4DD] pb-6 lg:flex-row lg:items-end">
          <div>
            <div className="flex flex-wrap items-center gap-3">
              <Link
                to="/analyze"
                className="no-print inline-flex items-center gap-1.5 text-xs font-medium text-[#244C43] hover:underline"
              >
                <ArrowLeft className="h-3.5 w-3.5" />
                Analyze another image
              </Link>
              <span className="no-print text-[#CFD5CD]">|</span>
              <span className="text-xs font-semibold tracking-[0.12em] text-[#6B736D] uppercase">
                AI-Assisted Research Report
              </span>
            </div>
            <h1 className="font-serif-editorial mt-2 text-3xl text-[#252C28] sm:text-4xl">
              Diabetic Retinopathy Screening Report
            </h1>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <ReportGenerator session={sessionResult} />
            <button
              type="button"
              onClick={() => setShowDetailedTechnicals((v) => !v)}
              aria-expanded={showDetailedTechnicals}
              className="no-print inline-flex h-10 items-center gap-1.5 rounded-lg border border-[#CFD5CD] bg-[#F3F2EC] px-3.5 text-xs font-medium text-[#303833] transition-colors hover:bg-[#E8EBE3] active:scale-[0.98]"
            >
              View Detailed Results
              <ChevronDown
                className={`h-3.5 w-3.5 transition-transform duration-200 ${
                  showDetailedTechnicals ? 'rotate-180' : ''
                }`}
              />
            </button>
          </div>
        </div>

        {/* Section A & D: Primary Prediction + Model Telemetry */}
        <PredictionSummary prediction={prediction} fileName={fileName} />

        {/* Section B & C: Probability Distribution + Grad-CAM Viewer */}
        <div className="grid gap-7 lg:grid-cols-12 lg:items-start">
          <div className="lg:col-span-5">
            <ProbabilityChart
              probabilities={prediction.probabilities}
              predictedClass={prediction.predicted_class}
            />
          </div>
          <div className="lg:col-span-7">
            <GradCAMViewer
              originalImageDataUrl={originalImageDataUrl}
              prediction={prediction}
            />
          </div>
        </div>

        {/* Expandable Detailed Results / Technical Provenance */}
        <AnimatePresence initial={false}>
          {showDetailedTechnicals && (
            <motion.section
              initial={{ opacity: 0, height: 0 }}
              animate={{ opacity: 1, height: 'auto' }}
              exit={{ opacity: 0, height: 0 }}
              transition={{ duration: 0.24, ease: [0.22, 1, 0.36, 1] }}
              className="overflow-hidden"
            >
              <div className="rounded-2xl border border-[#DCE0D8] bg-[#FFFFFF] p-6 shadow-xs">
                <h3 className="font-heading text-xs font-semibold tracking-wider text-[#244C43] uppercase">
                  Detailed Inference &amp; Preprocessing Provenance
                </h3>
                <div className="mt-4 grid gap-6 md:grid-cols-2">
                  <dl className="space-y-2.5 text-xs">
                    <div className="flex justify-between gap-4 border-b border-[#ECEEE8] pb-2">
                      <dt className="text-[#5E6660]">Source Filename</dt>
                      <dd className="font-mono-tabular text-[#252C28]">{fileName}</dd>
                    </div>
                    <div className="flex justify-between gap-4 border-b border-[#ECEEE8] pb-2">
                      <dt className="text-[#5E6660]">File Size</dt>
                      <dd className="font-mono-tabular text-[#252C28]">
                        {(fileSizeBytes / 1024).toFixed(1)} KB
                      </dd>
                    </div>
                    <div className="flex justify-between gap-4 border-b border-[#ECEEE8] pb-2">
                      <dt className="text-[#5E6660]">Active Checkpoint</dt>
                      <dd className="font-mono-tabular text-[#252C28]">
                        {prediction.checkpoint_name}
                        {prediction.checkpoint_epoch !== null
                          ? ` (Epoch ${prediction.checkpoint_epoch})`
                          : ''}
                      </dd>
                    </div>
                    <div className="flex justify-between gap-4 border-b border-[#ECEEE8] pb-2">
                      <dt className="text-[#5E6660]">Compute Device</dt>
                      <dd className="font-mono-tabular text-[#252C28]">
                        {prediction.device.toUpperCase()}
                      </dd>
                    </div>
                  </dl>

                  <div className="rounded-xl border border-[#E2E4DD] bg-[#F8F8F5] p-4 text-xs leading-relaxed text-[#4E5650]">
                    <p className="font-semibold text-[#252C28]">
                      Preprocessing Pipeline Applied
                    </p>
                    <p className="mt-1.5 font-mono-tabular text-[11px]">
                      {prediction.preprocessing}
                    </p>
                    <p className="mt-2.5 text-[#616963]">
                      Note: Confidence values reflect the model&apos;s per-image softmax
                      output across the 5 APTOS severity classes and do not represent
                      clinical sensitivity, specificity, or population accuracy.
                    </p>
                  </div>
                </div>
              </div>
            </motion.section>
          )}
        </AnimatePresence>

        {/* Medical Disclaimer */}
        <MedicalDisclaimer />
      </div>
    </div>
  );
}
