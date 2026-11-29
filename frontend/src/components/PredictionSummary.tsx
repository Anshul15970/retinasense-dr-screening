import { motion } from 'framer-motion';
import { Clock, Cpu, Info, Layers, Maximize2, ShieldCheck } from 'lucide-react';
import { getSeverityMeta } from '../constants/severity';
import type { PredictionResponse } from '../types/prediction';
import { Tooltip } from './Tooltip';

interface PredictionSummaryProps {
  prediction: PredictionResponse;
  fileName: string;
}

export function PredictionSummary({ prediction, fileName }: PredictionSummaryProps) {
  const grade = getSeverityMeta(prediction.predicted_class);
  const confidencePct = (prediction.confidence * 100).toFixed(2);
  const formattedTime = new Date(prediction.timestamp).toLocaleString(undefined, {
    dateStyle: 'medium',
    timeStyle: 'medium',
  });

  return (
    <motion.section
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.4, ease: [0.22, 1, 0.36, 1] }}
      style={{ borderLeftColor: grade.accentColor }}
      className="rounded-2xl border border-[#DCE0D8] border-l-4 bg-[#FFFFFF] p-6 shadow-xs sm:p-8"
    >
      <div className="grid gap-8 lg:grid-cols-12 lg:items-start">
        {/* Primary Severity Assessment */}
        <div className="lg:col-span-7">
          <div className="flex flex-wrap items-center gap-2.5">
            <span
              className="inline-flex items-center gap-2 rounded-md border px-3 py-1 text-xs font-semibold"
              style={{
                backgroundColor: grade.softBg,
                borderColor: grade.borderColor,
                color: grade.badgeText,
              }}
            >
              <span
                className="h-2 w-2 rounded-full"
                style={{ backgroundColor: grade.accentColor }}
              />
              <span className="font-mono-tabular">{grade.shortCode}</span>
              <span>&middot;</span>
              <span>DR Category {prediction.predicted_class}</span>
            </span>

            <span className="rounded-md border border-[#E2E4DD] bg-[#F8F8F5] px-2.5 py-1 text-xs font-medium text-[#5A625C]">
              AI Research Screening Result
            </span>
          </div>

          <h2 className="font-serif-editorial mt-4 text-3xl text-[#222925] sm:text-[2.45rem]">
            {prediction.predicted_label}
          </h2>
          <p className="font-heading mt-1 text-base font-semibold text-[#3C443E]">
            {grade.clinicalName}
          </p>

          <p className="mt-4 max-w-2xl text-sm leading-[1.7] text-[#525A54]">
            {grade.researchContext}
          </p>

          <div
            className="mt-5 rounded-xl border px-4 py-3.5 text-xs leading-relaxed"
            style={{
              backgroundColor: grade.softBg,
              borderColor: grade.borderColor,
              color: grade.badgeText,
            }}
          >
            <span className="font-semibold">Screening Context: </span>
            {grade.observationalNote}
          </div>
        </div>

        {/* Confidence & Model Telemetry Card */}
        <div className="rounded-xl border border-[#E2E4DD] bg-[#F8F8F5] p-5 lg:col-span-5">
          <div className="border-b border-[#E2E4DD] pb-4">
            <div className="flex items-baseline justify-between gap-3">
              <div className="min-w-0">
                <p className="flex items-center gap-1.5 text-[11px] font-semibold tracking-wider text-[#68706A] uppercase">
                  <span>Model Softmax Confidence</span>
                  <Tooltip content="Per-image softmax probability assigned by the model to the top predicted severity grade. Not a clinical accuracy metric.">
                    <button
                      type="button"
                      aria-label="About softmax confidence"
                      className="text-[#858C86] hover:text-[#244C43]"
                    >
                      <Info className="h-3.5 w-3.5" />
                    </button>
                  </Tooltip>
                </p>
                <p className="mt-1 truncate text-xs text-[#6B736D]" title={fileName}>
                  {fileName}
                </p>
              </div>
              <p
                className="font-mono-tabular shrink-0 text-3xl font-semibold tracking-tight"
                style={{ color: grade.accentColor }}
              >
                {confidencePct}%
              </p>
            </div>

            {/* Proportional confidence bar */}
            <div className="mt-3 h-1.5 w-full overflow-hidden rounded-full bg-[#E3E6DF]">
              <motion.div
                initial={{ width: 0 }}
                animate={{ width: `${Math.min(100, Math.max(2, prediction.confidence * 100))}%` }}
                transition={{ duration: 0.55, ease: [0.22, 1, 0.36, 1] }}
                className="h-full rounded-full"
                style={{ backgroundColor: grade.accentColor }}
              />
            </div>
          </div>

          <dl className="mt-4 space-y-2.5 text-xs">
            <div className="flex items-center justify-between gap-4">
              <dt className="flex items-center gap-1.5 text-[#5E6660]">
                <Layers className="h-3.5 w-3.5 text-[#244C43]" />
                Architecture
              </dt>
              <dd className="font-mono-tabular font-medium text-[#252C28]">
                {prediction.model_architecture}
              </dd>
            </div>

            <div className="flex items-center justify-between gap-4">
              <dt className="flex items-center gap-1.5 text-[#5E6660]">
                <ShieldCheck className="h-3.5 w-3.5 text-[#244C43]" />
                Checkpoint Version
              </dt>
              <dd className="font-mono-tabular text-right font-medium text-[#252C28]">
                {prediction.model_version}
              </dd>
            </div>

            <div className="flex items-center justify-between gap-4">
              <dt className="flex items-center gap-1.5 text-[#5E6660]">
                <Maximize2 className="h-3.5 w-3.5 text-[#244C43]" />
                Model Input / Source
              </dt>
              <dd className="font-mono-tabular text-right font-medium text-[#252C28]">
                {prediction.input_dimensions[0]}×{prediction.input_dimensions[1]} px (from{' '}
                {prediction.original_dimensions[0]}×{prediction.original_dimensions[1]})
              </dd>
            </div>

            <div className="flex items-center justify-between gap-4">
              <dt className="flex items-center gap-1.5 text-[#5E6660]">
                <Cpu className="h-3.5 w-3.5 text-[#244C43]" />
                Inference Duration
              </dt>
              <dd className="font-mono-tabular font-medium text-[#252C28]">
                {prediction.inference_time_ms.toFixed(2)} ms ({prediction.device.toUpperCase()})
              </dd>
            </div>

            <div className="flex items-center justify-between gap-4">
              <dt className="flex items-center gap-1.5 text-[#5E6660]">
                <Clock className="h-3.5 w-3.5 text-[#244C43]" />
                Timestamp
              </dt>
              <dd className="font-mono-tabular text-right font-medium text-[#252C28]">
                {formattedTime}
              </dd>
            </div>
          </dl>
        </div>
      </div>
    </motion.section>
  );
}
