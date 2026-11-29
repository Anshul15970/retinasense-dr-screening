import { useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import { EyeOff, ZoomIn, ZoomOut, RotateCcw, Columns2, Layers } from 'lucide-react';
import type { PredictionResponse } from '../types/prediction';

type ViewMode = 'overlay' | 'side-by-side' | 'heatmap' | 'original' | 'preprocessed';

interface GradCAMViewerProps {
  originalImageDataUrl: string;
  prediction: PredictionResponse;
}

export function GradCAMViewer({
  originalImageDataUrl,
  prediction,
}: GradCAMViewerProps) {
  const gradcamReady =
    prediction.gradcam_available &&
    Boolean(prediction.gradcam_heatmap) &&
    Boolean(prediction.gradcam_overlay);

  const [mode, setMode] = useState<ViewMode>(gradcamReady ? 'overlay' : 'original');
  const [overlayOpacity, setOverlayOpacity] = useState<number>(65);
  const [zoom, setZoom] = useState<number>(1);
  const [useClaheBase, setUseClaheBase] = useState<boolean>(false);

  const availableTabs: { id: ViewMode; label: string; requiresGradcam?: boolean }[] = [
    { id: 'original', label: 'Original Fundus' },
    { id: 'overlay', label: 'Grad-CAM Overlay', requiresGradcam: true },
    { id: 'heatmap', label: 'Grad-CAM Heatmap', requiresGradcam: true },
    { id: 'side-by-side', label: 'Side-by-Side', requiresGradcam: true },
    { id: 'preprocessed', label: 'CLAHE Input (224×224)', requiresGradcam: true },
  ];

  const visibleTabs = availableTabs.filter(
    (tab) => !tab.requiresGradcam || gradcamReady
  );

  const activeBaseImage =
    useClaheBase && prediction.preprocessed_image
      ? prediction.preprocessed_image
      : originalImageDataUrl;

  return (
    <motion.section
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.45, delay: 0.12, ease: [0.22, 1, 0.36, 1] }}
      className="rounded-2xl border border-[#DCE0D8] bg-[#FFFFFF] p-6 shadow-xs"
    >
      <div className="flex flex-wrap items-start justify-between gap-4 border-b border-[#ECEEE8] pb-4">
        <div>
          <p className="text-[11px] font-semibold tracking-wider text-[#244C43] uppercase">
            Visual Explainability
          </p>
          <h3 className="font-heading mt-1 text-lg font-semibold text-[#252C28]">
            Retinal Image &amp; Grad-CAM Analysis
          </h3>
        </div>

        {/* Zoom Toolbar */}
        <div className="flex h-9 items-center rounded-lg border border-[#E2E4DD] bg-[#F8F8F5] px-0.5">
          <button
            type="button"
            onClick={() => setZoom((z) => Math.max(1, Number((z - 0.25).toFixed(2))))}
            disabled={zoom <= 1}
            title="Zoom out"
            aria-label="Zoom out visual"
            className="rounded-md p-1.5 text-[#49514B] hover:bg-[#E9ECE6] disabled:opacity-40"
          >
            <ZoomOut className="h-4 w-4" />
          </button>
          <span className="font-mono-tabular min-w-[3rem] text-center text-xs font-medium text-[#303833]">
            {Math.round(zoom * 100)}%
          </span>
          <button
            type="button"
            onClick={() => setZoom((z) => Math.min(3, Number((z + 0.25).toFixed(2))))}
            disabled={zoom >= 3}
            title="Zoom in"
            aria-label="Zoom in visual"
            className="rounded-md p-1.5 text-[#49514B] hover:bg-[#E9ECE6] disabled:opacity-40"
          >
            <ZoomIn className="h-4 w-4" />
          </button>
          <button
            type="button"
            onClick={() => setZoom(1)}
            disabled={zoom === 1}
            title="Reset zoom"
            aria-label="Reset visual zoom"
            className="rounded-md p-1.5 text-[#49514B] hover:bg-[#E9ECE6] disabled:opacity-40"
          >
            <RotateCcw className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* Mode Switcher */}
      <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap gap-1.5" role="tablist" aria-label="Visualization mode">
          {visibleTabs.map((tab) => {
            const active = mode === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                role="tab"
                aria-selected={active}
                onClick={() => setMode(tab.id)}
                className={`h-8.5 rounded-lg px-3 text-xs font-medium transition-all ${
                  active
                    ? 'bg-[#244C43] text-[#F8F8F5] shadow-xs'
                    : 'border border-[#E2E4DD] bg-[#F8F8F5] text-[#525A54] hover:border-[#C7D0C6] hover:bg-[#EDF3EE] hover:text-[#244C43]'
                }`}
              >
                {tab.label}
              </button>
            );
          })}
        </div>

        {(mode === 'overlay' || mode === 'side-by-side') && gradcamReady && (
          <div className="flex flex-wrap items-center gap-4 text-xs text-[#555D57]">
            <label className="flex items-center gap-2">
              <Layers className="h-3.5 w-3.5 text-[#244C43]" />
              <span>Opacity</span>
              <input
                type="range"
                min={0}
                max={100}
                value={overlayOpacity}
                onChange={(e) => setOverlayOpacity(Number(e.target.value))}
                className="w-24 accent-[#244C43]"
              />
              <span className="font-mono-tabular w-9 text-right">
                {overlayOpacity}%
              </span>
            </label>

            {prediction.preprocessed_image && (
              <label className="flex cursor-pointer items-center gap-1.5 rounded-md border border-[#E2E4DD] bg-[#F8F8F5] px-2.5 py-1 hover:border-[#C5CEC4]">
                <input
                  type="checkbox"
                  checked={useClaheBase}
                  onChange={(e) => setUseClaheBase(e.target.checked)}
                  className="h-3.5 w-3.5 rounded accent-[#244C43]"
                />
                <span>CLAHE base</span>
              </label>
            )}
          </div>
        )}
      </div>

      {/* Viewer Canvas */}
      <div className="mt-4">
        {!gradcamReady && (
          <div className="mb-4 flex items-start gap-3 rounded-xl border border-[#DCE0D8] bg-[#F3F2EC] px-4 py-3 text-xs text-[#555D57]">
            <EyeOff className="mt-0.5 h-4 w-4 shrink-0 text-[#6B736D]" />
            <div>
              <p className="font-semibold text-[#303833]">
                Grad-CAM Visualization Unavailable
              </p>
              <p className="mt-0.5 leading-relaxed">
                Grad-CAM was not generated for this prediction run. Enable &ldquo;Generate
                Grad-CAM Explanation&rdquo; in the Analysis Workspace to inspect real
                convolutional activation maps.
              </p>
            </div>
          </div>
        )}

        <AnimatePresence mode="wait">
          {mode === 'side-by-side' && gradcamReady ? (
            <motion.div
              key="side-by-side"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              transition={{ duration: 0.18 }}
              className="grid gap-4 sm:grid-cols-2"
            >
              <div className="overflow-hidden rounded-xl border border-[#2C332F]/20 bg-[#121614] p-3">
                <div className="mb-2 flex items-center justify-between text-[11px] text-[#B8C2BA]">
                  <span>Original Fundus</span>
                  <span className="font-mono-tabular">
                    {prediction.original_dimensions[0]}×{prediction.original_dimensions[1]}
                  </span>
                </div>
                <div className="flex h-[280px] items-center justify-center overflow-hidden sm:h-[320px]">
                  <img
                    src={originalImageDataUrl}
                    alt="Original uploaded fundus"
                    style={{ transform: `scale(${zoom})` }}
                    className="max-h-full max-w-full object-contain transition-transform duration-150"
                  />
                </div>
              </div>

              <div className="overflow-hidden rounded-xl border border-[#2C332F]/20 bg-[#121614] p-3">
                <div className="mb-2 flex items-center justify-between text-[11px] text-[#B8C2BA]">
                  <span className="flex items-center gap-1.5">
                    <Columns2 className="h-3 w-3" />
                    Grad-CAM Overlay ({prediction.predicted_label})
                  </span>
                  <span className="font-mono-tabular">features[-1]</span>
                </div>
                <div className="relative flex h-[280px] items-center justify-center overflow-hidden sm:h-[320px]">
                  <div
                    className="relative flex h-full w-full items-center justify-center transition-transform duration-150"
                    style={{ transform: `scale(${zoom})` }}
                  >
                    <div className="relative inline-flex max-h-full max-w-full items-center justify-center">
                      <img
                        src={activeBaseImage}
                        alt="Base fundus for Grad-CAM comparison"
                        className="max-h-[280px] max-w-full object-contain sm:max-h-[320px]"
                      />
                      {prediction.gradcam_alpha_heatmap && (
                        <img
                          src={prediction.gradcam_alpha_heatmap}
                          alt="Grad-CAM activation overlay"
                          style={{ opacity: overlayOpacity / 100 }}
                          className="pointer-events-none absolute inset-0 h-full w-full object-fill"
                        />
                      )}
                    </div>
                  </div>
                </div>
              </div>
            </motion.div>
          ) : (
            <motion.div
              key={mode}
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              transition={{ duration: 0.18 }}
              className="overflow-hidden rounded-xl border border-[#2C332F]/20 bg-[#121614] p-3 sm:p-4"
            >
              <div className="relative flex h-[340px] w-full items-center justify-center overflow-hidden sm:h-[400px]">
                {mode === 'original' && (
                  <img
                    src={originalImageDataUrl}
                    alt="Original uploaded retinal fundus"
                    style={{ transform: `scale(${zoom})` }}
                    className="max-h-full max-w-full object-contain transition-transform duration-150"
                  />
                )}

                {mode === 'preprocessed' && prediction.preprocessed_image && (
                  <img
                    src={prediction.preprocessed_image}
                    alt="CLAHE preprocessed 224x224 fundus image"
                    style={{ transform: `scale(${zoom})` }}
                    className="max-h-full max-w-full object-contain transition-transform duration-150"
                  />
                )}

                {mode === 'heatmap' && prediction.gradcam_heatmap && (
                  <img
                    src={prediction.gradcam_heatmap}
                    alt="Grad-CAM spatial activation heatmap"
                    style={{ transform: `scale(${zoom})` }}
                    className="max-h-full max-w-full object-contain transition-transform duration-150"
                  />
                )}

                {mode === 'overlay' && gradcamReady && (
                  <div
                    className="relative flex h-full w-full items-center justify-center transition-transform duration-150"
                    style={{ transform: `scale(${zoom})` }}
                  >
                    {useClaheBase &&
                    prediction.gradcam_overlay &&
                    overlayOpacity === 65 ? (
                      <img
                        src={prediction.gradcam_overlay}
                        alt="Grad-CAM overlay on CLAHE preprocessed image"
                        className="max-h-full max-w-full object-contain"
                      />
                    ) : (
                      <div className="relative inline-flex max-h-full max-w-full items-center justify-center">
                        <img
                          src={activeBaseImage}
                          alt="Fundus image with Grad-CAM attention map"
                          className="max-h-[340px] max-w-full object-contain sm:max-h-[400px]"
                        />
                        {prediction.gradcam_alpha_heatmap && (
                          <img
                            src={prediction.gradcam_alpha_heatmap}
                            alt="Grad-CAM attention heatmap"
                            style={{ opacity: overlayOpacity / 100 }}
                            className="pointer-events-none absolute inset-0 h-full w-full object-fill"
                          />
                        )}
                      </div>
                    )}
                  </div>
                )}
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </div>

      {gradcamReady && (
        <div className="mt-3.5 flex flex-wrap items-center justify-between gap-3 text-[11px] text-[#666E68]">
          <span>
            Saliency computed via Grad-CAM on{' '}
            <code className="font-mono-tabular text-[#303833]">model.features[-1]</code>{' '}
            for <strong className="font-medium text-[#303833]">{prediction.predicted_label}</strong>.
          </span>
          <div className="flex items-center gap-2">
            <span>Low activation</span>
            <span
              aria-hidden="true"
              className="h-2 w-24 rounded-full"
              style={{
                background:
                  'linear-gradient(90deg, #1b3b73 0%, #2aa876 45%, #e5b824 75%, #c93b2b 100%)',
              }}
            />
            <span>High activation</span>
          </div>
        </div>
      )}
    </motion.section>
  );
}
