import { useEffect, useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';

const LOADING_MESSAGES = [
  'Preparing retinal image...',
  'Processing image features...',
  'Evaluating severity...',
  'Generating analysis...',
];

export function AnalysisLoader() {
  const [messageIndex, setMessageIndex] = useState(0);

  useEffect(() => {
    const timer = window.setInterval(() => {
      setMessageIndex((prev) => (prev + 1) % LOADING_MESSAGES.length);
    }, 1500);
    return () => window.clearInterval(timer);
  }, []);

  return (
    <motion.div
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0 }}
      transition={{ duration: 0.2 }}
      role="status"
      aria-live="polite"
      className="absolute inset-0 z-20 flex flex-col items-center justify-center rounded-2xl bg-[#F8F8F5]/92 px-6 text-center backdrop-blur-sm"
    >
      {/* Subtle optical reticle animation */}
      <div className="relative flex h-20 w-20 items-center justify-center">
        <motion.span
          animate={{ scale: [0.92, 1.08, 0.92], opacity: [0.4, 0.85, 0.4] }}
          transition={{ duration: 2.2, repeat: Infinity, ease: 'easeInOut' }}
          className="absolute inset-0 rounded-full border border-[#244C43]/35"
        />
        <motion.span
          animate={{ rotate: 360 }}
          transition={{ duration: 5, repeat: Infinity, ease: 'linear' }}
          className="absolute inset-2 rounded-full border-2 border-transparent border-t-[#244C43] border-r-[#A9B9A6]"
        />
        <span className="h-2.5 w-2.5 rounded-full bg-[#244C43]" />
      </div>

      {/* Cycling presentation message */}
      <div className="mt-6 h-7 overflow-hidden">
        <AnimatePresence mode="wait">
          <motion.p
            key={messageIndex}
            initial={{ opacity: 0, y: 6 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -6 }}
            transition={{ duration: 0.25 }}
            className="font-heading text-base font-semibold text-[#252C28]"
          >
            {LOADING_MESSAGES[messageIndex]}
          </motion.p>
        </AnimatePresence>
      </div>

      {/* Subtle indeterminate sweep bar (never fake percentages) */}
      <div className="mt-4 h-1 w-56 overflow-hidden rounded-full bg-[#DCE2DA]">
        <motion.div
          animate={{ x: ['-100%', '180%'] }}
          transition={{ duration: 1.5, repeat: Infinity, ease: 'easeInOut' }}
          className="h-full w-1/2 rounded-full bg-[#244C43]"
        />
      </div>

      <p className="mt-4 max-w-xs text-xs leading-relaxed text-[#616963]">
        Running deterministic CLAHE preprocessing, EfficientNet-B1 inference, and Grad-CAM
        map computation on the backend.
      </p>
    </motion.div>
  );
}
