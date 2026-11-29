import { useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import { ChevronDown, Info } from 'lucide-react';
import { Tooltip } from './Tooltip';

interface MethodologyItem {
  id: string;
  title: string;
  subtitle: string;
  content: string[];
}

const METHODOLOGY_ITEMS: MethodologyItem[] = [
  {
    id: 'dataset',
    title: 'Dataset Curation & Stratified Splitting',
    subtitle: 'APTOS 2019 · 3,504 deduplicated retinal fundus images',
    content: [
      'The model was developed using the APTOS 2019 diabetic retinopathy fundus dataset after duplicate auditing and clean manifest construction (2,803 training, 350 validation, and 351 held-out test samples).',
      'Because screening cohorts exhibit natural class imbalance (Grade 0 accounts for over half of observations), split stratification preserves class proportions across training, validation, and test partitions.',
    ],
  },
  {
    id: 'preprocessing',
    title: 'Deterministic CLAHE & Normalization Pipeline',
    subtitle: 'CIE LAB L-channel enhancement · 224 × 224 px',
    content: [
      'Raw fundus photography varies significantly in illumination and camera optics. During preprocessing, images are converted to CIE LAB color space and Contrast Limited Adaptive Histogram Equalization (clipLimit 2.0, 8×8 tile grid) is applied strictly to the luminance (L) channel.',
      'Enhanced images are converted back to RGB, resized to 224 × 224 pixels via area interpolation (cv2.INTER_AREA), and standardized using ImageNet channel mean and standard deviation. Both the training evaluation pipeline and live API share this exact function.',
    ],
  },
  {
    id: 'training',
    title: 'Architecture, Loss Formulation & Hardware',
    subtitle: 'EfficientNet-B1 · Class-Weighted Focal Loss · RTX 4050 GPU',
    content: [
      'RetinaSense builds on PyTorch torchvision EfficientNet-B1, retaining its dropout regularization layer and replacing the final classification head with a 5-class linear projection.',
      'To mitigate class imbalance across minority grades (Mild, Severe, Proliferative), V2 training employs inverse-frequency class weights with Focal Loss (gamma = 2.0, label smoothing = 0.05) and AdamW optimization (lr = 2e-4, weight decay = 1e-4) on an NVIDIA RTX 4050 Laptop GPU.',
    ],
  },
  {
    id: 'explainability',
    title: 'Grad-CAM Visual Attribution & Validation Scope',
    subtitle: 'Convolutional saliency over features[-1] · Research status',
    content: [
      'For every analyzed image, Gradient-weighted Class Activation Mapping (Grad-CAM) captures forward activations and backpropagated gradients from the final convolutional feature block (model.features[-1]) with respect to the predicted class logit.',
      'This spatial heatmap highlights regions driving the model’s output—such as vascular lesions or the optic disc—for qualitative research review. The system has not undergone clinical trials or regulatory clearance and is strictly an experimental research aid.',
    ],
  },
];

interface TechSpecItem {
  label: string;
  value: string;
  tooltip?: string;
}

const TECH_SPECS: TechSpecItem[] = [
  { label: 'Model Architecture', value: 'EfficientNet-B1 (PyTorch)' },
  { label: 'Input Tensor Shape', value: '3 × 224 × 224 (RGB)' },
  {
    label: 'Luminance Filter',
    value: 'LAB CLAHE (2.0, 8×8 grid)',
    tooltip:
      'Contrast Limited Adaptive Histogram Equalization applied solely to the L channel in CIE LAB space.',
  },
  { label: 'Output Classes', value: '5 Ordinal DR Severity Grades' },
  { label: 'Training Hardware', value: 'NVIDIA RTX 4050 Laptop GPU' },
  {
    label: 'Explainability Hook',
    value: 'Grad-CAM on features[-1]',
    tooltip:
      'Captures activations and gradients from the final convolutional block of EfficientNet-B1.',
  },
];

export function ArchitectureAndMethodology() {
  const [openId, setOpenId] = useState<string>('dataset');

  return (
    <section
      id="technology"
      className="border-b border-[#E2E4DD] bg-[#F3F2EC] py-16 sm:py-24"
    >
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
        <div className="grid gap-12 lg:grid-cols-12 lg:gap-14">
          {/* Left Column: Model Architecture & Technical Specs */}
          <motion.div
            initial={{ opacity: 0, y: 14 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true, amount: 0.2 }}
            transition={{ duration: 0.45 }}
            className="lg:col-span-5"
          >
            <p className="text-xs font-semibold tracking-[0.14em] text-[#244C43] uppercase">
              Model Architecture &amp; Technology
            </p>
            <h2 className="font-serif-editorial mt-3 text-3xl leading-[1.15] text-[#252C28] sm:text-4xl">
              Grounded in reproducible computer vision engineering.
            </h2>
            <p className="mt-4 text-sm leading-relaxed text-[#555D57]">
              Inference in the web workspace loads the saved PyTorch checkpoint directly
              and executes the identical preprocessing routine used during model
              validation.
            </p>

            <div className="mt-8 rounded-2xl border border-[#DCDFD7] bg-[#FFFFFF] p-5 shadow-xs sm:p-6">
              <div className="flex items-center justify-between border-b border-[#ECEEE8] pb-3.5">
                <h3 className="font-heading text-xs font-semibold tracking-wider text-[#244C43] uppercase">
                  Pipeline Specification
                </h3>
                <span className="font-mono-tabular text-[11px] text-[#737B75]">
                  APTOS-2019
                </span>
              </div>
              <dl className="mt-2 divide-y divide-[#ECEEE8]">
                {TECH_SPECS.map((spec) => (
                  <div
                    key={spec.label}
                    className="flex items-baseline justify-between gap-4 rounded px-1 py-3 text-sm transition-colors hover:bg-[#FAFBF8]"
                  >
                    <dt className="flex items-center gap-1.5 text-xs font-medium text-[#5A625C]">
                      <span>{spec.label}</span>
                      {spec.tooltip && (
                        <Tooltip content={spec.tooltip}>
                          <button
                            type="button"
                            aria-label={`Details about ${spec.label}`}
                            className="text-[#858C86] hover:text-[#244C43]"
                          >
                            <Info className="h-3.5 w-3.5" />
                          </button>
                        </Tooltip>
                      )}
                    </dt>
                    <dd className="font-mono-tabular text-right text-xs font-medium text-[#222925] sm:text-[13px]">
                      {spec.value}
                    </dd>
                  </div>
                ))}
              </dl>
            </div>
          </motion.div>

          {/* Right Column: Expandable Research Methodology */}
          <motion.div
            initial={{ opacity: 0, y: 14 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true, amount: 0.2 }}
            transition={{ duration: 0.45, delay: 0.06 }}
            className="lg:col-span-7"
          >
            <div className="mb-6">
              <p className="text-xs font-semibold tracking-[0.14em] text-[#244C43] uppercase">
                Research Methodology
              </p>
              <h3 className="font-heading mt-2 text-xl font-semibold text-[#252C28]">
                Preprocessing, optimization &amp; explainability notes
              </h3>
            </div>

            <div className="space-y-3.5">
              {METHODOLOGY_ITEMS.map((item, idx) => {
                const isOpen = openId === item.id;
                return (
                  <div
                    key={item.id}
                    className={`overflow-hidden rounded-2xl border bg-[#FFFFFF] transition-all duration-200 ${
                      isOpen
                        ? 'border-[#244C43]/35 shadow-xs'
                        : 'border-[#DCDFD7] hover:border-[#C2CBC1]'
                    }`}
                  >
                    <button
                      type="button"
                      onClick={() => setOpenId(isOpen ? '' : item.id)}
                      aria-expanded={isOpen}
                      className="flex w-full items-center justify-between gap-4 px-5 py-4.5 text-left transition-colors hover:bg-[#FAFBF8]"
                    >
                      <div className="min-w-0">
                        <div className="flex items-center gap-2.5">
                          <span className="font-mono-tabular text-[11px] font-medium text-[#244C43]">
                            0{idx + 1}
                          </span>
                          <p className="font-heading text-[15px] font-semibold text-[#252C28] sm:text-base">
                            {item.title}
                          </p>
                        </div>
                        <p className="mt-1 pl-6 text-xs text-[#6B736D]">
                          {item.subtitle}
                        </p>
                      </div>

                      <span
                        className={`flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border transition-colors ${
                          isOpen
                            ? 'border-[#244C43]/25 bg-[#EDF3EE] text-[#244C43]'
                            : 'border-[#E2E4DD] bg-[#F8F8F5] text-[#59615B]'
                        }`}
                      >
                        <ChevronDown
                          className={`h-4 w-4 transition-transform duration-200 ${
                            isOpen ? 'rotate-180' : ''
                          }`}
                        />
                      </span>
                    </button>

                    <AnimatePresence initial={false}>
                      {isOpen && (
                        <motion.div
                          initial={{ height: 0, opacity: 0 }}
                          animate={{ height: 'auto', opacity: 1 }}
                          exit={{ height: 0, opacity: 0 }}
                          transition={{ duration: 0.25, ease: [0.22, 1, 0.36, 1] }}
                          className="overflow-hidden"
                        >
                          <div className="space-y-3 border-t border-[#ECEEE8] bg-[#FAFBF9] px-5 py-4.5 pl-11 text-sm leading-relaxed text-[#4E5650]">
                            {item.content.map((para, pIdx) => (
                              <p key={pIdx}>{para}</p>
                            ))}
                          </div>
                        </motion.div>
                      )}
                    </AnimatePresence>
                  </div>
                );
              })}
            </div>
          </motion.div>
        </div>
      </div>
    </section>
  );
}
