import { motion } from 'framer-motion';
import { ArrowRight, ChevronDown, Info } from 'lucide-react';
import { Link } from 'react-router-dom';
import { Tooltip } from './Tooltip';

export function HeroSection() {
  const scrollToTechnology = () => {
    const el = document.getElementById('technology');
    if (el) {
      el.scrollIntoView({ behavior: 'smooth' });
    }
  };

  return (
    <section className="relative overflow-hidden border-b border-[#E2E4DD] bg-[#F8F8F5]">
      {/* Soft organic sage aura seamlessly integrated into background */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute -top-28 -right-20 h-[540px] w-[540px] rounded-full bg-[#DCE6DC]/50 blur-3xl"
      />
      <div
        aria-hidden="true"
        className="pointer-events-none absolute bottom-0 left-1/4 h-72 w-72 rounded-full bg-[#F3F2EC]/80 blur-2xl"
      />

      <div className="relative mx-auto max-w-7xl px-4 py-14 sm:px-6 sm:py-20 lg:px-8 lg:py-24">
        <div className="grid items-center gap-12 lg:grid-cols-12 lg:gap-14">
          {/* Left Editorial Column */}
          <motion.div
            initial={{ opacity: 0, y: 16 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.55, ease: [0.22, 1, 0.36, 1] }}
            className="lg:col-span-7"
          >
            <div className="inline-flex items-center gap-3 text-xs font-medium tracking-[0.14em] text-[#244C43] uppercase">
              <span className="h-px w-8 bg-[#244C43]/50" />
              <span>Ophthalmic Computer Vision Research</span>
            </div>

            <h1 className="font-serif-editorial mt-5 text-4xl leading-[1.07] text-[#222925] sm:text-5xl lg:text-[3.6rem]">
              A clearer perspective on retinal health.
            </h1>

            <p className="mt-6 max-w-xl text-base leading-[1.7] text-[#525A54] sm:text-[17px]">
              RetinaSense applies a trained EfficientNet-B1 deep learning pipeline to
              retinal fundus photography, classifying diabetic retinopathy across five
              severity grades with deterministic CLAHE preprocessing and Grad-CAM spatial
              explainability.
            </p>

            <div className="mt-9 flex flex-wrap items-center gap-3.5">
              <Link
                to="/analyze"
                className="group inline-flex h-12 items-center gap-2 rounded-lg bg-[#244C43] px-6 text-sm font-medium text-[#F8F8F5] shadow-xs transition-all duration-200 hover:bg-[#1B3B34] hover:shadow-sm active:scale-[0.98]"
              >
                Analyze a Retinal Image
                <ArrowRight className="h-4 w-4 transition-transform duration-200 group-hover:translate-x-0.5" />
              </Link>

              <button
                type="button"
                onClick={scrollToTechnology}
                className="inline-flex h-12 items-center gap-2 rounded-lg border border-[#CFD5CD] bg-[#FFFFFF]/85 px-5 text-sm font-medium text-[#303833] transition-all duration-200 hover:border-[#244C43]/45 hover:bg-[#F3F2EC] active:scale-[0.98]"
              >
                Explore the Technology
                <ChevronDown className="h-4 w-4 text-[#5C645E]" />
              </button>
            </div>

            {/* Refined Minimalist Specification Strip */}
            <dl className="mt-12 grid max-w-xl grid-cols-1 gap-5 border-t border-[#E2E4DD] pt-7 sm:grid-cols-3 sm:gap-0">
              <div className="sm:pr-5">
                <dt className="flex items-center gap-1.5 text-[11px] font-medium tracking-wider text-[#6E7670] uppercase">
                  <span>Architecture</span>
                  <Tooltip content="PyTorch torchvision EfficientNet-B1 backbone with preserved dropout and a 5-class linear head.">
                    <button
                      type="button"
                      aria-label="Architecture details"
                      className="text-[#858C86] hover:text-[#244C43]"
                    >
                      <Info className="h-3 w-3" />
                    </button>
                  </Tooltip>
                </dt>
                <dd className="font-heading mt-1.5 text-[15px] font-semibold text-[#252C28]">
                  EfficientNet-B1
                </dd>
                <dd className="mt-0.5 text-[11px] text-[#6E7670]">
                  PyTorch · 5-class head
                </dd>
              </div>

              <div className="border-t border-[#E2E4DD] pt-4 sm:border-t-0 sm:border-l sm:px-5 sm:pt-0">
                <dt className="text-[11px] font-medium tracking-wider text-[#6E7670] uppercase">
                  Grading Scale
                </dt>
                <dd className="font-heading mt-1.5 text-[15px] font-semibold text-[#252C28]">
                  5 DR Categories
                </dd>
                <dd className="mt-0.5 text-[11px] text-[#6E7670]">
                  APTOS 2019 ordinal scale
                </dd>
              </div>

              <div className="border-t border-[#E2E4DD] pt-4 sm:border-t-0 sm:border-l sm:pl-5 sm:pt-0">
                <dt className="flex items-center gap-1.5 text-[11px] font-medium tracking-wider text-[#6E7670] uppercase">
                  <span>Preprocessing</span>
                  <Tooltip content="Contrast Limited Adaptive Histogram Equalization on CIE LAB luminance channel before 224×224 resizing.">
                    <button
                      type="button"
                      aria-label="Preprocessing details"
                      className="text-[#858C86] hover:text-[#244C43]"
                    >
                      <Info className="h-3 w-3" />
                    </button>
                  </Tooltip>
                </dt>
                <dd className="font-heading mt-1.5 text-[15px] font-semibold text-[#252C28]">
                  CLAHE · 224×224
                </dd>
                <dd className="mt-0.5 text-[11px] text-[#6E7670]">
                  LAB luminance normalized
                </dd>
              </div>
            </dl>
          </motion.div>

          {/* Right Editorial Specimen Plate */}
          <motion.div
            initial={{ opacity: 0, scale: 0.97, y: 10 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            transition={{ duration: 0.65, delay: 0.08, ease: [0.22, 1, 0.36, 1] }}
            className="lg:col-span-5"
          >
            <div className="relative mx-auto max-w-md lg:max-w-none">
              {/* Soft background halo linking specimen frame to ivory canvas */}
              <div
                aria-hidden="true"
                className="pointer-events-none absolute -inset-4 rounded-3xl bg-gradient-to-br from-[#DCE6DC]/45 via-[#F3F2EC]/60 to-transparent blur-xl"
              />

              <div className="relative rounded-2xl border border-[#D8DDD5] bg-[#F3F2EC]/95 p-4 shadow-sm transition-shadow duration-300 hover:shadow-md sm:p-6">
                <div className="mb-3.5 flex items-center justify-between text-[11px] font-medium tracking-wider text-[#666E68] uppercase">
                  <span>APTOS 2019 Fundus Specimen</span>
                  <span className="font-mono-tabular text-[#244C43]">RGB · 1050×1050</span>
                </div>

                <div className="group relative overflow-hidden rounded-xl border border-[#2C332F]/20 bg-[#0E1110] p-3">
                  <div
                    aria-hidden="true"
                    className="pointer-events-none absolute inset-3 z-10 rounded-lg border border-[#DCE6DC]/15 transition-colors duration-300 group-hover:border-[#DCE6DC]/30"
                  />
                  <motion.img
                    src="/images/hero-fundus.png"
                    alt="High-resolution retinal fundus photograph displaying optic disc, macula, and retinal vasculature"
                    whileHover={{ scale: 1.025 }}
                    transition={{ duration: 0.45, ease: [0.22, 1, 0.36, 1] }}
                    className="mx-auto aspect-square w-full rounded-lg object-contain"
                  />
                </div>

                <div className="mt-4 flex items-center justify-between gap-4 border-t border-[#E2E4DD] pt-3.5 text-xs text-[#59615B]">
                  <div>
                    <p className="font-medium text-[#303833]">
                      Optic Disc &amp; Macular Arcade
                    </p>
                    <p className="text-[11px] text-[#6E7670]">
                      Evaluated via LAB luminance CLAHE prior to inference
                    </p>
                  </div>
                  <span className="shrink-0 rounded-md border border-[#C6D5C8] bg-[#E8F0E9] px-2.5 py-1 font-mono-tabular text-[11px] font-medium text-[#244C43]">
                    Grade 0 Ref
                  </span>
                </div>
              </div>
            </div>
          </motion.div>
        </div>
      </div>
    </section>
  );
}
