import { motion } from 'framer-motion';

const PIPELINE_STEPS = [
  {
    step: '01',
    title: 'Fundus Image Intake',
    detail:
      'Accepts clinical or benchmark retinal fundus photographs in JPG, JPEG, or PNG format while preserving aspect ratio for visual inspection.',
  },
  {
    step: '02',
    title: 'CLAHE Luminance Enhancement',
    detail:
      'Converts RGB imagery to CIE LAB space, applies Contrast Limited Adaptive Histogram Equalization (clipLimit 2.0, 8×8 grid) on the L-channel, and resizes to 224×224 px.',
  },
  {
    step: '03',
    title: 'EfficientNet-B1 Classification',
    detail:
      'Passes ImageNet-normalized tensors through the trained EfficientNet-B1 backbone to compute logits and calibrated softmax probabilities across all 5 DR grades.',
  },
  {
    step: '04',
    title: 'Grad-CAM Attribution',
    detail:
      'Extracts gradient-weighted activations from the final convolutional block (features[-1]) to highlight retinal regions influencing the predicted severity grade.',
  },
];

export function FeatureSection() {
  return (
    <>
      {/* About the Project */}
      <section className="border-b border-[#E2E4DD] bg-[#F8F8F5] py-16 sm:py-22">
        <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
          <motion.div
            initial={{ opacity: 0, y: 16 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true, amount: 0.25 }}
            transition={{ duration: 0.5, ease: [0.22, 1, 0.36, 1] }}
            className="grid gap-10 lg:grid-cols-12 lg:gap-14"
          >
            <div className="lg:col-span-5">
              <p className="text-xs font-semibold tracking-[0.14em] text-[#244C43] uppercase">
                About the Project
              </p>
              <h2 className="font-serif-editorial mt-3 text-3xl leading-[1.15] text-[#252C28] sm:text-4xl">
                Designed for transparent ophthalmic research screening.
              </h2>
            </div>

            <div className="space-y-5 text-[15px] leading-[1.75] text-[#4E5650] lg:col-span-7">
              <p>
                Diabetic retinopathy is a progressive microvascular complication of diabetes
                and a leading cause of preventable vision impairment worldwide. Early
                identification of non-proliferative changes—such as microaneurysms and
                intraretinal hemorrhages—relies on consistent inspection of retinal fundus
                photographs.
              </p>
              <p>
                RetinaSense serves as an experimental research interface built directly on
                top of our PyTorch computer vision pipeline trained on the APTOS 2019
                blindness detection dataset. Rather than obscuring predictions behind
                opaque labels, every screening output surfaces the full five-class
                probability distribution, preprocessing provenance, and spatial Grad-CAM
                activation maps.
              </p>
            </div>
          </motion.div>
        </div>
      </section>

      {/* How the Screening Process Works */}
      <section className="border-b border-[#E2E4DD] bg-[#F3F2EC] py-16 sm:py-22">
        <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
          <motion.div
            initial={{ opacity: 0, y: 12 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true, amount: 0.2 }}
            transition={{ duration: 0.45 }}
            className="max-w-2xl"
          >
            <p className="text-xs font-semibold tracking-[0.14em] text-[#244C43] uppercase">
              Screening Workflow
            </p>
            <h2 className="font-heading mt-3 text-2xl font-semibold text-[#252C28] sm:text-3xl">
              From raw fundus capture to structured severity report
            </h2>
          </motion.div>

          <div className="mt-12 grid gap-8 md:grid-cols-2 lg:grid-cols-4">
            {PIPELINE_STEPS.map((item, idx) => (
              <motion.div
                key={item.step}
                initial={{ opacity: 0, y: 14 }}
                whileInView={{ opacity: 1, y: 0 }}
                viewport={{ once: true, amount: 0.2 }}
                transition={{
                  duration: 0.45,
                  delay: idx * 0.07,
                  ease: [0.22, 1, 0.36, 1],
                }}
                className="group relative border-t-2 border-[#CFD5CD] pt-5 transition-colors duration-200 hover:border-[#244C43]"
              >
                <div className="flex items-center justify-between">
                  <span className="font-mono-tabular text-xs font-semibold tracking-wider text-[#244C43]">
                    STEP {item.step}
                  </span>
                  <span className="h-1.5 w-1.5 rounded-full bg-[#A9B9A6] transition-colors group-hover:bg-[#244C43]" />
                </div>
                <h3 className="font-heading mt-3 text-lg font-semibold text-[#303833]">
                  {item.title}
                </h3>
                <p className="mt-2.5 text-sm leading-relaxed text-[#58605A]">
                  {item.detail}
                </p>
              </motion.div>
            ))}
          </div>
        </div>
      </section>
    </>
  );
}
