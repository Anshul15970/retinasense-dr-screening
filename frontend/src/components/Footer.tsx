import { Link } from 'react-router-dom';
import { MEDICAL_DISCLAIMER_TEXT } from '../constants/severity';

export function Footer() {
  return (
    <footer className="no-print border-t border-[#E2E4DD] bg-[#F3F2EC]">
      <div className="mx-auto max-w-7xl px-4 py-12 sm:px-6 lg:px-8">
        <div className="grid gap-10 md:grid-cols-12">
          <div className="md:col-span-5">
            <div className="flex items-center gap-2.5">
              <span className="h-2.5 w-2.5 rounded-full bg-[#244C43]" />
              <span className="font-heading text-base font-semibold text-[#303833]">
                RetinaSense
              </span>
            </div>
            <p className="mt-3 max-w-md text-sm leading-relaxed text-[#5E6660]">
              An academic medical computer vision interface for automated five-grade
              diabetic retinopathy severity screening using EfficientNet-B1, CLAHE
              luminance normalization, and Grad-CAM spatial attribution.
            </p>
          </div>

          <div className="md:col-span-3">
            <h3 className="font-heading text-xs font-semibold tracking-wider text-[#303833] uppercase">
              Navigation
            </h3>
            <ul className="mt-3 space-y-2 text-sm text-[#5E6660]">
              <li>
                <Link to="/" className="transition-colors hover:text-[#244C43]">
                  Overview
                </Link>
              </li>
              <li>
                <Link to="/analyze" className="transition-colors hover:text-[#244C43]">
                  Image Analysis Workspace
                </Link>
              </li>
              <li>
                <Link to="/results" className="transition-colors hover:text-[#244C43]">
                  Prediction Report
                </Link>
              </li>
            </ul>
          </div>

          <div className="md:col-span-4">
            <h3 className="font-heading text-xs font-semibold tracking-wider text-[#303833] uppercase">
              Model Specification
            </h3>
            <dl className="mt-3 space-y-1.5 text-sm text-[#5E6660]">
              <div className="flex justify-between gap-4 border-b border-[#E2E4DD]/80 pb-1">
                <dt>Backbone</dt>
                <dd className="font-mono-tabular text-[#303833]">EfficientNet-B1</dd>
              </div>
              <div className="flex justify-between gap-4 border-b border-[#E2E4DD]/80 pb-1">
                <dt>Dataset</dt>
                <dd className="font-mono-tabular text-[#303833]">APTOS 2019 (5-class)</dd>
              </div>
              <div className="flex justify-between gap-4 border-b border-[#E2E4DD]/80 pb-1">
                <dt>Input Resolution</dt>
                <dd className="font-mono-tabular text-[#303833]">224 × 224 px</dd>
              </div>
              <div className="flex justify-between gap-4">
                <dt>Preprocessing</dt>
                <dd className="font-mono-tabular text-[#303833]">LAB CLAHE + ImageNet</dd>
              </div>
            </dl>
          </div>
        </div>

        <div className="mt-10 border-t border-[#DFE2DA] pt-6 text-xs leading-relaxed text-[#6C746E]">
          <p>{MEDICAL_DISCLAIMER_TEXT}</p>
          <p className="mt-2">
            RetinaSense Research Interface &middot; Non-clinical research prototype. Not
            cleared or validated for diagnostic clinical use.
          </p>
        </div>
      </div>
    </footer>
  );
}
