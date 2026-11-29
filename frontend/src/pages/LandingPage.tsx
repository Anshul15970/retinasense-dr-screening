import { Link } from 'react-router-dom';
import { ArrowRight } from 'lucide-react';
import { HeroSection } from '../components/HeroSection';
import { FeatureSection } from '../components/FeatureSection';
import { SeverityScale } from '../components/SeverityScale';
import { ArchitectureAndMethodology } from '../components/ArchitectureAndMethodology';
import { MedicalDisclaimer } from '../components/MedicalDisclaimer';

export function LandingPage() {
  return (
    <div>
      <HeroSection />
      <FeatureSection />
      <SeverityScale />
      <ArchitectureAndMethodology />

      {/* Medical Disclaimer & Workspace Entry Band */}
      <section className="bg-[#F8F8F5] py-16 sm:py-20">
        <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
          <div className="grid items-center gap-8 lg:grid-cols-12">
            <div className="lg:col-span-8">
              <MedicalDisclaimer />
            </div>
            <div className="flex flex-col items-start justify-center rounded-xl border border-[#D4DDD4] bg-[#EDF3EE] p-6 lg:col-span-4">
              <p className="font-heading text-base font-semibold text-[#244C43]">
                Ready to inspect a retinal fundus scan?
              </p>
              <p className="mt-1.5 text-xs leading-relaxed text-[#4D5E55]">
                Upload a JPG or PNG image to run live EfficientNet-B1 classification and
                Grad-CAM attribution.
              </p>
              <Link
                to="/analyze"
                className="mt-4 inline-flex items-center gap-2 rounded-lg bg-[#244C43] px-4 py-2.5 text-sm font-medium text-[#F8F8F5] transition-colors hover:bg-[#1B3B34]"
              >
                Open Analysis Workspace
                <ArrowRight className="h-4 w-4" />
              </Link>
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}
