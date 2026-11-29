import { ShieldAlert } from 'lucide-react';
import { MEDICAL_DISCLAIMER_TEXT } from '../constants/severity';

interface MedicalDisclaimerProps {
  compact?: boolean;
  className?: string;
}

export function MedicalDisclaimer({
  compact = false,
  className = '',
}: MedicalDisclaimerProps) {
  return (
    <aside
      aria-label="Medical Research Disclaimer"
      className={`rounded-xl border border-[#D7DDD6] bg-[#F3F2EC] ${
        compact ? 'px-4 py-3.5' : 'p-6 sm:p-7'
      } ${className}`}
    >
      <div className="flex items-start gap-3.5">
        <span className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-[#CED9CE] bg-[#E5EDE5] text-[#244C43]">
          <ShieldAlert className="h-4 w-4" aria-hidden="true" />
        </span>
        <div className="space-y-1.5">
          <p className="font-heading text-xs font-semibold tracking-wider text-[#244C43] uppercase">
            Research Prototype &amp; Clinical Disclaimer
          </p>
          <p
            className={`leading-relaxed text-[#464E48] ${
              compact ? 'text-xs sm:text-[13px]' : 'text-sm'
            }`}
          >
            {MEDICAL_DISCLAIMER_TEXT}
          </p>
        </div>
      </div>
    </aside>
  );
}
