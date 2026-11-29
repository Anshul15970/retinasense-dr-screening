import { useState, type KeyboardEvent } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import { SEVERITY_GRADES } from '../constants/severity';

export function SeverityScale() {
  const [activeId, setActiveId] = useState<number>(0);
  const activeGrade = SEVERITY_GRADES[activeId] ?? SEVERITY_GRADES[0];

  const handleKeyNavigation = (
    event: KeyboardEvent<HTMLButtonElement>,
    index: number
  ) => {
    if (event.key === 'ArrowRight' || event.key === 'ArrowDown') {
      event.preventDefault();
      setActiveId((index + 1) % SEVERITY_GRADES.length);
    } else if (event.key === 'ArrowLeft' || event.key === 'ArrowUp') {
      event.preventDefault();
      setActiveId((index - 1 + SEVERITY_GRADES.length) % SEVERITY_GRADES.length);
    }
  };

  return (
    <section
      id="severity-scale"
      className="border-b border-[#E2E4DD] bg-[#F8F8F5] py-16 sm:py-24"
    >
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
        <motion.div
          initial={{ opacity: 0, y: 12 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true, amount: 0.2 }}
          transition={{ duration: 0.45 }}
          className="flex flex-col justify-between gap-6 md:flex-row md:items-end"
        >
          <div className="max-w-2xl">
            <p className="text-xs font-semibold tracking-[0.14em] text-[#244C43] uppercase">
              Classification Taxonomy
            </p>
            <h2 className="font-serif-editorial mt-3 text-3xl text-[#252C28] sm:text-4xl">
              Five diabetic retinopathy severity grades
            </h2>
          </div>
          <p className="max-w-md text-sm leading-relaxed text-[#5E6660]">
            Select or hover any clinical grade along the ordinal scale to inspect the
            retinal characteristics corresponding to each APTOS 2019 category.
          </p>
        </motion.div>

        {/* Interactive 5-tier clinical spectrum selector */}
        <div
          role="tablist"
          aria-label="Diabetic retinopathy severity grades"
          className="mt-10 grid gap-3 sm:grid-cols-2 lg:grid-cols-5"
        >
          {SEVERITY_GRADES.map((grade, index) => {
            const isSelected = grade.id === activeId;
            return (
              <button
                key={grade.id}
                type="button"
                role="tab"
                aria-selected={isSelected}
                onClick={() => setActiveId(grade.id)}
                onMouseEnter={() => setActiveId(grade.id)}
                onKeyDown={(e) => handleKeyNavigation(e, index)}
                style={{
                  borderColor: isSelected ? grade.accentColor : undefined,
                  backgroundColor: isSelected ? '#FFFFFF' : undefined,
                }}
                className={`group relative flex flex-col justify-between rounded-2xl border p-4.5 text-left transition-all duration-200 ${
                  isSelected
                    ? 'shadow-sm ring-1 ring-black/5'
                    : 'border-[#E2E4DD] bg-[#F3F2EC]/75 hover:-translate-y-0.5 hover:border-[#C5CEC4] hover:bg-[#FFFFFF]'
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span
                    className="font-mono-tabular text-[11px] font-semibold tracking-wider uppercase"
                    style={{ color: isSelected ? grade.badgeText : '#6B736D' }}
                  >
                    {grade.shortCode}
                  </span>
                  <span
                    className={`h-2.5 w-2.5 rounded-full transition-transform duration-200 ${
                      isSelected ? 'scale-125' : 'group-hover:scale-110'
                    }`}
                    style={{ backgroundColor: grade.accentColor }}
                  />
                </div>

                <div className="mt-4">
                  <p className="font-heading text-base font-semibold text-[#252C28]">
                    {grade.label}
                  </p>
                  <p className="mt-1 line-clamp-2 text-xs leading-snug text-[#616963]">
                    {grade.summary}
                  </p>
                </div>

                {/* Animated active bar */}
                <div className="relative mt-4 h-1 w-full overflow-hidden rounded-full bg-[#E6E8E2]">
                  {isSelected ? (
                    <motion.span
                      layoutId="severity-active-bar"
                      className="absolute inset-0 rounded-full"
                      style={{ backgroundColor: grade.accentColor }}
                      transition={{ type: 'spring', stiffness: 360, damping: 30 }}
                    />
                  ) : (
                    <span
                      className="block h-full w-full opacity-25 transition-opacity group-hover:opacity-50"
                      style={{ backgroundColor: grade.accentColor }}
                    />
                  )}
                </div>
              </button>
            );
          })}
        </div>

        {/* Selected Grade Clinical Reference Panel */}
        <div className="mt-6">
          <AnimatePresence mode="wait">
            <motion.div
              key={activeGrade.id}
              role="tabpanel"
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -6 }}
              transition={{ duration: 0.22, ease: [0.22, 1, 0.36, 1] }}
              style={{ borderLeftColor: activeGrade.accentColor }}
              className="rounded-2xl border border-[#DCE0D8] border-l-4 bg-[#FFFFFF] p-6 shadow-xs sm:p-8"
            >
              <div className="grid gap-8 lg:grid-cols-12 lg:items-center">
                <div className="lg:col-span-4">
                  <div
                    className="inline-flex items-center gap-2 rounded-md border px-3 py-1 text-xs font-semibold"
                    style={{
                      backgroundColor: activeGrade.softBg,
                      borderColor: activeGrade.borderColor,
                      color: activeGrade.badgeText,
                    }}
                  >
                    <span
                      className="h-2 w-2 rounded-full"
                      style={{ backgroundColor: activeGrade.accentColor }}
                    />
                    <span className="font-mono-tabular">{activeGrade.shortCode}</span>
                    <span>&middot;</span>
                    <span>{activeGrade.label}</span>
                  </div>

                  <h3 className="font-serif-editorial mt-3.5 text-2xl leading-snug text-[#252C28] sm:text-[1.7rem]">
                    {activeGrade.clinicalName}
                  </h3>

                  {/* Ordinal position indicator */}
                  <div className="mt-4 flex items-center gap-1.5">
                    {SEVERITY_GRADES.map((g) => (
                      <span
                        key={g.id}
                        className="h-1.5 flex-1 rounded-full transition-all duration-200"
                        style={{
                          backgroundColor:
                            g.id <= activeGrade.id ? activeGrade.accentColor : '#E6E8E2',
                          opacity: g.id === activeGrade.id ? 1 : g.id < activeGrade.id ? 0.35 : 1,
                        }}
                      />
                    ))}
                  </div>
                </div>

                <div className="space-y-4 border-t border-[#E6E8E2] pt-5 lg:col-span-8 lg:border-t-0 lg:border-l lg:pt-0 lg:pl-8">
                  <div>
                    <p className="text-[11px] font-semibold tracking-wider text-[#6B736D] uppercase">
                      Ophthalmic Research Characteristics
                    </p>
                    <p className="mt-1.5 text-sm leading-relaxed text-[#454D47]">
                      {activeGrade.researchContext}
                    </p>
                  </div>

                  <div
                    className="rounded-xl border px-4 py-3 text-xs leading-relaxed"
                    style={{
                      backgroundColor: activeGrade.softBg,
                      borderColor: activeGrade.borderColor,
                      color: activeGrade.badgeText,
                    }}
                  >
                    <span className="font-semibold">Screening Context: </span>
                    {activeGrade.observationalNote}
                  </div>
                </div>
              </div>
            </motion.div>
          </AnimatePresence>
        </div>
      </div>
    </section>
  );
}
