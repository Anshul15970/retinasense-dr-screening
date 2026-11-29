import { useEffect, useState } from 'react';
import { Link, NavLink, useLocation } from 'react-router-dom';
import { AnimatePresence, motion } from 'framer-motion';
import { Menu, X, ArrowUpRight } from 'lucide-react';
import { useAnalysis } from '../context/AnalysisContext';

export function Navbar() {
  const [mobileOpen, setMobileOpen] = useState(false);
  const [activeHash, setActiveHash] = useState<string>('');
  const { sessionResult } = useAnalysis();
  const location = useLocation();

  useEffect(() => {
    if (location.pathname !== '/') {
      setActiveHash('');
      return;
    }
    setActiveHash(location.hash || '');
  }, [location.pathname, location.hash]);

  const handleHashLink = (hash: string) => {
    setMobileOpen(false);
    setActiveHash(hash);
    if (location.pathname === '/') {
      const el = document.querySelector(hash);
      if (el) {
        el.scrollIntoView({ behavior: 'smooth' });
      }
    }
  };

  const isOverviewActive = location.pathname === '/' && !activeHash;
  const isSeverityActive = location.pathname === '/' && activeHash === '#severity-scale';
  const isTechnologyActive = location.pathname === '/' && activeHash === '#technology';

  const linkBase =
    'relative py-1.5 text-sm font-medium transition-colors duration-200 focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-[#244C43] rounded-xs';

  return (
    <header className="no-print sticky top-0 z-40 border-b border-[#E2E4DD] bg-[#F8F8F5]/92 backdrop-blur-md">
      <div className="mx-auto flex max-w-7xl items-center justify-between gap-6 px-4 py-3.5 sm:px-6 lg:px-8">
        {/* Brand Identity */}
        <Link
          to="/"
          onClick={() => {
            setMobileOpen(false);
            setActiveHash('');
          }}
          className="group flex shrink-0 items-center gap-3 rounded-lg focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-[#244C43]"
        >
          <span className="flex h-9 w-9 items-center justify-center rounded-lg border border-[#D4DDD4] bg-[#EDF3EE] text-[#244C43] transition-colors duration-200 group-hover:border-[#BCCBBF] group-hover:bg-[#DCE6DC]">
            <svg
              viewBox="0 0 28 28"
              className="h-5 w-5"
              fill="none"
              aria-hidden="true"
            >
              <circle
                cx="14"
                cy="14"
                r="10"
                stroke="currentColor"
                strokeWidth="1.5"
              />
              <circle
                cx="14"
                cy="14"
                r="4.25"
                stroke="currentColor"
                strokeWidth="1.5"
              />
              <circle cx="14" cy="14" r="1.4" fill="currentColor" />
              <path
                d="M14 2.5V5.5M14 22.5V25.5M2.5 14H5.5M22.5 14H25.5"
                stroke="currentColor"
                strokeWidth="1.35"
                strokeLinecap="round"
              />
            </svg>
          </span>
          <div className="flex flex-col">
            <span className="font-heading text-[17px] font-semibold tracking-tight text-[#303833]">
              RetinaSense
            </span>
            <span className="text-[10px] font-medium tracking-[0.12em] text-[#6E7670] uppercase">
              Research Screening
            </span>
          </div>
        </Link>

        {/* Desktop Navigation */}
        <nav
          aria-label="Primary"
          className="hidden items-center gap-6 lg:gap-8 md:flex"
        >
          <Link
            to="/"
            onClick={() => setActiveHash('')}
            className={`${linkBase} ${
              isOverviewActive ? 'text-[#244C43]' : 'text-[#5C645E] hover:text-[#244C43]'
            }`}
          >
            Overview
            {isOverviewActive && (
              <motion.span
                layoutId="nav-active-indicator"
                className="absolute right-0 -bottom-0.5 left-0 h-[2px] rounded-full bg-[#244C43]"
                transition={{ type: 'spring', stiffness: 380, damping: 32 }}
              />
            )}
          </Link>

          <Link
            to="/#severity-scale"
            onClick={() => handleHashLink('#severity-scale')}
            className={`${linkBase} ${
              isSeverityActive ? 'text-[#244C43]' : 'text-[#5C645E] hover:text-[#244C43]'
            }`}
          >
            Severity Scale
            {isSeverityActive && (
              <motion.span
                layoutId="nav-active-indicator"
                className="absolute right-0 -bottom-0.5 left-0 h-[2px] rounded-full bg-[#244C43]"
                transition={{ type: 'spring', stiffness: 380, damping: 32 }}
              />
            )}
          </Link>

          <Link
            to="/#technology"
            onClick={() => handleHashLink('#technology')}
            className={`${linkBase} ${
              isTechnologyActive ? 'text-[#244C43]' : 'text-[#5C645E] hover:text-[#244C43]'
            }`}
          >
            Technology
            {isTechnologyActive && (
              <motion.span
                layoutId="nav-active-indicator"
                className="absolute right-0 -bottom-0.5 left-0 h-[2px] rounded-full bg-[#244C43]"
                transition={{ type: 'spring', stiffness: 380, damping: 32 }}
              />
            )}
          </Link>

          <NavLink
            to="/analyze"
            className={({ isActive }) =>
              `${linkBase} ${
                isActive ? 'text-[#244C43]' : 'text-[#5C645E] hover:text-[#244C43]'
              }`
            }
          >
            {({ isActive }) => (
              <>
                Analysis Workspace
                {isActive && (
                  <motion.span
                    layoutId="nav-active-indicator"
                    className="absolute right-0 -bottom-0.5 left-0 h-[2px] rounded-full bg-[#244C43]"
                    transition={{ type: 'spring', stiffness: 380, damping: 32 }}
                  />
                )}
              </>
            )}
          </NavLink>

          <NavLink
            to="/results"
            className={({ isActive }) =>
              `${linkBase} inline-flex items-center gap-1.5 ${
                isActive ? 'text-[#244C43]' : 'text-[#5C645E] hover:text-[#244C43]'
              }`
            }
          >
            {({ isActive }) => (
              <>
                <span>Latest Report</span>
                {sessionResult && (
                  <span
                    className="h-1.5 w-1.5 rounded-full bg-[#2D6A4F]"
                    title="Report available"
                  />
                )}
                {isActive && (
                  <motion.span
                    layoutId="nav-active-indicator"
                    className="absolute right-0 -bottom-0.5 left-0 h-[2px] rounded-full bg-[#244C43]"
                    transition={{ type: 'spring', stiffness: 380, damping: 32 }}
                  />
                )}
              </>
            )}
          </NavLink>
        </nav>

        {/* Primary CTA */}
        <div className="hidden shrink-0 items-center md:flex">
          <Link
            to="/analyze"
            className="inline-flex h-10 items-center gap-1.5 rounded-lg bg-[#244C43] px-4.5 text-sm font-medium text-[#F8F8F5] shadow-xs transition-all duration-200 hover:bg-[#1B3B34] active:scale-[0.98] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#244C43]"
          >
            Analyze Image
            <ArrowUpRight className="h-4 w-4" />
          </Link>
        </div>

        {/* Mobile Menu Button */}
        <button
          type="button"
          onClick={() => setMobileOpen((prev) => !prev)}
          className="inline-flex h-10 w-10 items-center justify-center rounded-lg border border-[#E2E4DD] bg-[#F3F2EC] text-[#303833] transition-colors hover:bg-[#E8EBE3] md:hidden"
          aria-label={mobileOpen ? 'Close navigation menu' : 'Open navigation menu'}
          aria-expanded={mobileOpen}
        >
          {mobileOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
        </button>
      </div>

      {/* Mobile Drawer */}
      <AnimatePresence initial={false}>
        {mobileOpen && (
          <motion.div
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: 'auto', opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.2, ease: 'easeInOut' }}
            className="overflow-hidden border-t border-[#E2E4DD] bg-[#F8F8F5] md:hidden"
          >
            <nav aria-label="Mobile" className="flex flex-col gap-1.5 px-4 py-4">
              <Link
                to="/"
                onClick={() => {
                  setMobileOpen(false);
                  setActiveHash('');
                }}
                className="rounded-lg px-3 py-2.5 text-sm font-medium text-[#303833] hover:bg-[#F3F2EC]"
              >
                Overview
              </Link>
              <Link
                to="/#severity-scale"
                onClick={() => handleHashLink('#severity-scale')}
                className="rounded-lg px-3 py-2.5 text-sm font-medium text-[#5C645E] hover:bg-[#F3F2EC]"
              >
                Severity Scale
              </Link>
              <Link
                to="/#technology"
                onClick={() => handleHashLink('#technology')}
                className="rounded-lg px-3 py-2.5 text-sm font-medium text-[#5C645E] hover:bg-[#F3F2EC]"
              >
                Technology
              </Link>
              <NavLink
                to="/analyze"
                onClick={() => setMobileOpen(false)}
                className="rounded-lg px-3 py-2.5 text-sm font-medium text-[#303833] hover:bg-[#F3F2EC]"
              >
                Analysis Workspace
              </NavLink>
              <NavLink
                to="/results"
                onClick={() => setMobileOpen(false)}
                className="flex items-center justify-between rounded-lg px-3 py-2.5 text-sm font-medium text-[#303833] hover:bg-[#F3F2EC]"
              >
                <span>Latest Report</span>
                {sessionResult && (
                  <span className="rounded bg-[#EDF5F0] px-2 py-0.5 text-[11px] font-medium text-[#244C43]">
                    Ready
                  </span>
                )}
              </NavLink>
              <div className="mt-2 border-t border-[#E2E4DD] pt-3">
                <Link
                  to="/analyze"
                  onClick={() => setMobileOpen(false)}
                  className="inline-flex h-10 w-full items-center justify-center gap-1.5 rounded-lg bg-[#244C43] px-4 text-sm font-medium text-[#F8F8F5]"
                >
                  Analyze Image
                  <ArrowUpRight className="h-4 w-4" />
                </Link>
              </div>
            </nav>
          </motion.div>
        )}
      </AnimatePresence>
    </header>
  );
}
