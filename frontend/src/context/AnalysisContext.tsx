import { createContext, useCallback, useContext, useEffect, useState, type ReactNode } from 'react';
import { fetchHealth } from '../services/api';
import type { AnalysisSessionData, HealthResponse } from '../types/prediction';

interface AnalysisContextValue {
  health: HealthResponse | null;
  healthLoading: boolean;
  healthError: string | null;
  refreshHealth: () => Promise<void>;
  selectedCheckpoint: string;
  setSelectedCheckpoint: (name: string) => void;
  sessionResult: AnalysisSessionData | null;
  setSessionResult: (data: AnalysisSessionData | null) => void;
}

const AnalysisContext = createContext<AnalysisContextValue | undefined>(undefined);

export function AnalysisProvider({ children }: { children: ReactNode }) {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthLoading, setHealthLoading] = useState<boolean>(true);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [selectedCheckpoint, setSelectedCheckpoint] = useState<string>('');
  const [sessionResult, setSessionResult] = useState<AnalysisSessionData | null>(null);

  const refreshHealth = useCallback(async () => {
    setHealthLoading(true);
    setHealthError(null);
    try {
      const data = await fetchHealth();
      setHealth(data);
      setSelectedCheckpoint((prev) => prev || data.checkpoint_name);
    } catch (err) {
      setHealth(null);
      setHealthError(err instanceof Error ? err.message : 'Backend unavailable');
    } finally {
      setHealthLoading(false);
    }
  }, []);

  useEffect(() => {
    void refreshHealth();
  }, [refreshHealth]);

  return (
    <AnalysisContext.Provider
      value={{
        health,
        healthLoading,
        healthError,
        refreshHealth,
        selectedCheckpoint,
        setSelectedCheckpoint,
        sessionResult,
        setSessionResult,
      }}
    >
      {children}
    </AnalysisContext.Provider>
  );
}

export function useAnalysis(): AnalysisContextValue {
  const ctx = useContext(AnalysisContext);
  if (!ctx) {
    throw new Error('useAnalysis must be used within an AnalysisProvider');
  }
  return ctx;
}
