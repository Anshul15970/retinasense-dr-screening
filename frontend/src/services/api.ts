import type { HealthResponse, PredictionResponse } from '../types/prediction';

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/$/, '') || '';

export class ApiError extends Error {
  status: number;
  isNetworkError: boolean;

  constructor(message: string, status = 0, isNetworkError = false) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.isNetworkError = isNetworkError;
  }
}

async function parseErrorDetail(response: Response): Promise<string> {
  try {
    const data = (await response.json()) as { detail?: string; message?: string };
    if (data?.detail) return data.detail;
    if (data?.message) return data.message;
  } catch {
    // Response was not JSON
  }
  return `Server responded with status ${response.status}.`;
}

export async function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  try {
    const response = await fetch(`${API_BASE_URL}/api/health`, {
      method: 'GET',
      signal,
    });
    if (!response.ok) {
      throw new ApiError(await parseErrorDetail(response), response.status, false);
    }
    return (await response.json()) as HealthResponse;
  } catch (err) {
    if (err instanceof ApiError) throw err;
    if (err instanceof DOMException && err.name === 'AbortError') throw err;
    throw new ApiError(
      'Unable to connect to the RetinaSense inference backend. Ensure the FastAPI server is running.',
      0,
      true
    );
  }
}

export interface PredictOptions {
  includeGradcam?: boolean;
  checkpoint?: string;
  signal?: AbortSignal;
}

export async function predictRetinalImage(
  file: File,
  options: PredictOptions = {}
): Promise<PredictionResponse> {
  const formData = new FormData();
  formData.append('file', file);
  formData.append('include_gradcam', String(options.includeGradcam ?? true));
  if (options.checkpoint) {
    formData.append('checkpoint', options.checkpoint);
  }

  try {
    const response = await fetch(`${API_BASE_URL}/api/predict`, {
      method: 'POST',
      body: formData,
      signal: options.signal,
    });
    if (!response.ok) {
      throw new ApiError(await parseErrorDetail(response), response.status, false);
    }
    return (await response.json()) as PredictionResponse;
  } catch (err) {
    if (err instanceof ApiError) throw err;
    if (err instanceof DOMException && err.name === 'AbortError') throw err;
    throw new ApiError(
      'Could not reach the inference service. Please verify that the RetinaSense API server is active.',
      0,
      true
    );
  }
}
