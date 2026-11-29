import { useState } from 'react';
import { Check, Download, FileJson, Printer } from 'lucide-react';
import { MEDICAL_DISCLAIMER_TEXT, getSeverityMeta } from '../constants/severity';
import type { AnalysisSessionData } from '../types/prediction';

interface ReportGeneratorProps {
  session: AnalysisSessionData;
}

function escapeHtml(raw: string): string {
  return raw
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

export function ReportGenerator({ session }: ReportGeneratorProps) {
  const { prediction, originalImageDataUrl, fileName } = session;
  const grade = getSeverityMeta(prediction.predicted_class);
  const [downloadedKind, setDownloadedKind] = useState<'html' | 'json' | null>(null);

  const flashConfirmation = (kind: 'html' | 'json') => {
    setDownloadedKind(kind);
    window.setTimeout(() => {
      setDownloadedKind((prev) => (prev === kind ? null : prev));
    }, 2200);
  };

  const handleDownloadHtmlReport = () => {
    const safeName = escapeHtml(fileName);
    const timestamp = new Date(prediction.timestamp).toLocaleString();
    const probRows = prediction.probabilities
      .map((p) => {
        const pct = (p.probability * 100).toFixed(2);
        const isPred = p.class_id === prediction.predicted_class;
        return `<tr style="${isPred ? 'background:#EDF5F0;font-weight:600;' : ''}">
          <td>Class ${p.class_id} &mdash; ${escapeHtml(p.label)}</td>
          <td>${escapeHtml(p.description)}</td>
          <td style="text-align:right;font-family:monospace;">${pct}%</td>
        </tr>`;
      })
      .join('');

    const gradcamSection =
      prediction.gradcam_available && prediction.gradcam_overlay
        ? `
          <div class="card">
            <h2>Explainability Visualization (Grad-CAM)</h2>
            <div class="grid-2">
              <div>
                <p class="caption">Original Fundus Photograph</p>
                <img src="${originalImageDataUrl}" alt="Original fundus" />
              </div>
              <div>
                <p class="caption">Grad-CAM Overlay (${escapeHtml(prediction.predicted_label)})</p>
                <img src="${prediction.gradcam_overlay}" alt="Grad-CAM overlay" />
              </div>
            </div>
          </div>
        `
        : `
          <div class="card">
            <h2>Uploaded Fundus Photograph</h2>
            <img src="${originalImageDataUrl}" alt="Original fundus" style="max-width:420px;" />
            <p class="caption">Grad-CAM visualization was not generated for this session.</p>
          </div>
        `;

    const html = `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>RetinaSense Research Report - ${safeName}</title>
  <style>
    body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, sans-serif; background:#F8F8F5; color:#303833; margin:0; padding:32px; line-height:1.5; }
    .container { max-width:920px; margin:0 auto; }
    .header { border-bottom:2px solid #244C43; padding-bottom:16px; margin-bottom:24px; display:flex; justify-content:space-between; align-items:flex-end; }
    h1 { margin:0; font-size:24px; color:#244C43; }
    h2 { margin:0 0 12px; font-size:15px; text-transform:uppercase; letter-spacing:0.06em; color:#244C43; }
    .badge { display:inline-block; padding:4px 10px; border-radius:6px; font-size:12px; font-weight:600; background:${grade.softBg}; color:${grade.badgeText}; border:1px solid ${grade.borderColor}; }
    .card { background:#FFFFFF; border:1px solid #DCE0D8; border-radius:12px; padding:20px; margin-bottom:20px; }
    .grid-2 { display:grid; grid-template-columns:1fr 1fr; gap:16px; }
    table { width:100%; border-collapse:collapse; font-size:13px; }
    th, td { border-bottom:1px solid #ECEEE8; padding:8px 10px; text-align:left; }
    th { font-size:11px; text-transform:uppercase; color:#6B736D; }
    img { width:100%; border-radius:8px; background:#121614; max-height:340px; object-fit:contain; }
    .caption { font-size:12px; color:#616963; margin:0 0 6px; }
    .disclaimer { background:#F3F2EC; border:1px solid #D5DBD3; border-radius:10px; padding:16px; font-size:12px; color:#454D47; }
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <div>
        <div style="font-size:11px;text-transform:uppercase;letter-spacing:0.12em;color:#6B736D;">AI-Generated Research Result (Not a Medical Diagnosis)</div>
        <h1>RetinaSense Diabetic Retinopathy Screening Report</h1>
      </div>
      <div style="font-size:12px;color:#5A625C;text-align:right;">
        <div>File: ${safeName}</div>
        <div>Generated: ${escapeHtml(timestamp)}</div>
      </div>
    </div>

    <div class="card">
      <h2>Primary Prediction</h2>
      <div class="badge">Class ${prediction.predicted_class} &middot; ${escapeHtml(prediction.predicted_label)}</div>
      <p style="font-size:20px;font-weight:600;margin:10px 0 4px;">${escapeHtml(grade.clinicalName)}</p>
      <p style="margin:0 0 12px;font-size:14px;color:#4E5650;">${escapeHtml(grade.researchContext)}</p>
      <p style="margin:0;font-size:13px;"><strong>Model Softmax Confidence:</strong> ${(prediction.confidence * 100).toFixed(2)}%</p>
    </div>

    <div class="card">
      <h2>Class Probability Distribution</h2>
      <table>
        <thead><tr><th>Severity Grade</th><th>Description</th><th style="text-align:right;">Probability</th></tr></thead>
        <tbody>${probRows}</tbody>
      </table>
    </div>

    ${gradcamSection}

    <div class="card">
      <h2>Model &amp; Inference Provenance</h2>
      <table>
        <tbody>
          <tr><td>Model Architecture</td><td>${escapeHtml(prediction.model_architecture)}</td></tr>
          <tr><td>Checkpoint Version</td><td>${escapeHtml(prediction.model_version)}</td></tr>
          <tr><td>Input Tensor Dimensions</td><td>${prediction.input_dimensions[0]} &times; ${prediction.input_dimensions[1]} px</td></tr>
          <tr><td>Original Image Dimensions</td><td>${prediction.original_dimensions[0]} &times; ${prediction.original_dimensions[1]} px</td></tr>
          <tr><td>Preprocessing Pipeline</td><td>${escapeHtml(prediction.preprocessing)}</td></tr>
          <tr><td>Inference Duration</td><td>${prediction.inference_time_ms.toFixed(2)} ms (${escapeHtml(prediction.device.toUpperCase())})</td></tr>
        </tbody>
      </table>
    </div>

    <div class="disclaimer">
      <strong>Important Research Disclaimer:</strong> ${escapeHtml(MEDICAL_DISCLAIMER_TEXT)} This report is an automated AI-generated research artifact and must not be used as a clinical diagnosis.
    </div>
  </div>
</body>
</html>`;

    const blob = new Blob([html], { type: 'text/html;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    const baseName = fileName.replace(/\.[^.]+$/, '');
    link.href = url;
    link.download = `retinasense-report-${baseName}.html`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
    flashConfirmation('html');
  };

  const handleDownloadJson = () => {
    const payload = {
      disclaimer:
        'AI-generated research result, not a medical diagnosis. ' +
        MEDICAL_DISCLAIMER_TEXT,
      source_file: fileName,
      prediction: {
        predicted_class: prediction.predicted_class,
        predicted_label: prediction.predicted_label,
        severity_description: prediction.severity_description,
        confidence: prediction.confidence,
        probabilities: prediction.probabilities,
        model_architecture: prediction.model_architecture,
        model_version: prediction.model_version,
        input_dimensions: prediction.input_dimensions,
        original_dimensions: prediction.original_dimensions,
        preprocessing: prediction.preprocessing,
        inference_time_ms: prediction.inference_time_ms,
        timestamp: prediction.timestamp,
        gradcam_available: prediction.gradcam_available,
      },
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    const baseName = fileName.replace(/\.[^.]+$/, '');
    link.href = url;
    link.download = `retinasense-telemetry-${baseName}.json`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
    flashConfirmation('json');
  };

  return (
    <div className="no-print flex flex-wrap items-center gap-2.5">
      <button
        type="button"
        onClick={handleDownloadHtmlReport}
        className="inline-flex h-10 items-center gap-2 rounded-lg bg-[#244C43] px-4 text-xs font-medium text-[#F8F8F5] shadow-xs transition-all hover:bg-[#1B3B34] active:scale-[0.98]"
      >
        {downloadedKind === 'html' ? (
          <>
            <Check className="h-3.5 w-3.5" />
            Report Downloaded
          </>
        ) : (
          <>
            <Download className="h-3.5 w-3.5" />
            Download Analysis Report
          </>
        )}
      </button>

      <button
        type="button"
        onClick={() => window.print()}
        className="inline-flex h-10 items-center gap-2 rounded-lg border border-[#CFD5CD] bg-[#FFFFFF] px-3.5 text-xs font-medium text-[#303833] transition-colors hover:bg-[#F3F2EC] active:scale-[0.98]"
      >
        <Printer className="h-3.5 w-3.5 text-[#244C43]" />
        Print / Save PDF
      </button>

      <button
        type="button"
        onClick={handleDownloadJson}
        className="inline-flex h-10 items-center gap-2 rounded-lg border border-[#CFD5CD] bg-[#FFFFFF] px-3.5 text-xs font-medium text-[#303833] transition-colors hover:bg-[#F3F2EC] active:scale-[0.98]"
      >
        {downloadedKind === 'json' ? (
          <>
            <Check className="h-3.5 w-3.5 text-[#2D6A4F]" />
            JSON Exported
          </>
        ) : (
          <>
            <FileJson className="h-3.5 w-3.5 text-[#244C43]" />
            Export JSON
          </>
        )}
      </button>
    </div>
  );
}
