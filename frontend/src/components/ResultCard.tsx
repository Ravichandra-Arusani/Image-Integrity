import { resolveAssetUrl } from "../api/client";
import type { AnalysisResponse } from "../types/api";
import { StatusPill } from "./StatusPill";

interface ResultCardProps {
  result: AnalysisResponse;
}

export function ResultCard({ result }: ResultCardProps) {
  const facePreviewUrl = resolveAssetUrl(result.artifacts.face_preview_url);
  const frequencyUrl = resolveAssetUrl(result.artifacts.frequency_visualization_url);
  const gradCamUrl = resolveAssetUrl(result.artifacts.grad_cam_url);

  return (
    <section className="card result-card">
      <div className="result-header">
        <div>
          <p className="eyebrow">Analysis Result</p>
          <h2>{result.metadata.filename}</h2>
        </div>
        <StatusPill verdict={result.verdict} />
      </div>

      <div className="metrics-grid">
        <article>
          <span>Model output score</span>
          <strong>{Math.round(result.confidence * 100)}%</strong>
        </article>
        <article>
          <span>Model version</span>
          <strong>{result.model_version}</strong>
        </article>
        <article>
          <span>Detector</span>
          <strong>{result.detector_name ?? "Not available"}</strong>
        </article>
        <article>
          <span>Timestamp</span>
          <strong>{new Date(result.analysis_timestamp).toLocaleString()}</strong>
        </article>
      </div>

      <div className="evidence-grid">
        <article className="evidence-panel">
          <h3>Face preview</h3>
          {facePreviewUrl ? <img src={facePreviewUrl} alt="Detected face preview" /> : <p>Unavailable</p>}
        </article>
        <article className="evidence-panel">
          <h3>Frequency evidence</h3>
          <p className="subtle">Descriptive FFT/DCT view only; these features do not drive the model verdict.</p>
          {frequencyUrl ? <img src={frequencyUrl} alt="FFT and DCT frequency evidence" /> : <p>Unavailable</p>}
        </article>
        <article className="evidence-panel">
          <h3>Grad-CAM</h3>
          {gradCamUrl ? (
            <img src={gradCamUrl} alt="Grad-CAM explanation overlay" />
          ) : (
            <p>{result.explanation_notice}</p>
          )}
        </article>
      </div>

      <div className="card-stack">
        <p className="notice">{result.limitation_notice}</p>
        {result.model_probability_fake !== null ? (
          <p className="subtle">
            Estimated fake-class probability: {Math.round(result.model_probability_fake * 100)}%.
            This score reflects this model’s output and is not a measured probability of authenticity.
          </p>
        ) : null}
        <p className="subtle">
          Frequency stats:{" "}
          {Object.entries(result.frequency_stats)
            .map(([key, value]) => `${key}=${value}`)
            .join(", ")}
        </p>
      </div>
    </section>
  );
}

