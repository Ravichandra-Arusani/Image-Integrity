import { useEffect, useState } from "react";
import { getHealth, getModelInfo, getVersion } from "../api/client";
import type { HealthResponse, ModelInfoResponse, VersionResponse } from "../types/api";

export function StatusPage() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [version, setVersion] = useState<VersionResponse | null>(null);
  const [modelInfo, setModelInfo] = useState<ModelInfoResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    Promise.all([getHealth(), getVersion(), getModelInfo()])
      .then(([healthPayload, versionPayload, modelPayload]) => {
        setHealth(healthPayload);
        setVersion(versionPayload);
        setModelInfo(modelPayload);
        setError(null);
      })
      .catch((nextError: Error) => setError(nextError.message));
  }, []);

  return (
    <>
      <section className="card">
        <p className="eyebrow">Backend Status</p>
        <h2>System readiness</h2>
        {error ? (
          <p className="error-banner">{error}</p>
        ) : (
          <div className="metrics-grid">
            <article>
              <span>Health</span>
              <strong>{health?.status ?? "Loading..."}</strong>
            </article>
            <article>
              <span>API version</span>
              <strong>{version?.version ?? "Loading..."}</strong>
            </article>
            <article>
              <span>Model</span>
              <strong>{modelInfo?.model_version ?? "Loading..."}</strong>
            </article>
            <article>
              <span>Trained model loaded</span>
              <strong>{modelInfo ? (modelInfo.model_loaded ? "Yes" : "No") : "Loading..."}</strong>
            </article>
          </div>
        )}
      </section>

      <section className="card">
        <p className="eyebrow">Deployment Notes</p>
        <h2>Current contract</h2>
        <ul className="flat-list">
          <li>Accepted formats: {modelInfo?.supported_extensions.join(", ") ?? ".jpg, .jpeg, .png"}</li>
          <li>Max upload size: {modelInfo ? `${Math.round(modelInfo.max_upload_size_bytes / 1048576)} MB` : "10 MB"}</li>
          <li>Grad-CAM support: {modelInfo?.grad_cam_supported ? "Enabled" : "Pending trained spatial model integration"}</li>
          <li>Last health ping: {health ? new Date(health.timestamp).toLocaleString() : "Waiting for backend"}</li>
        </ul>
      </section>
    </>
  );
}

