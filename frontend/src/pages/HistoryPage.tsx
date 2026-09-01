import { useEffect, useState } from "react";
import { getHistory } from "../api/client";
import type { AnalysisHistoryItem } from "../types/api";
import { StatusPill } from "../components/StatusPill";

export function HistoryPage() {
  const [items, setItems] = useState<AnalysisHistoryItem[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    getHistory()
      .then((payload) => {
        setItems(payload);
        setError(null);
      })
      .catch((nextError: Error) => setError(nextError.message));
  }, []);

  return (
    <section className="card history-card">
      <p className="eyebrow">Local Records</p>
      <h2>Recent analysis history</h2>
      {error ? <p className="error-banner">{error}</p> : null}
      {items.length === 0 ? (
        <p className="subtle">No local analyses have been stored yet.</p>
      ) : (
        <div className="history-table" role="table" aria-label="Analysis history">
          {items.map((item) => (
            <article key={item.analysis_id} className="history-row">
              <div>
                <strong>{item.filename}</strong>
                <p className="subtle">{new Date(item.analysis_timestamp).toLocaleString()}</p>
              </div>
              <StatusPill verdict={item.verdict} />
              <div>
                <strong>{Math.round(item.confidence * 100)}%</strong>
                <p className="subtle">{item.model_version}</p>
              </div>
            </article>
          ))}
        </div>
      )}
    </section>
  );
}

