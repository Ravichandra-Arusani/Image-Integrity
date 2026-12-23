import { useEffect, useMemo, useState } from "react";
import { analyzeImage, submitFeedback } from "../api/client";
import { FileDropzone } from "../components/FileDropzone";
import { ResultCard } from "../components/ResultCard";
import type { AnalysisResponse, FeedbackPayload } from "../types/api";

export function AnalyzePage() {
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [result, setResult] = useState<AnalysisResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [feedbackStatus, setFeedbackStatus] = useState<string | null>(null);

  function selectFile(nextFile: File | null) {
    setFile(nextFile);
    setResult(null);
    setError(null);
    setFeedbackStatus(null);
  }

  useEffect(() => {
    if (!file) {
      setPreviewUrl(null);
      return;
    }

    const nextUrl = URL.createObjectURL(file);
    setPreviewUrl(nextUrl);
    return () => URL.revokeObjectURL(nextUrl);
  }, [file]);

  const selectionSummary = useMemo(() => {
    if (!file) {
      return "No file selected yet.";
    }
    return `${file.name} • ${Math.round(file.size / 1024)} KB`;
  }, [file]);

  async function handleAnalyze() {
    if (!file) {
      setError("Choose a JPG, JPEG, or PNG file first.");
      return;
    }

    setIsSubmitting(true);
    setError(null);
    setFeedbackStatus(null);
    try {
      const payload = await analyzeImage(file);
      setResult(payload);
    } catch (nextError) {
      setResult(null);
      setError(nextError instanceof Error ? nextError.message : "Analysis failed.");
    } finally {
      setIsSubmitting(false);
    }
  }

  async function sendFeedback(label: FeedbackPayload["label"]) {
    if (!result) {
      return;
    }
    try {
      await submitFeedback({
        analysis_id: result.analysis_id,
        label,
        consent_to_retrain: false
      });
      setFeedbackStatus(`Feedback saved as "${label}".`);
    } catch (nextError) {
      setFeedbackStatus(nextError instanceof Error ? nextError.message : "Feedback failed.");
    }
  }

  return (
    <>
      <section className="card upload-card">
        <p className="eyebrow">Upload</p>
        <h2>Analyze one face photo</h2>
        <FileDropzone file={file} onChange={selectFile} disabled={isSubmitting} />
        <div className="selection-row">
          <p className="subtle">{selectionSummary}</p>
          <button onClick={handleAnalyze} disabled={!file || isSubmitting}>
            {isSubmitting ? "Analyzing..." : "Run analysis"}
          </button>
        </div>
        {previewUrl ? (
          <div className="preview-panel">
            <img src={previewUrl} alt="Selected upload preview" />
          </div>
        ) : null}
        {error ? <p className="error-banner">{error}</p> : null}
      </section>

      {result ? (
        <>
          <ResultCard result={result} />
          <section className="card">
            <p className="eyebrow">Feedback</p>
            <h2>Record reviewer feedback</h2>
            <p className="subtle">This records feedback locally; it does not retrain or change the model.</p>
            <div className="feedback-row">
              <button className="secondary" onClick={() => sendFeedback("correct")}>
                Mark correct
              </button>
              <button className="secondary" onClick={() => sendFeedback("incorrect")}>
                Mark incorrect
              </button>
              <button className="secondary" onClick={() => sendFeedback("uncertain")}>
                Mark uncertain
              </button>
            </div>
            {feedbackStatus ? <p className="subtle">{feedbackStatus}</p> : null}
          </section>
        </>
      ) : null}
    </>
  );
}

