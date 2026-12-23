export function AboutPage() {
  return (
    <>
      <section className="card">
        <p className="eyebrow">Project Scope</p>
        <h2>What this release is for</h2>
        <ul className="flat-list">
          <li>Analyze still photographs containing human faces.</li>
          <li>Show a verdict, confidence, uncertainty handling, and model evidence.</li>
          <li>Support offline local demonstration once the trained model is exported.</li>
        </ul>
      </section>

      <section className="card">
        <p className="eyebrow">Evaluation Evidence</p>
        <h2>What has been measured</h2>
        <ul className="flat-list">
          <li>M01 sealed OpenForensics test: 120 images; 95.8% accuracy, 95.7% fake-class F1, 0.968 ROC-AUC.</li>
          <li>Frozen external sample: 500 images; 41.6% accuracy, 20.7% fake-class F1, 0.353 ROC-AUC.</li>
          <li>The external result shows weak transfer for this sample. It does not establish real-world performance.</li>
          <li>The external archive has source/class confounding and unresolved provenance and usage terms; it is not a qualified manipulation benchmark.</li>
        </ul>
      </section>

      <section className="card">
        <p className="eyebrow">Guardrails</p>
        <h2>What this release does not claim</h2>
        <ul className="flat-list">
          <li>No video or audio analysis.</li>
          <li>No promise of perfect or state-of-the-art detection.</li>
          <li>Frequency visualizations are descriptive evidence, not a trained frequency detector or validated fusion model.</li>
          <li>Grad-CAM explanations are not implemented in this release.</li>
          <li>No legal-proof interpretation of model output.</li>
        </ul>
      </section>
    </>
  );
}

