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
        <p className="eyebrow">Guardrails</p>
        <h2>What this release does not claim</h2>
        <ul className="flat-list">
          <li>No video or audio analysis.</li>
          <li>No promise of perfect or state-of-the-art detection.</li>
          <li>No legal-proof interpretation of model output.</li>
        </ul>
      </section>
    </>
  );
}

