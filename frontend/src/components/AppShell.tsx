import type { ReactNode } from "react";
import { NavLink } from "react-router-dom";

const links = [
  { to: "/analyze", label: "Analyze" },
  { to: "/status", label: "Status" },
  { to: "/history", label: "History" },
  { to: "/about", label: "About" }
];

export function AppShell({ children }: { children: ReactNode }) {
  return (
    <div className="app-frame">
      <header className="hero-panel">
        <div>
          <p className="eyebrow">ImageIntegrity</p>
          <h1>Face-photo forensic analysis, designed for an honest offline demo.</h1>
          <p className="lede">
            Upload a JPG, JPEG, or PNG image containing one primary human face to validate the
            pipeline, inspect evidence, and store a local analysis record.
          </p>
        </div>
        <div className="hero-note">
          <span>Scope</span>
          <strong>Still human-face photos only</strong>
          <small>No video, no audio, no legal-proof claims</small>
        </div>
      </header>
      <nav className="main-nav" aria-label="Primary">
        {links.map((link) => (
          <NavLink
            key={link.to}
            to={link.to}
            className={({ isActive }) => (isActive ? "nav-link active" : "nav-link")}
          >
            {link.label}
          </NavLink>
        ))}
      </nav>
      <aside className="research-caveat" role="note">
        <strong>Research prototype</strong>
        <span>
          M01 performed poorly on the project’s frozen external sample. Treat every result as an
          experimental model output, not verified authenticity or forensic proof.
        </span>
      </aside>
      <main className="page-grid">{children}</main>
    </div>
  );
}
