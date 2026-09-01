import type { Verdict } from "../types/api";

export function StatusPill({ verdict }: { verdict: Verdict }) {
  const className =
    verdict === "Likely Real"
      ? "status-pill real"
      : verdict === "Likely AI-Generated/Manipulated"
        ? "status-pill fake"
        : "status-pill uncertain";

  return <span className={className}>{verdict}</span>;
}

