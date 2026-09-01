import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it } from "vitest";
import App from "./App";

describe("App", () => {
  it("renders the analyze navigation entry", () => {
    render(
      <MemoryRouter initialEntries={["/analyze"]}>
        <App />
      </MemoryRouter>
    );

    expect(screen.getByRole("link", { name: "Analyze" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /analyze one face photo/i })).toBeInTheDocument();
  });
});
