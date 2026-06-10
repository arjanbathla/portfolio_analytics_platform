import { render, screen } from "@testing-library/react";
import { describe, it, expect } from "vitest";
import ModelComparison from "@/components/ModelComparison";

const metrics: any = {
  regression: {
    lasso: { r2: -0.0037, mae: 0.013119, rmse: 0.02 },
    naive: { r2: -0.0030, mae: 0.013103, rmse: 0.02 },
  },
  downturn: { class_balance: 0.21, best_model: "random_forest", models: {} },
};

describe("ModelComparison", () => {
  it("renders models and marks naive as not beaten", () => {
    render(<ModelComparison metrics={metrics} />);
    expect(screen.getByText("lasso")).toBeTruthy();
    // lasso MAE (0.013119) > naive MAE (0.013103) => does NOT beat naive
    const rows = screen.getAllByRole("row");
    const lassoRow = rows.find((r) => r.textContent?.includes("lasso"));
    expect(lassoRow?.textContent).toContain("no");
    expect(screen.getByText(/random_forest/)).toBeTruthy();
  });
});
