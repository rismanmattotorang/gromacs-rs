// SPDX-License-Identifier: LGPL-2.1-or-later
import { describe, expect, it } from "vitest";
import type { AnalysisAnswer } from "../api/types";
import { field, fileName, toCsv } from "./export";

function answer(over: Partial<AnalysisAnswer> = {}): AnalysisAnswer {
  return {
    id: "rmsd",
    title: "RMSD of protein",
    x_name: "time",
    x_unit: "ps",
    series: [
      {
        name: "RMSD",
        unit: "nm",
        points: [
          [0, 0],
          [1, 0.12],
        ],
      },
    ],
    notes: ["The fit was least squares over the same atoms."],
    frames: 2,
    atoms: 10,
    warnings: [],
    ...over,
  };
}

describe("CSV", () => {
  it("writes the notes as comments above the numbers", () => {
    const csv = toCsv(answer());
    expect(csv).toContain("# RMSD of protein");
    expect(csv).toContain("# The fit was least squares over the same atoms.");
    expect(csv).toContain("# 2 frames, 10 atoms");
  });

  it("names the axis with its unit", () => {
    expect(toCsv(answer())).toContain("time (ps),RMSD (nm)");
  });

  it("writes every point", () => {
    const csv = toCsv(answer()).split("\n");
    expect(csv).toContain("0,0");
    expect(csv).toContain("1,0.12");
  });

  it("puts series that share their x values in one table", () => {
    const csv = toCsv(
      answer({
        series: [
          {
            name: "x",
            unit: "nm",
            points: [
              [0, 1],
              [1, 2],
            ],
          },
          {
            name: "y",
            unit: "nm",
            points: [
              [0, 3],
              [1, 4],
            ],
          },
        ],
      }),
    );
    expect(csv).toContain("time (ps),x (nm),y (nm)");
    expect(csv).toContain("0,1,3");
  });

  it("writes series that do not share their x one after the other", () => {
    const csv = toCsv(
      answer({
        series: [
          { name: "x", unit: "nm", points: [[0, 1]] },
          {
            name: "y",
            unit: "nm",
            points: [
              [5, 3],
              [6, 4],
            ],
          },
        ],
      }),
    );
    expect(csv).toContain("time (ps),x (nm)\n0,1");
    expect(csv).toContain("time (ps),y (nm)\n5,3");
  });

  it("carries a warning as a comment, so it cannot be lost with the page", () => {
    const csv = toCsv(answer({ warnings: ["`water` chose no atom"] }));
    expect(csv).toContain("# warning: `water` chose no atom");
  });
});

describe("fields", () => {
  it("leaves a plain field alone", () => {
    expect(field("RMSD")).toBe("RMSD");
  });

  it("quotes a field that holds a comma", () => {
    expect(field("g(r), O around O")).toBe('"g(r), O around O"');
  });

  it("doubles a quote inside a field", () => {
    expect(field('say "no"')).toBe('"say ""no"""');
  });
});

describe("file names", () => {
  it("makes a name a file system takes", () => {
    expect(fileName(answer(), "csv")).toBe("rmsd-rmsd-of-protein.csv");
  });

  it("falls back to a name when there is nothing to make one from", () => {
    expect(fileName(answer({ id: "", title: "" }), "png")).toBe("analysis.png");
  });
});
