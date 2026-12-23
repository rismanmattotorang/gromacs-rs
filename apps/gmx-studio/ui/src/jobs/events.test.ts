// SPDX-License-Identifier: LGPL-2.1-or-later
import { describe, expect, it } from "vitest";
import type { Event } from "../api/types";
import { apply, emptyProgress, MAX_POINTS, suggestedTerms } from "./events";

function energies(step: number, time: number, value: number): Event {
  return {
    type: "energies",
    step,
    time,
    terms: [
      { name: "Potential", unit: "kJ/mol", value },
      { name: "Temperature", unit: "K", value: 300 },
    ],
    ns_per_day: null,
  };
}

describe("the progress of a run", () => {
  it("collects a term's points in the order they arrive", () => {
    const progress = emptyProgress();
    apply(progress, energies(0, 0, -100));
    apply(progress, energies(100, 0.2, -110));
    expect(progress.order).toEqual(["Potential", "Temperature"]);
    expect(progress.series.get("Potential")?.points.map((p) => p.value)).toEqual([-100, -110]);
    expect(progress.step).toBe(100);
    expect(progress.time).toBeCloseTo(0.2);
  });

  it("treats a value that is not a number as a gap, not as zero", () => {
    const progress = emptyProgress();
    apply(progress, {
      type: "energies",
      step: 0,
      time: 0,
      terms: [{ name: "Pressure", unit: "bar", value: null }],
      ns_per_day: null,
    });
    expect(progress.series.get("Pressure")?.points).toEqual([]);
  });

  it("drops what a checkpoint took back", () => {
    const progress = emptyProgress();
    apply(progress, energies(0, 0, -100));
    apply(progress, energies(100, 0.2, -110));
    apply(progress, energies(200, 0.4, -120));
    apply(progress, { type: "cut", step: 100, time: 0.2 });
    expect(progress.series.get("Potential")?.points.map((p) => p.step)).toEqual([0, 100]);
    expect(progress.step).toBe(100);
  });

  it("empties a series when a run goes back before its first energies", () => {
    const progress = emptyProgress();
    apply(progress, energies(100, 0.2, -110));
    apply(progress, { type: "cut", step: null, time: null });
    expect(progress.series.get("Potential")?.points).toEqual([]);
    expect(progress.step).toBeNull();
  });

  it("starts the log over when the server says the file was cut", () => {
    const progress = emptyProgress();
    apply(progress, { type: "log", text: "step 0\n", again: false });
    apply(progress, { type: "log", text: "step 1\n", again: false });
    expect(progress.log).toBe("step 0\nstep 1\n");
    apply(progress, { type: "log", text: "step 0\n", again: true });
    expect(progress.log).toBe("step 0\n");
  });

  it("keeps the newest point when it thins a long series", () => {
    const progress = emptyProgress();
    for (let step = 0; step <= MAX_POINTS * 2; step += 1) {
      apply(progress, energies(step, step * 0.002, -step));
    }
    const points = progress.series.get("Potential")?.points ?? [];
    expect(points.length).toBeLessThanOrEqual(MAX_POINTS + 1);
    expect(points[points.length - 1]?.step).toBe(MAX_POINTS * 2);
    expect(points[0]?.step).toBe(0);
  });

  it("notes the speed and the state the server reports", () => {
    const progress = emptyProgress();
    apply(progress, { type: "state", state: "running" });
    apply(progress, {
      type: "energies",
      step: 1,
      time: 0.002,
      terms: [],
      ns_per_day: 12.5,
    });
    expect(progress.state).toBe("running");
    expect(progress.nsPerDay).toBe(12.5);
  });

  it("suggests the terms a person looks at first, and falls back to what exists", () => {
    expect(suggestedTerms(["Potential", "Pressure", "LJ (SR)"])).toEqual(["Potential", "Pressure"]);
    expect(suggestedTerms(["Constr. rmsd", "Vir-XX", "Vir-XY", "Vir-XZ"])).toEqual([
      "Constr. rmsd",
      "Vir-XX",
      "Vir-XY",
    ]);
  });
});
