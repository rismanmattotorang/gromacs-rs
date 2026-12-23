// SPDX-License-Identifier: LGPL-2.1-or-later
// What arrives over `/v1/jobs/{id}/events`, turned into series a chart can draw.
//
// Two of the server's events exist because files can be taken back: going on from a
// checkpoint cuts what was written after it. `cut` says that energies after a step no
// longer count, and `again` says that the log starts over. Dropping them would leave a
// client showing a history the run no longer has.

import type { Event, JobState, Term } from "../api/types";

/** One measured value of one term. */
export interface Point {
  step: number;
  time: number;
  value: number;
}

/** A term of the energy file over time. */
export interface Series {
  name: string;
  unit: string;
  points: Point[];
}

/** Everything a job page shows, derived only from events. */
export interface Progress {
  /** Terms in the order the energy file has them. */
  order: string[];
  series: Map<string, Series>;
  log: string;
  state: JobState | null;
  step: number | null;
  time: number | null;
  nsPerDay: number | null;
  /** Set when the server says it can no longer read the files of the run. */
  problem: string | null;
}

export function emptyProgress(): Progress {
  return {
    order: [],
    series: new Map(),
    log: "",
    state: null,
    step: null,
    time: null,
    nsPerDay: null,
    problem: null,
  };
}

/**
 * How many points of a series are kept. Beyond this, every second point is dropped,
 * repeatedly — so a long run stays smooth to draw while keeping its whole span and its
 * newest values.
 */
export const MAX_POINTS = 2000;

function thin(points: Point[]): Point[] {
  if (points.length <= MAX_POINTS) return points;
  const kept: Point[] = [];
  for (let i = 0; i < points.length; i += 2) {
    const point = points[i];
    if (point) kept.push(point);
  }
  // The newest point always stays, so the chart's right edge is the truth.
  const last = points[points.length - 1];
  if (last && kept[kept.length - 1] !== last) kept.push(last);
  return kept;
}

function addTerms(progress: Progress, step: number, time: number, terms: Term[]): void {
  for (const term of terms) {
    let series = progress.series.get(term.name);
    if (!series) {
      series = { name: term.name, unit: term.unit, points: [] };
      progress.series.set(term.name, series);
      progress.order.push(term.name);
    }
    // A value that is not a number (the server sends null) is a gap, not a zero.
    if (term.value !== null) series.points.push({ step, time, value: term.value });
  }
  for (const series of progress.series.values()) {
    series.points = thin(series.points);
  }
}

function cut(progress: Progress, step: number | null): void {
  for (const series of progress.series.values()) {
    series.points = step === null ? [] : series.points.filter((p) => p.step <= step);
  }
  if (progress.step !== null && (step === null || progress.step > step)) {
    progress.step = step;
  }
}

/**
 * Applies one event. The progress is changed in place and returned, because a run writes
 * tens of thousands of these and copying every series on each one is wasteful; callers
 * that need React to notice pass a new wrapper object (see `useJobEvents`).
 */
export function apply(progress: Progress, event: Event): Progress {
  switch (event.type) {
    case "state":
      progress.state = event.state;
      break;
    case "energies":
      addTerms(progress, event.step, event.time, event.terms);
      progress.step = event.step;
      progress.time = event.time;
      if (event.ns_per_day !== null) progress.nsPerDay = event.ns_per_day;
      break;
    case "cut":
      cut(progress, event.step);
      progress.time = event.time;
      break;
    case "log":
      progress.log = event.again ? event.text : progress.log + event.text;
      break;
    case "problem":
      progress.problem = event.error;
      break;
  }
  return progress;
}

/** The terms a run page shows before the person picks others. */
export const DEFAULT_TERMS = [
  "Potential",
  "Kinetic En.",
  "Total Energy",
  "Temperature",
  "Pressure",
  "Density",
];

/** Those of `order` that are worth offering first. */
export function suggestedTerms(order: string[]): string[] {
  const suggested = DEFAULT_TERMS.filter((name) => order.includes(name));
  return suggested.length > 0 ? suggested : order.slice(0, 3);
}
