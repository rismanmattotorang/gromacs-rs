// SPDX-License-Identifier: LGPL-2.1-or-later
// One chart theme, read from the stylesheet, so that the interface and the charts cannot
// drift apart and a theme change needs no second list of colours.

import type { PartialTheme } from "@nivo/theming";

function variable(name: string, fallback: string): string {
  if (typeof window === "undefined") return fallback;
  const value = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return value || fallback;
}

/** The eight series colours, in the order they are handed out. */
export function seriesColours(): string[] {
  const light = [
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
  ];
  return light.map((fallback, i) => variable(`--series-${i + 1}`, fallback));
}

/** The colour of one series, by its place. Fixed by place, never cycled by rank. */
export function seriesColour(index: number): string {
  const colours = seriesColours();
  const colour = colours[index % colours.length];
  return colour ?? "#257de0";
}

/** Nivo's theme, in our tokens. Axes and grid recede; text never wears a series colour. */
export function chartTheme(): PartialTheme {
  const ink = variable("--ink", "#10131a");
  const soft = variable("--ink-soft", "#4a5265");
  const faint = variable("--ink-faint", "#767f93");
  const line = variable("--line", "#dfe3ea");
  const panel = variable("--panel", "#ffffff");
  return {
    background: "transparent",
    text: { fontSize: 11, fill: soft, fontFamily: "inherit" },
    axis: {
      domain: { line: { stroke: line, strokeWidth: 1 } },
      ticks: {
        line: { stroke: line, strokeWidth: 1 },
        text: { fontSize: 11, fill: faint },
      },
      legend: { text: { fontSize: 11, fill: soft, fontWeight: 600 } },
    },
    grid: { line: { stroke: line, strokeWidth: 1, strokeDasharray: "2 4" } },
    crosshair: { line: { stroke: faint, strokeWidth: 1, strokeDasharray: "3 3" } },
    legends: { text: { fontSize: 11, fill: soft } },
    tooltip: {
      container: {
        background: panel,
        color: ink,
        fontSize: 12,
        border: `1px solid ${line}`,
        borderRadius: 8,
        boxShadow: "0 4px 16px rgba(0,0,0,0.12)",
      },
    },
  };
}
