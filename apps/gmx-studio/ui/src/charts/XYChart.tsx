// SPDX-License-Identifier: LGPL-2.1-or-later
// A line chart of an analysis: x is whatever the analysis measured against (time, a
// distance, an atom), y is the one unit its series share.
//
// Deliberately, as in TimeSeries: one y axis, never two; a series coloured by its own
// name so that hiding one does not repaint the others; a legend as soon as there are two
// series, so identity never rests on colour alone; and the same numbers as a table,
// which is both the relief for a low-contrast slot and what a person copies out.

import type { LineSeries } from "@nivo/line";
import { ResponsiveLine } from "@nivo/line";
import { useMemo, useState } from "react";
import type { AnalysisSeries } from "../api/types";
import { chartTheme, seriesColours } from "./theme";

export interface XYChartProps {
  /** The lines; they share a unit. */
  series: AnalysisSeries[];
  /** What the x axis is, with its unit: `time (ps)`. */
  xLegend: string;
  height?: number;
}

/** Enough digits to be read, without pretending to more. */
export function format(value: number): string {
  if (!Number.isFinite(value)) return "—";
  const size = Math.abs(value);
  if (size !== 0 && (size < 1e-3 || size >= 1e6)) return value.toExponential(3);
  return value.toLocaleString(undefined, { maximumFractionDigits: 4 });
}

/** The colour of a series, fixed by its name and not by where it sits in the list. */
export function colourOf(name: string, names: string[]): string {
  const colours = seriesColours();
  const place = names.indexOf(name);
  const colour = colours[Math.max(place, 0) % colours.length];
  return colour ?? "#257de0";
}

export function XYChart({ series, xLegend, height = 300 }: XYChartProps) {
  const [showTable, setShowTable] = useState(false);
  const names = useMemo(() => series.map((s) => s.name), [series]);
  const unit = series[0]?.unit ?? "";
  const data = useMemo<LineSeries[]>(
    () =>
      series.map((s) => ({
        id: s.name,
        data: s.points.map((p) => ({ x: p[0], y: p[1] })),
      })),
    [series],
  );
  const colours = useMemo(() => names.map((name) => colourOf(name, names)), [names]);
  if (data.every((s) => s.data.length === 0)) return null;

  return (
    <figure style={{ margin: 0 }}>
      <div className="chart" style={{ height }}>
        <ResponsiveLine
          data={data}
          theme={chartTheme()}
          colors={colours}
          margin={{ top: 10, right: 24, bottom: series.length > 1 ? 74 : 46, left: 76 }}
          xScale={{ type: "linear", min: "auto", max: "auto" }}
          yScale={{ type: "linear", min: "auto", max: "auto" }}
          curve="linear"
          lineWidth={2}
          enablePoints={false}
          enableGridX={false}
          enableSlices="x"
          useMesh
          animate={false}
          axisBottom={{
            legend: xLegend,
            legendOffset: 36,
            legendPosition: "middle",
            tickSize: 4,
          }}
          axisLeft={{
            legend: unit,
            legendOffset: -64,
            legendPosition: "middle",
            tickSize: 4,
            format: (value) => format(Number(value)),
          }}
          legends={
            data.length > 1
              ? [
                  {
                    anchor: "bottom",
                    direction: "row",
                    translateY: 70,
                    itemWidth: 140,
                    itemHeight: 16,
                    symbolSize: 8,
                    symbolShape: "circle",
                  },
                ]
              : []
          }
        />
      </div>
      <figcaption className="row" style={{ justifyContent: "space-between", marginTop: 4 }}>
        <span style={{ color: "var(--ink-faint)", fontSize: 12 }}>
          {names.join(" · ")}
          {unit ? ` (${unit})` : ""}
        </span>
        <button type="button" onClick={() => setShowTable((on) => !on)}>
          {showTable ? "Hide numbers" : "Show numbers"}
        </button>
      </figcaption>
      {showTable && <PointTable series={series} xLegend={xLegend} />}
    </figure>
  );
}

/** The same numbers as a table. */
export function PointTable({
  series,
  xLegend,
  rows = 40,
}: {
  series: AnalysisSeries[];
  xLegend: string;
  rows?: number;
}) {
  const first = series[0];
  if (!first) return null;
  const points = first.points.slice(0, rows);
  return (
    <div style={{ maxHeight: 280, overflow: "auto" }}>
      <table>
        <thead>
          <tr>
            <th className="num">{xLegend}</th>
            {series.map((s) => (
              <th key={s.name} className="num">
                {s.name}
                {s.unit ? ` (${s.unit})` : ""}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {points.map((point, i) => (
            <tr key={point[0]}>
              <td className="num mono">{format(point[0])}</td>
              {series.map((s) => (
                <td key={s.name} className="num mono">
                  {format(s.points[i]?.[1] ?? Number.NaN)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      {first.points.length > rows && (
        <p className="small">
          The first {rows} of {first.points.length} rows. The CSV holds them all.
        </p>
      )}
    </div>
  );
}
