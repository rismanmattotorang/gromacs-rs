// SPDX-License-Identifier: LGPL-2.1-or-later
// A line chart of one or more terms that share a unit.
//
// Deliberately: one y axis only, never two (a second scale makes any two curves look
// related); series coloured by name, not by rank, so hiding one does not repaint the
// others; a crosshair tooltip over all series at that time; a table of the same numbers
// behind a toggle, which is also how the light palette's low-contrast slots are relieved.

import type { LineSeries } from "@nivo/line";
import { ResponsiveLine } from "@nivo/line";
import { useMemo, useState } from "react";
import type { Series } from "../jobs/events";
import { chartTheme, seriesColour } from "./theme";

export interface TimeSeriesProps {
  /** The terms to draw; they must share a unit. */
  series: Series[];
  /** Colour of a term, fixed by the term, not by its place in this chart. */
  colourOf: (name: string) => string;
  /** The x axis: the simulated time in ps. */
  xLegend?: string;
  /** Where the viewer is, in ps, drawn as a marker when given. */
  cursor?: number | null;
  /** Called with a time in ps when the person clicks the chart. */
  onPick?: (time: number) => void;
  height?: number;
}

/** Enough significant digits for an energy, without pretending to more. */
function format(value: number): string {
  if (!Number.isFinite(value)) return "—";
  const size = Math.abs(value);
  if (size !== 0 && (size < 1e-3 || size >= 1e6)) return value.toExponential(3);
  return value.toLocaleString(undefined, { maximumFractionDigits: 3 });
}

export function TimeSeries({
  series,
  colourOf,
  xLegend = "time (ps)",
  cursor = null,
  onPick,
  height = 280,
}: TimeSeriesProps) {
  const [showTable, setShowTable] = useState(false);
  const unit = series[0]?.unit ?? "";
  const data = useMemo<LineSeries[]>(
    () =>
      series.map((s) => ({
        id: s.name,
        data: s.points.map((p) => ({ x: p.time, y: p.value })),
      })),
    [series],
  );
  const colours = useMemo(() => data.map((s) => colourOf(String(s.id))), [data, colourOf]);
  const empty = data.every((s) => s.data.length === 0);

  if (empty) return null;

  return (
    <figure style={{ margin: 0 }}>
      <div className="chart" style={{ height }}>
        <ResponsiveLine
          data={data}
          theme={chartTheme()}
          colors={colours}
          margin={{ top: 10, right: 24, bottom: series.length > 1 ? 74 : 46, left: 72 }}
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
            legendOffset: -60,
            legendPosition: "middle",
            tickSize: 4,
            format: (value) => format(Number(value)),
          }}
          markers={
            cursor === null
              ? []
              : [
                  {
                    axis: "x",
                    value: cursor,
                    lineStyle: { stroke: "var(--ink-faint)", strokeWidth: 1 },
                    legend: "",
                  },
                ]
          }
          onClick={(target) => {
            // With slices on, a click carries a slice; without, a point. Both name a time.
            const x = "data" in target ? target.data.x : (target.points[0]?.data.x ?? null);
            if (x !== null && x !== undefined) onPick?.(Number(x));
          }}
          legends={
            data.length > 1
              ? [
                  {
                    anchor: "bottom",
                    direction: "row",
                    translateY: 70,
                    itemWidth: 110,
                    itemHeight: 16,
                    symbolSize: 8,
                    symbolShape: "circle",
                    // Each series is also named under the chart, so identity never rests
                    // on colour alone (the light palette's contrast warning, §9).
                  },
                ]
              : []
          }
        />
      </div>
      <figcaption className="row" style={{ justifyContent: "space-between", marginTop: 4 }}>
        <span style={{ color: "var(--ink-faint)", fontSize: 12 }}>
          {series.map((s) => s.name).join(" · ")}
          {unit ? ` (${unit})` : ""}
        </span>
        <button type="button" onClick={() => setShowTable((on) => !on)}>
          {showTable ? "Hide numbers" : "Show numbers"}
        </button>
      </figcaption>
      {showTable && <SeriesTable series={series} />}
    </figure>
  );
}

/** The same numbers as a table: the relief the light palette's contrast warning needs,
 *  and what a person copies into a notebook. */
export function SeriesTable({ series, rows = 25 }: { series: Series[]; rows?: number }) {
  const first = series[0];
  if (!first) return null;
  const points = first.points.slice(-rows);
  return (
    <div style={{ maxHeight: 260, overflow: "auto" }}>
      <table>
        <thead>
          <tr>
            <th className="num">step</th>
            <th className="num">time (ps)</th>
            {series.map((s) => (
              <th key={s.name} className="num">
                {s.name}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {points.map((point) => (
            <tr key={point.step}>
              <td className="num mono">{point.step}</td>
              <td className="num mono">{format(point.time)}</td>
              {series.map((s) => {
                const match = s.points.find((p) => p.step === point.step);
                return (
                  <td key={s.name} className="num mono">
                    {match ? format(match.value) : "—"}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** Groups terms by unit, so that no chart ever carries two scales. */
export function byUnit(series: Series[]): Series[][] {
  const groups = new Map<string, Series[]>();
  for (const one of series) {
    const group = groups.get(one.unit);
    if (group) group.push(one);
    else groups.set(one.unit, [one]);
  }
  return [...groups.values()];
}

export { seriesColour };
