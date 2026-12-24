// SPDX-License-Identifier: LGPL-2.1-or-later
// Two runs side by side (docs/gui-plan.md, 7-2): what was different about them, and what
// each of them did.
//
// The point of a comparison is the difference, so the table marks the rows where the
// runs disagree instead of leaving a person to read two columns of hashes. Terms are
// drawn one chart per term, one line per run — never two scales on one chart.

import { useCallback, useEffect, useMemo, useState } from "react";
import type { Job, ObservedTerm } from "../api/types";
import { useI18n } from "../app/i18n";
import { useSession } from "../app/session";
import { XYChart } from "../charts/XYChart";
import { Notice, Panel, Spinner, said } from "../components/ui";

/** What one run brought to the comparison. */
interface Side {
  job: Job;
  terms: ObservedTerm[] | null;
  error: string | null;
}

/** One row of the table of differences. */
export interface Row {
  name: string;
  values: string[];
  same: boolean;
}

/** The facts of these runs, row by row, with the rows that differ marked. */
export function rowsOf(jobs: Job[]): Row[] {
  const of = (job: Job): [string, string][] => [
    ["state", job.state],
    ["atoms", String(job.atoms)],
    ["steps", String(job.nsteps)],
    ["time step (ps)", job.timestep],
    ["threads", job.threads === null ? "every one of the machine" : String(job.threads)],
    ["run input", job.tpr.slice(0, 12)],
    ["engine", job.engine.slice(0, 12)],
    ["went on from", job.parent === null ? "—" : `run ${job.parent}`],
  ];
  const first = jobs[0];
  if (!first) return [];
  return of(first).map(([name], i) => {
    const values = jobs.map((job) => of(job)[i]?.[1] ?? "—");
    return { name, values, same: values.every((value) => value === values[0]) };
  });
}

/** The terms both runs wrote, in the order of the first. */
export function sharedTerms(sides: Side[]): string[] {
  const [first, ...rest] = sides;
  if (!first?.terms) return [];
  return first.terms
    .filter((term) => term.moved)
    .filter((term) => rest.every((side) => side.terms?.some((t) => t.name === term.name)))
    .map((term) => term.name);
}

function number(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  const size = Math.abs(value);
  if (size !== 0 && (size < 1e-3 || size >= 1e6)) return value.toExponential(3);
  return value.toLocaleString(undefined, { maximumFractionDigits: 4 });
}

export function Compare() {
  const { t } = useI18n();
  const { client } = useSession();
  const [jobs, setJobs] = useState<Job[] | null>(null);
  const [picked, setPicked] = useState<number[]>([]);
  const [sides, setSides] = useState<Side[]>([]);
  const [error, setError] = useState<unknown>(null);

  useEffect(() => {
    let live = true;
    void client
      .jobs()
      .then((all) => {
        if (!live) return;
        setJobs(all);
        setPicked(all.slice(0, 2).map((job) => job.id));
      })
      .catch((cause: unknown) => live && setError(cause));
    return () => {
      live = false;
    };
  }, [client]);

  const compare = useCallback(() => {
    const chosen = (jobs ?? []).filter((job) => picked.includes(job.id));
    setSides(chosen.map((job) => ({ job, terms: null, error: null })));
    for (const job of chosen) {
      void client
        .observables(job.id)
        .then((terms) =>
          setSides((all) =>
            all.map((side) => (side.job.id === job.id ? { ...side, terms } : side)),
          ),
        )
        .catch((cause: unknown) =>
          setSides((all) =>
            all.map((side) => (side.job.id === job.id ? { ...side, error: said(cause) } : side)),
          ),
        );
    }
  }, [client, jobs, picked]);

  const rows = useMemo(() => rowsOf(sides.map((side) => side.job)), [sides]);
  const terms = useMemo(() => sharedTerms(sides), [sides]);
  const ready = sides.length > 0 && sides.every((side) => side.terms || side.error);

  if (error) {
    return (
      <>
        <h1>{t("nav.compare")}</h1>
        <Notice kind="error">{said(error)}</Notice>
      </>
    );
  }
  if (!jobs) {
    return (
      <>
        <h1>{t("nav.compare")}</h1>
        <Panel>
          <Spinner />
        </Panel>
      </>
    );
  }

  return (
    <>
      <h1>{t("nav.compare")}</h1>
      <Panel title={t("compare.pick")}>
        {jobs.length === 0 ? (
          <p style={{ margin: 0 }}>{t("jobs.none")}</p>
        ) : (
          <div className="chips">
            {jobs.map((job) => (
              <label key={job.id} className="chip">
                <input
                  type="checkbox"
                  checked={picked.includes(job.id)}
                  onChange={(e) =>
                    setPicked((all) =>
                      e.target.checked ? [...all, job.id] : all.filter((id) => id !== job.id),
                    )
                  }
                />
                {job.id} · {job.name}
              </label>
            ))}
          </div>
        )}
        <div className="row" style={{ marginTop: 12 }}>
          <button type="button" onClick={compare} disabled={picked.length < 2}>
            {t("compare.go")}
          </button>
          {picked.length < 2 && <span className="small">{t("compare.two")}</span>}
        </div>
      </Panel>

      {sides.length > 0 && (
        <Panel title={t("compare.facts")}>
          <table>
            <thead>
              <tr>
                <th> </th>
                {sides.map((side) => (
                  <th key={side.job.id}>
                    {side.job.id} · {side.job.name}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => (
                <tr key={row.name}>
                  <th style={{ textAlign: "left", fontWeight: 500 }}>
                    {row.name}
                    {row.same ? "" : " ·"}
                  </th>
                  {row.values.map((value, i) => (
                    <td
                      // The run at this place is what names the cell.
                      key={`${row.name}-${sides[i]?.job.id ?? i}`}
                      className="mono"
                      style={row.same ? undefined : { fontWeight: 600 }}
                    >
                      {value}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
          <p className="small">{t("compare.marked")}</p>
        </Panel>
      )}

      {sides.map(
        (side) =>
          side.error && (
            <Notice key={side.job.id} kind="error">
              {`${side.job.id} · ${side.job.name}: ${side.error}`}
            </Notice>
          ),
      )}

      {ready &&
        terms.map((name) => {
          const series = sides
            .map((side) => {
              const term = side.terms?.find((t) => t.name === name);
              return term
                ? {
                    name: `${side.job.id} · ${side.job.name}`,
                    unit: term.unit,
                    points: term.points,
                  }
                : null;
            })
            .filter(
              (s): s is { name: string; unit: string; points: [number, number][] } => s !== null,
            );
          return (
            <Panel key={name} title={name}>
              <XYChart series={series} xLegend="time (ps)" height={240} />
              <table>
                <thead>
                  <tr>
                    <th> </th>
                    <th className="num">{t("compare.mean")}</th>
                    <th className="num">{t("compare.drift")}</th>
                  </tr>
                </thead>
                <tbody>
                  {sides.map((side) => {
                    const term = side.terms?.find((t) => t.name === name);
                    return (
                      <tr key={side.job.id}>
                        <th style={{ textAlign: "left", fontWeight: 500 }}>
                          {side.job.id} · {side.job.name}
                        </th>
                        <td className="num mono">{number(term?.mean)}</td>
                        <td className="num mono">{number(term?.drift)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </Panel>
          );
        })}

      {ready && terms.length === 0 && <Notice>{t("compare.nothing")}</Notice>}
    </>
  );
}
