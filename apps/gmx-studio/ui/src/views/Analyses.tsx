// SPDX-License-Identifier: LGPL-2.1-or-later
// Analyses (docs/gui-spec.md §5): ask something of the frames a run has written, see the
// answer as a chart, and take it away as CSV, SVG or PNG.
//
// The notes the analysis carries are shown beside the chart and not behind a toggle: a
// diffusion coefficient from a short run is a slope, and the chart that does not say so
// is the one that misleads.

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { AnalysisAnswer, AnalysisKind, Job, NewAnalysis } from "../api/types";
import { useI18n } from "../app/i18n";
import { useSession } from "../app/session";
import { download, downloadPng, fileName, svgOf, toCsv } from "../charts/export";
import { XYChart } from "../charts/XYChart";
import { Notice, Panel, Spinner, said } from "../components/ui";

/** What the form holds while the person fills it in. */
interface Ask {
  job: string;
  kind: string;
  selection: string;
  second: string;
  from: string;
  to: string;
  stride: string;
  axis: string;
  bins: string;
  cutoff: string;
}

const blank: Ask = {
  job: "",
  kind: "rmsd",
  selection: "all",
  second: "",
  from: "",
  to: "",
  stride: "1",
  axis: "z",
  bins: "100",
  cutoff: "1.0",
};

/** The request a filled-in form makes; empty fields are left out so defaults apply. */
export function requestOf(ask: Ask): NewAnalysis | string {
  const job = Number(ask.job);
  if (!Number.isInteger(job) || job <= 0) return "Choose a run first.";
  if (ask.selection.trim() === "") return "Say which atoms to measure.";
  const number = (text: string): number | null => {
    const value = Number(text);
    return text.trim() === "" || !Number.isFinite(value) ? null : value;
  };
  return {
    job,
    kind: ask.kind,
    selection: ask.selection,
    second: ask.second.trim() === "" ? null : ask.second,
    from: number(ask.from),
    to: number(ask.to),
    stride: number(ask.stride),
    axis: ask.axis,
    bins: number(ask.bins),
    cutoff: number(ask.cutoff),
  };
}

export function Analyses({ job }: { job?: number | null } = {}) {
  const { t } = useI18n();
  const { client } = useSession();
  const [kinds, setKinds] = useState<AnalysisKind[] | null>(null);
  const [jobs, setJobs] = useState<Job[]>([]);
  const [ask, setAsk] = useState<Ask>({ ...blank, job: job ? String(job) : "" });
  const [answer, setAnswer] = useState<AnalysisAnswer | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const chart = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    let live = true;
    void Promise.all([client.analysisKinds(), client.jobs()])
      .then(([all, runs]) => {
        if (!live) return;
        setKinds(all);
        setJobs(runs);
        setAsk((one) => (one.job === "" && runs[0] ? { ...one, job: String(runs[0].id) } : one));
      })
      .catch((cause: unknown) => live && setError(cause));
    return () => {
      live = false;
    };
  }, [client]);

  const chosen = useMemo(
    () => kinds?.find((one) => one.id === ask.kind) ?? null,
    [kinds, ask.kind],
  );
  const uses = useCallback((field: string) => chosen?.uses.includes(field) ?? false, [chosen]);

  const run = useCallback(() => {
    const request = requestOf(ask);
    if (typeof request === "string") {
      setError(new Error(request));
      return;
    }
    setBusy(true);
    setError(null);
    void client
      .analyse(request)
      .then((got) => {
        setAnswer(got);
        setBusy(false);
      })
      .catch((cause: unknown) => {
        setError(cause);
        setBusy(false);
      });
  }, [ask, client]);

  const set = (field: keyof Ask) => (value: string) =>
    setAsk((one) => ({ ...one, [field]: value }));

  if (error && !kinds) {
    return (
      <>
        <h1>{t("nav.analyses")}</h1>
        <Notice kind="error">{said(error)}</Notice>
      </>
    );
  }
  if (!kinds) {
    return (
      <>
        <h1>{t("nav.analyses")}</h1>
        <Panel>
          <Spinner />
        </Panel>
      </>
    );
  }

  return (
    <>
      <h1>{t("nav.analyses")}</h1>
      <Panel title={t("analyses.ask")}>
        <div className="form">
          <div className="field">
            <label htmlFor="analysis-job">{t("analyses.job")}</label>
            <select id="analysis-job" value={ask.job} onChange={(e) => set("job")(e.target.value)}>
              <option value="">—</option>
              {jobs.map((one) => (
                <option key={one.id} value={String(one.id)}>
                  {one.id} · {one.name}
                </option>
              ))}
            </select>
          </div>
          <div className="field">
            <label htmlFor="analysis-kind">{t("analyses.kind")}</label>
            <select
              id="analysis-kind"
              value={ask.kind}
              onChange={(e) => set("kind")(e.target.value)}
            >
              {kinds.map((one) => (
                <option key={one.id} value={one.id}>
                  {one.title}
                </option>
              ))}
            </select>
            {chosen && <span className="small">{chosen.summary}</span>}
          </div>
          <div className="field">
            <label htmlFor="analysis-selection">{t("analyses.selection")}</label>
            <input
              id="analysis-selection"
              value={ask.selection}
              onChange={(e) => set("selection")(e.target.value)}
              placeholder="protein and name CA"
            />
          </div>
          {uses("second") && (
            <div className="field">
              <label htmlFor="analysis-second">{t("analyses.second")}</label>
              <input
                id="analysis-second"
                value={ask.second}
                onChange={(e) => set("second")(e.target.value)}
                placeholder={t("analyses.second.help")}
              />
            </div>
          )}
          {uses("axis") && (
            <div className="field">
              <label htmlFor="analysis-axis">{t("analyses.axis")}</label>
              <select
                id="analysis-axis"
                value={ask.axis}
                onChange={(e) => set("axis")(e.target.value)}
              >
                <option value="x">x</option>
                <option value="y">y</option>
                <option value="z">z</option>
              </select>
            </div>
          )}
          {uses("bins") && (
            <div className="field">
              <label htmlFor="analysis-bins">{t("analyses.bins")}</label>
              <input
                id="analysis-bins"
                type="number"
                min={2}
                value={ask.bins}
                onChange={(e) => set("bins")(e.target.value)}
              />
            </div>
          )}
          {uses("cutoff") && (
            <div className="field">
              <label htmlFor="analysis-cutoff">{t("analyses.cutoff")}</label>
              <input
                id="analysis-cutoff"
                type="number"
                step="0.1"
                min={0}
                value={ask.cutoff}
                onChange={(e) => set("cutoff")(e.target.value)}
              />
            </div>
          )}
          <div className="field">
            <label htmlFor="analysis-stride">{t("analyses.stride")}</label>
            <input
              id="analysis-stride"
              type="number"
              min={1}
              value={ask.stride}
              onChange={(e) => set("stride")(e.target.value)}
            />
            <span className="small">{t("analyses.stride.help")}</span>
          </div>
        </div>
        <div className="row" style={{ marginTop: 12, gap: 8 }}>
          <button type="button" onClick={run} disabled={busy}>
            {busy ? t("analyses.measuring") : t("analyses.measure")}
          </button>
        </div>
        {error ? <Notice kind="error">{said(error)}</Notice> : null}
      </Panel>

      {answer && (
        <Panel title={answer.title}>
          <p className="small">
            {t("analyses.over")
              .replace("{frames}", String(answer.frames))
              .replace("{atoms}", String(answer.atoms))}
          </p>
          <div ref={chart}>
            <XYChart
              series={answer.series}
              xLegend={`${answer.x_name}${answer.x_unit ? ` (${answer.x_unit})` : ""}`}
            />
          </div>
          <div className="row" style={{ gap: 8, marginTop: 8 }}>
            <button
              type="button"
              onClick={() => download(fileName(answer, "csv"), toCsv(answer), "text/csv")}
            >
              {t("analyses.csv")}
            </button>
            <button
              type="button"
              onClick={() => {
                const text = svgOf(chart.current);
                if (text) download(fileName(answer, "svg"), text, "image/svg+xml");
              }}
            >
              {t("analyses.svg")}
            </button>
            <button
              type="button"
              onClick={() => {
                const text = svgOf(chart.current);
                if (text) void downloadPng(text, fileName(answer, "png"));
              }}
            >
              {t("analyses.png")}
            </button>
          </div>
          {answer.warnings.length > 0 && (
            <Notice>
              <ul>
                {answer.warnings.map((warning) => (
                  <li key={warning}>{warning}</li>
                ))}
              </ul>
            </Notice>
          )}
          <h3 style={{ marginTop: 20 }}>{t("analyses.notes")}</h3>
          <ul>
            {answer.notes.map((note) => (
              <li key={note}>{note}</li>
            ))}
          </ul>
        </Panel>
      )}
    </>
  );
}
