// SPDX-License-Identifier: LGPL-2.1-or-later
// One run: its state, its energies as they arrive, its log, its files and its controls.

import { useEffect, useMemo, useRef, useState } from "react";
import { useI18n } from "../app/i18n";
import { href } from "../app/router";
import { useSession } from "../app/session";
import { download } from "../charts/export";
import { byUnit, TimeSeries } from "../charts/TimeSeries";
import { seriesColour } from "../charts/theme";
import {
  bytes,
  count,
  Empty,
  ErrorBox,
  Fact,
  Notice,
  Panel,
  Spinner,
  StatePill,
} from "../components/ui";
import type { Series } from "../jobs/events";
import { suggestedTerms } from "../jobs/events";
import { useJobEvents } from "../jobs/useJobEvents";

/** A colour per term name, fixed by the name: hiding a term never repaints the others. */
function colourOfTerm(order: string[]): (name: string) => string {
  return (name: string) => seriesColour(Math.max(0, order.indexOf(name)));
}

export function JobPage({ id }: { id: number }) {
  const { t } = useI18n();
  const { client } = useSession();
  const { job, progress, error, live, reload } = useJobEvents(id);
  const [chosen, setChosen] = useState<string[] | null>(null);
  const [busy, setBusy] = useState(false);
  const [actionError, setActionError] = useState<unknown>(null);
  const logRef = useRef<HTMLPreElement>(null);

  // The log follows its end while the person has not scrolled away from it. The log text
  // is the signal that there is something new to scroll to, not a value the effect reads.
  // biome-ignore lint/correctness/useExhaustiveDependencies: progress.log is the trigger.
  useEffect(() => {
    const node = logRef.current;
    if (!node) return;
    const atEnd = node.scrollHeight - node.scrollTop - node.clientHeight < 40;
    if (atEnd) node.scrollTop = node.scrollHeight;
  }, [progress.log]);

  const terms = chosen ?? suggestedTerms(progress.order);
  const colourOf = useMemo(() => colourOfTerm(progress.order), [progress.order]);
  // `progress` is changed in place as events arrive (see jobs/events.ts), so the step is
  // what says that the series behind these groups have grown.
  // biome-ignore lint/correctness/useExhaustiveDependencies: progress.step is the trigger.
  const groups: Series[][] = useMemo(() => {
    const picked = terms
      .map((name) => progress.series.get(name))
      .filter((s): s is Series => s !== undefined);
    return byUnit(picked);
  }, [terms, progress.series, progress.step]);

  const act = (what: "cancel" | "checkpoint" | "fork") => {
    if (what === "cancel" && !window.confirm(t("job.cancel.confirm"))) return;
    setBusy(true);
    setActionError(null);
    const run =
      what === "cancel"
        ? client.cancel(id)
        : what === "checkpoint"
          ? client.checkpoint(id)
          : client.fork(id);
    void run
      .then((next) => {
        if (what === "fork") window.location.hash = href({ view: "job", id: next.id });
        else reload();
      })
      .catch(setActionError)
      .finally(() => setBusy(false));
  };

  if (error && !job) return <ErrorBox error={error} onRetry={reload} />;
  if (!job) return <Spinner />;

  const alive = job.state === "running" || job.state === "queued";

  return (
    <>
      <div className="page-head">
        <div>
          <h1>{job.name}</h1>
          <div className="row">
            <StatePill state={progress.state ?? job.state} />
            {live && <span style={{ color: "var(--ink-faint)", fontSize: 12 }}>live</span>}
            {job.parent !== null && (
              <a href={href({ view: "job", id: job.parent })}>
                {t("job.parent", { id: job.parent })}
              </a>
            )}
          </div>
        </div>
        <div className="row">
          <a className="button" href={href({ view: "viewer", job: id })}>
            {t("nav.viewer")}
          </a>
          <button
            type="button"
            onClick={() => {
              setActionError(null);
              void client
                .report(id)
                .then((html) =>
                  download(`gromacs-rs-run-${id}.html`, html, "text/html;charset=utf-8"),
                )
                .catch(setActionError);
            }}
          >
            {t("job.report")}
          </button>
          <button
            type="button"
            onClick={() => {
              setActionError(null);
              void client
                .manifest(id)
                .then((manifest) =>
                  download(
                    `gromacs-rs-run-${id}-manifest.json`,
                    `${JSON.stringify(manifest, null, 2)}\n`,
                    "application/json",
                  ),
                )
                .catch(setActionError);
            }}
          >
            {t("job.manifest")}
          </button>
          <button
            type="button"
            title={t("job.again.help")}
            onClick={() => {
              setActionError(null);
              void client
                .manifest(id)
                .then((manifest) => client.resubmit({ manifest, name: null }))
                .then((made) => {
                  window.location.hash = href({ view: "job", id: made.id });
                })
                .catch(setActionError);
            }}
          >
            {t("job.again")}
          </button>
          <button type="button" onClick={() => act("checkpoint")} disabled={busy || !alive}>
            {t("job.checkpoint")}
          </button>
          <button type="button" onClick={() => act("fork")} disabled={busy}>
            {t("job.fork")}
          </button>
          <button
            type="button"
            className="danger"
            onClick={() => act("cancel")}
            disabled={busy || !alive}
          >
            {t("job.cancel")}
          </button>
        </div>
      </div>

      {actionError && <Notice kind="error">{String(actionError)}</Notice>}
      {progress.problem && <Notice kind="error">{progress.problem}</Notice>}
      {job.error && <Notice kind="error">{job.error}</Notice>}

      <Panel>
        <dl className="grid facts" style={{ margin: 0 }}>
          <Fact label="step" value={progress.step === null ? "—" : count(progress.step)} />
          <Fact label="time (ps)" value={progress.time === null ? "—" : progress.time.toFixed(2)} />
          <Fact
            label="ns/day"
            value={progress.nsPerDay === null ? "—" : progress.nsPerDay.toFixed(1)}
          />
          <Fact label="atoms" value={count(job.atoms)} />
          <Fact label="steps" value={job.nsteps < 0 ? "—" : count(job.nsteps)} />
          <Fact label="dt (ps)" value={job.timestep} small />
        </dl>
      </Panel>

      <Panel
        title={t("job.energies")}
        actions={
          progress.order.length > 0 && (
            <details>
              <summary style={{ cursor: "pointer", color: "var(--ink-soft)" }}>
                {t("job.terms")}
              </summary>
              <div
                className="panel"
                style={{
                  position: "absolute",
                  right: 28,
                  zIndex: 2,
                  maxHeight: 320,
                  overflow: "auto",
                }}
              >
                {progress.order.map((name) => (
                  <label key={name} className="row" style={{ gap: 6, marginBottom: 2 }}>
                    <input
                      type="checkbox"
                      style={{ width: "auto" }}
                      checked={terms.includes(name)}
                      onChange={(e) =>
                        setChosen(
                          e.target.checked
                            ? [...terms, name]
                            : terms.filter((other) => other !== name),
                        )
                      }
                    />
                    <span>{name}</span>
                  </label>
                ))}
              </div>
            </details>
          )
        }
      >
        {groups.length === 0 ? (
          <Empty>{t("job.waiting")}</Empty>
        ) : (
          <div className="grid two">
            {groups.map((group) => (
              <TimeSeries
                key={group.map((s) => s.name).join("|")}
                series={group}
                colourOf={colourOf}
              />
            ))}
          </div>
        )}
      </Panel>

      <Panel title={t("job.log")}>
        {progress.log ? (
          <pre className="log" ref={logRef}>
            {progress.log}
          </pre>
        ) : (
          <Empty>—</Empty>
        )}
      </Panel>

      {job.outputs.length > 0 && (
        <Panel title={t("job.outputs")}>
          <table>
            <tbody>
              {job.outputs.map((output) => (
                <tr key={output.hash}>
                  <td>
                    <a href={client.artefactUrl(output.hash)} download={output.name}>
                      {output.name}
                    </a>
                  </td>
                  <td className="num">{bytes(output.size)}</td>
                  <td className="mono" style={{ color: "var(--ink-faint)" }}>
                    {output.hash.slice(0, 12)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </Panel>
      )}
    </>
  );
}
