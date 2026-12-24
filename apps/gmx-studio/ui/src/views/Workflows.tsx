// SPDX-License-Identifier: LGPL-2.1-or-later
// Workflows that have been started: the list, and one of them step by step.
//
// A workflow page says the same thing twice on purpose: what ran, and what did not run
// and why. A step that was skipped is not hidden, greyed out or summarised away — the
// reason is the most useful thing on the page.

import { useCallback, useEffect, useState } from "react";
import type { WorkflowDetail, WorkflowStep, WorkflowSummary } from "../api/types";
import { href } from "../app/router";
import { useSession } from "../app/session";
import { Notice, Panel, Spinner, said, when } from "../components/ui";

/** How often a running workflow is asked again, in milliseconds. */
const AGAIN = 2000;

export function Workflows() {
  const { client } = useSession();
  const [list, setList] = useState<WorkflowSummary[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    const look = () => {
      client
        .workflows()
        .then((found) => {
          if (alive) setList(found);
        })
        .catch((cause: unknown) => {
          if (alive) setError(said(cause));
        });
    };
    look();
    const timer = window.setInterval(look, AGAIN);
    return () => {
      alive = false;
      window.clearInterval(timer);
    };
  }, [client]);

  if (error) return <Notice kind="error">{error}</Notice>;
  if (!list) return <Spinner />;

  return (
    <>
      <h1>Workflows</h1>
      {list.length === 0 ? (
        <Panel>
          <p style={{ margin: 0 }}>
            Nothing has been started yet. A workflow begins on the{" "}
            <a href={href({ view: "packs" })}>workflows</a> page, where a pack is planned first.
          </p>
        </Panel>
      ) : (
        <Panel>
          <table className="table">
            <thead>
              <tr>
                <th>Workflow</th>
                <th>Pack</th>
                <th>Steps done</th>
                <th>Standing</th>
                <th>Started</th>
              </tr>
            </thead>
            <tbody>
              {list.map((one) => (
                <tr key={one.id}>
                  <td>
                    <a href={href({ view: "workflow", id: one.id })}>{one.name}</a>
                  </td>
                  <td className="mono">{one.pack}</td>
                  <td>
                    {one.done} of {one.total}
                  </td>
                  <td>{one.standing}</td>
                  <td>{when(one.created)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Panel>
      )}
    </>
  );
}

export function WorkflowPage({ id }: { id: number }) {
  const { client } = useSession();
  const [detail, setDetail] = useState<WorkflowDetail | null>(null);
  const [error, setError] = useState<string | null>(null);

  const look = useCallback(() => {
    client
      .workflow(id)
      .then(setDetail)
      .catch((cause: unknown) => setError(said(cause)));
  }, [client, id]);

  useEffect(() => {
    look();
    const timer = window.setInterval(look, AGAIN);
    return () => window.clearInterval(timer);
  }, [look]);

  if (error) return <Notice kind="error">{error}</Notice>;
  if (!detail) return <Spinner />;

  const { workflow, steps } = detail;
  const skipped = steps.filter((s) => s.state === "skipped");

  return (
    <>
      <div className="page-head">
        <div>
          <h1>{workflow.name}</h1>
          <span className="mono" style={{ color: "var(--ink-soft)" }}>
            {workflow.pack} · workflow {workflow.id} · {workflow.standing}
          </span>
        </div>
        <a href={href({ view: "workflows" })}>All workflows</a>
      </div>

      <Panel title={`Steps · ${workflow.done} of ${workflow.total} done`}>
        <table className="table">
          <thead>
            <tr>
              <th>Step</th>
              <th>Kind</th>
              <th>State</th>
              <th>Run</th>
            </tr>
          </thead>
          <tbody>
            {steps.map((step) => (
              <StepRow key={step.id} step={step} />
            ))}
          </tbody>
        </table>
      </Panel>

      {skipped.length > 0 && (
        <Panel title="What did not run, and why">
          <ul>
            {skipped.map((step) => (
              <li key={step.id}>
                <strong>{step.label}</strong> — {step.why}
              </li>
            ))}
          </ul>
        </Panel>
      )}

      {detail.missing.length > 0 && (
        <Notice kind="warn">
          This plan needs what this build has not:{" "}
          <span className="mono">{detail.missing.join(", ")}</span>.
        </Notice>
      )}

      <Panel title="What the result does not mean">
        <ul>
          {detail.caveats.map((one) => (
            <li key={one}>{one}</li>
          ))}
        </ul>
      </Panel>

      <Panel title="The answers it was started with">
        <table className="table">
          <tbody>
            {Object.entries(detail.answers).map(([key, value]) => (
              <tr key={key}>
                <td className="mono">{key}</td>
                <td className="mono">{value}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </Panel>
    </>
  );
}

function StepRow({ step }: { step: WorkflowStep }) {
  return (
    <tr>
      <td>
        {step.label}
        <br />
        <span className="mono small">{step.id}</span>
        {step.note ? <div className="small">{step.note}</div> : null}
      </td>
      <td>{step.kind}</td>
      <td>
        {step.state}
        {step.why ? <div className="small">{step.why}</div> : null}
      </td>
      <td>
        {step.job === null ? "—" : <a href={href({ view: "job", id: step.job })}>job {step.job}</a>}
      </td>
    </tr>
  );
}
