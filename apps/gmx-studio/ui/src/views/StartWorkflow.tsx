// SPDX-License-Identifier: LGPL-2.1-or-later
// Starting a planned workflow. The plan above it already said what would be run and what
// this build cannot run; this is where the files for the steps that can be run are given,
// and where raising -maxwarn is made to cost a sentence.

import { useCallback, useMemo, useState } from "react";
import type { MaxwarnOverride, PlannedStep, WorkflowPlan } from "../api/types";
import { href } from "../app/router";
import { useSession } from "../app/session";
import { Notice, Panel, Spinner, said } from "../components/ui";

/** The steps a file can be given for: the ones that are a run and are not blocked. */
export function runnableSteps(plan: WorkflowPlan): PlannedStep[] {
  return plan.steps.filter((step) => step.kind === "run" && step.blocked === null);
}

/** Whether a reason is long enough to be one. The server decides too; this only saves a
 * round trip and says why in the same words. */
export function reasonIsEnough(reason: string): boolean {
  return reason.trim().length >= 20;
}

export function StartWorkflow({ plan }: { plan: WorkflowPlan }) {
  const { client } = useSession();
  const steps = useMemo(() => runnableSteps(plan), [plan]);
  const [files, setFiles] = useState<Record<string, string>>({});
  const [uploading, setUploading] = useState<string | null>(null);
  const [name, setName] = useState("");
  const [threads, setThreads] = useState("");
  const [maxwarn, setMaxwarn] = useState("0");
  const [reason, setReason] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const given = Object.entries(files).filter(([, hash]) => hash !== "");
  const raised = Number(maxwarn) > 0;
  const stopped = raised && !reasonIsEnough(reason);

  const take = useCallback(
    async (step: string, file: File | null) => {
      if (!file) return;
      setUploading(step);
      setError(null);
      try {
        const artefact = await client.upload(file);
        setFiles((old) => ({ ...old, [step]: artefact.hash }));
      } catch (cause) {
        setError(said(cause));
      } finally {
        setUploading(null);
      }
    },
    [client],
  );

  const start = useCallback(async () => {
    setBusy(true);
    setError(null);
    try {
      const over: MaxwarnOverride | null = raised
        ? { count: Number(maxwarn), justification: reason.trim(), who: null }
        : null;
      const made = await client.startWorkflow({
        pack: plan.pack,
        name: name.trim() === "" ? null : name.trim(),
        answers: plan.answers,
        inputs: Object.fromEntries(given),
        threads: threads === "" ? null : Number(threads),
        maxwarn: over,
      });
      window.location.hash = href({ view: "workflow", id: made.workflow.id });
    } catch (cause) {
      setError(said(cause));
    } finally {
      setBusy(false);
    }
  }, [client, plan, name, threads, given, raised, maxwarn, reason]);

  return (
    <Panel title="Run it">
      <p style={{ marginTop: 0 }}>
        This build makes no run input files, so a step that is to run must be given one. A step with
        no file is written down as not run, with that reason, and the steps after it say they waited
        for it.
      </p>
      {steps.length === 0 ? (
        <Notice kind="warn">
          No step of this plan is a run this build can do, so there is nothing for it to run.
        </Notice>
      ) : (
        <table className="table">
          <thead>
            <tr>
              <th>Step</th>
              <th>Run input file</th>
            </tr>
          </thead>
          <tbody>
            {steps.map((step) => (
              <tr key={step.id}>
                <td>
                  {step.label}
                  <br />
                  <span className="mono small">{step.id}</span>
                </td>
                <td>
                  <input
                    type="file"
                    accept=".tpr"
                    aria-label={`Run input file for ${step.label}`}
                    onChange={(e) => void take(step.id, e.target.files?.[0] ?? null)}
                  />
                  {uploading === step.id && <Spinner />}
                  {files[step.id] ? (
                    <div className="mono small">{files[step.id]?.slice(0, 16)}…</div>
                  ) : null}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}

      <div className="form" style={{ marginTop: 12 }}>
        <label className="field">
          <span>Name</span>
          <input value={name} onChange={(e) => setName(e.target.value)} placeholder={plan.name} />
        </label>
        <label className="field">
          <span>Threads a job</span>
          <input
            value={threads}
            onChange={(e) => setThreads(e.target.value)}
            placeholder="all of the machine"
            inputMode="numeric"
          />
        </label>
        <label className="field">
          <span>Warnings allowed (-maxwarn)</span>
          <input value={maxwarn} onChange={(e) => setMaxwarn(e.target.value)} inputMode="numeric" />
        </label>
      </div>
      {raised && (
        <label className="field" style={{ marginTop: 8 }}>
          <span>Why those warnings are allowed</span>
          <textarea
            value={reason}
            onChange={(e) => setReason(e.target.value)}
            rows={3}
            placeholder="What the warnings are about, and why they are right here."
          />
          <span className="small">
            This is kept with the run, in its manifest. There is no way to raise it silently, in any
            client.
          </span>
        </label>
      )}

      {error ? <Notice kind="error">{error}</Notice> : null}
      <div className="row" style={{ marginTop: 12 }}>
        <button
          type="button"
          className="primary"
          onClick={() => void start()}
          disabled={busy || stopped}
        >
          Start this workflow
        </button>
        {busy && <Spinner />}
        {stopped && (
          <span className="small" style={{ color: "var(--warn)" }}>
            Raising -maxwarn takes a written reason of at least twenty characters.
          </span>
        )}
      </div>
    </Panel>
  );
}
