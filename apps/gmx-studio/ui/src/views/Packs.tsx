// SPDX-License-Identifier: LGPL-2.1-or-later
// Workflow packs (docs/gui-spec.md §6): the list, the wizard a pack's schema makes, and
// the plan the server answers with.
//
// A plan is not a run. It says what would be done, in what order, and which steps this
// build cannot do — which is the honest thing to show while the engine is still growing
// the analyses these workflows ask for.

import { useCallback, useEffect, useMemo, useState } from "react";
import type { PackParameter, WorkflowPack, WorkflowPlan } from "../api/types";
import { useI18n } from "../app/i18n";
import { useSession } from "../app/session";
import { Notice, Panel, Spinner, said } from "../components/ui";
import { StartWorkflow } from "./StartWorkflow";

export function Packs() {
  const { t } = useI18n();
  const { client } = useSession();
  const [packs, setPacks] = useState<WorkflowPack[] | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [open, setOpen] = useState<string | null>(null);

  useEffect(() => {
    let live = true;
    void client
      .packs()
      .then((all) => live && setPacks(all))
      .catch((cause: unknown) => live && setError(cause));
    return () => {
      live = false;
    };
  }, [client]);

  const chosen = packs?.find((one) => one.id === open) ?? null;

  if (error) {
    return (
      <>
        <h1>{t("nav.packs")}</h1>
        <Notice kind="error">{said(error)}</Notice>
      </>
    );
  }

  if (!packs) {
    return (
      <>
        <h1>{t("nav.packs")}</h1>
        <Panel>
          <Spinner />
        </Panel>
      </>
    );
  }

  if (packs.length === 0) {
    return (
      <>
        <h1>{t("nav.packs")}</h1>
        <Panel>
          <p style={{ marginTop: 0 }}>
            This server was started without workflow packs. Start it with <code>--packs packs</code>{" "}
            to serve the ones that ship with gromacs-rs.
          </p>
        </Panel>
      </>
    );
  }

  if (chosen) {
    return <Wizard pack={chosen} onBack={() => setOpen(null)} />;
  }

  const domains = [...new Set(packs.map((one) => one.domain))];
  return (
    <>
      <h1>{t("nav.packs")}</h1>
      {domains.map((domain) => (
        <section key={domain} style={{ marginBottom: 20 }}>
          <h2 style={{ textTransform: "capitalize" }}>{domain}</h2>
          <div className="cards">
            {packs
              .filter((one) => one.domain === domain)
              .map((one) => (
                <button key={one.id} type="button" className="card" onClick={() => setOpen(one.id)}>
                  <div className="row" style={{ justifyContent: "space-between" }}>
                    <strong>{one.name}</strong>
                    <span className="mono" style={{ color: "var(--ink-soft)" }}>
                      {one.id}
                    </span>
                  </div>
                  <p className="small">{one.summary}</p>
                  <p className="small" style={{ color: "var(--ink-soft)" }}>
                    {one.steps} steps · {one.cost}
                  </p>
                </button>
              ))}
          </div>
        </section>
      ))}
    </>
  );
}

/** The wizard of one pack: its questions, what it reports, and the plan. */
function Wizard({ pack, onBack }: { pack: WorkflowPack; onBack: () => void }) {
  const { client } = useSession();
  const [answers, setAnswers] = useState<Record<string, string>>(() => defaults(pack));
  const [plan, setPlan] = useState<WorkflowPlan | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [working, setWorking] = useState(false);

  const set = useCallback((name: string, value: string) => {
    setAnswers((old) => ({ ...old, [name]: value }));
    setPlan(null);
  }, []);

  const make = useCallback(() => {
    setWorking(true);
    setProblem(null);
    // An empty field is no answer at all: leaving it out lets the pack's own default
    // stand, and makes the server's message about the one that is really missing.
    const given = Object.fromEntries(
      Object.entries(answers).filter(([, value]) => value.trim() !== ""),
    );
    void client
      .plan({ pack: pack.id, answers: given })
      .then((made) => {
        setPlan(made);
        setWorking(false);
      })
      .catch((cause: unknown) => {
        setProblem(said(cause));
        setWorking(false);
      });
  }, [client, pack.id, answers]);

  return (
    <>
      <div className="page-head">
        <div>
          <h1>{pack.name}</h1>
          <span className="mono" style={{ color: "var(--ink-soft)" }}>
            {pack.id} · {pack.domain}
          </span>
        </div>
        <button type="button" onClick={onBack}>
          All workflows
        </button>
      </div>

      <Panel>
        <p style={{ marginTop: 0 }}>{pack.summary}</p>
        <h3>What it reports</h3>
        <ul>
          {pack.reports.map((one) => (
            <li key={one}>{one}</li>
          ))}
        </ul>
        <h3>What the result does not mean</h3>
        <ul>
          {pack.caveats.map((one) => (
            <li key={one}>{one}</li>
          ))}
        </ul>
        <p className="small">
          <strong>Cost:</strong> {pack.cost}
          {pack.reference ? (
            <>
              <br />
              <strong>Checked against:</strong> {pack.reference}
            </>
          ) : null}
        </p>
        {pack.requires.length > 0 && (
          <>
            <h3>What it needs</h3>
            <ul className="small">
              {pack.requires.map((one) => (
                <li key={one.name}>
                  <strong>{one.name}</strong> ({one.kind}) — {one.why}
                  {one.from ? ` · ${one.from}` : ""}
                </li>
              ))}
            </ul>
          </>
        )}
      </Panel>

      <Panel title="Settings">
        <div className="form">
          {pack.parameters.map((parameter) => (
            <Field
              key={parameter.name}
              parameter={parameter}
              value={answers[parameter.name] ?? ""}
              onChange={(value) => set(parameter.name, value)}
            />
          ))}
        </div>
        <div className="row" style={{ marginTop: 12 }}>
          <button type="button" className="primary" onClick={make} disabled={working}>
            Plan this workflow
          </button>
          {working && <Spinner />}
        </div>
        {problem && <Notice kind="error">{problem}</Notice>}
      </Panel>

      {plan && <PlanView plan={plan} />}
      {plan && <StartWorkflow plan={plan} />}
    </>
  );
}

/** One question. */
function Field({
  parameter,
  value,
  onChange,
}: {
  parameter: PackParameter;
  value: string;
  onChange: (value: string) => void;
}) {
  const label = parameter.unit ? `${parameter.label} (${parameter.unit})` : parameter.label;
  // A parameter with no default has to be answered; the pack cannot invent a file.
  const needed = parameter.default === null && parameter.choices.length === 0;
  const id = `pack-${parameter.name}`;
  return (
    <div className="field">
      <label htmlFor={id}>
        {label}
        {needed ? " · needed" : ""}
      </label>
      {parameter.kind === "choice" ? (
        <select id={id} value={value} onChange={(e) => onChange(e.target.value)}>
          {parameter.choices.map((choice) => (
            <option key={choice} value={choice}>
              {choice}
            </option>
          ))}
        </select>
      ) : parameter.kind === "flag" ? (
        <select id={id} value={value} onChange={(e) => onChange(e.target.value)}>
          <option value="yes">yes</option>
          <option value="no">no</option>
        </select>
      ) : (
        <input
          id={id}
          value={value}
          onChange={(e) => onChange(e.target.value)}
          inputMode={
            parameter.kind === "integer" || parameter.kind === "number" ? "decimal" : "text"
          }
          placeholder={
            parameter.kind === "file"
              ? "the hash of a file in the store"
              : parameter.kind === "atoms"
                ? "a selection, as `resn SOL`"
                : ""
          }
          className={parameter.kind === "file" || parameter.kind === "atoms" ? "mono" : undefined}
        />
      )}
      {parameter.help && <p className="small">{parameter.help}</p>}
    </div>
  );
}

/** The plan: every step, in order, and what this build cannot run. */
function PlanView({ plan }: { plan: WorkflowPlan }) {
  const blocked = plan.steps.length - plan.runnable;
  const title = useMemo(
    () => `${plan.steps.length} steps · ${plan.runnable} this build can run`,
    [plan.steps.length, plan.runnable],
  );
  return (
    <Panel title={title}>
      {blocked > 0 && (
        <Notice>
          {blocked} of the steps need something this build has not:{" "}
          <span className="mono">{plan.missing.join(", ")}</span>. The rest can be run; the plan
          below says which is which.
        </Notice>
      )}
      <table>
        <thead>
          <tr>
            <th>Step</th>
            <th>Does</th>
            <th>After</th>
            <th>This build</th>
          </tr>
        </thead>
        <tbody>
          {plan.steps.map((step) => (
            <tr key={step.id}>
              <td>
                <strong>{step.label}</strong>
                <br />
                <span className="mono small">{step.id}</span>
                {step.note && <p className="small">{step.note}</p>}
              </td>
              <td className="small">{step.kind}</td>
              <td className="mono small">{step.after.join(", ") || "—"}</td>
              <td className="small">
                {step.blocked ? (
                  <span style={{ color: "var(--warn)" }}>{step.blocked}</span>
                ) : (
                  "can run it"
                )}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </Panel>
  );
}

/** The answers a pack starts with: its own defaults, and nothing invented. */
function defaults(pack: WorkflowPack): Record<string, string> {
  const out: Record<string, string> = {};
  for (const parameter of pack.parameters) {
    out[parameter.name] = parameter.default ?? parameter.choices[0] ?? "";
  }
  return out;
}
