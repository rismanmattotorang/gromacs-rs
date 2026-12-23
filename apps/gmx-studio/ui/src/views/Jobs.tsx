// SPDX-License-Identifier: LGPL-2.1-or-later
// The list of runs, and the dashboard that leads with the ones that are running.

import { useCallback, useEffect, useState } from "react";
import type { Job, System } from "../api/types";
import { useI18n } from "../app/i18n";
import { href } from "../app/router";
import { useSession } from "../app/session";
import { count, Empty, ErrorBox, Fact, Panel, Spinner, StatePill, when } from "../components/ui";

/** How often the list is asked for again while something is running. */
const POLL_MS = 4000;

export function useJobs(): { jobs: Job[] | null; error: unknown; reload: () => void } {
  const { client } = useSession();
  const [jobs, setJobs] = useState<Job[] | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [round, setRound] = useState(0);

  const reload = useCallback(() => setRound((n) => n + 1), []);

  // `round` is not read here: it is how `reload` asks for the list again.
  // biome-ignore lint/correctness/useExhaustiveDependencies: round is the trigger.
  useEffect(() => {
    let live = true;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const ask = async () => {
      try {
        const list = await client.jobs();
        if (!live) return;
        setJobs(list);
        setError(null);
        // Only a run in flight is worth asking about again.
        if (list.some((job) => job.state === "running" || job.state === "queued")) {
          timer = setTimeout(() => void ask(), POLL_MS);
        }
      } catch (cause) {
        if (live) setError(cause);
      }
    };
    void ask();
    return () => {
      live = false;
      if (timer) clearTimeout(timer);
    };
  }, [client, round]);

  return { jobs, error, reload };
}

export function JobsTable({ jobs }: { jobs: Job[] }) {
  const { t } = useI18n();
  if (jobs.length === 0) return <Empty>{t("jobs.none")}</Empty>;
  return (
    <table>
      <thead>
        <tr>
          <th>{t("jobs.name")}</th>
          <th>{t("jobs.state")}</th>
          <th className="num">{t("jobs.atoms")}</th>
          <th className="num">{t("jobs.steps")}</th>
          <th>{t("jobs.created")}</th>
        </tr>
      </thead>
      <tbody>
        {jobs.map((job) => (
          <tr key={job.id}>
            <td>
              <a href={href({ view: "job", id: job.id })}>{job.name}</a>
            </td>
            <td>
              <StatePill state={job.state} />
            </td>
            <td className="num">{count(job.atoms)}</td>
            <td className="num">{job.nsteps < 0 ? "—" : count(job.nsteps)}</td>
            <td>{when(job.created)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export function SystemPanel({ system }: { system: System }) {
  const { t } = useI18n();
  return (
    <Panel title={t("system.title")}>
      <dl className="grid facts" style={{ margin: 0 }}>
        <Fact label={t("system.threads")} value={system.threads} />
        <Fact label={t("system.simd")} value={system.simd} />
        <Fact label={t("system.running")} value={system.max_running} />
        <Fact label={t("system.version")} value={system.version} small />
        <Fact
          label={t("system.engine")}
          value={<span className="mono">{system.engine.slice(0, 12)}</span>}
          small
        />
        <Fact label="OS" value={`${system.os} ${system.arch}`} small />
      </dl>
    </Panel>
  );
}

export function Dashboard() {
  const { t } = useI18n();
  const { connection } = useSession();
  const { jobs, error, reload } = useJobs();
  if (error) return <ErrorBox error={error} onRetry={reload} />;
  const running = jobs?.filter((job) => job.state === "running" || job.state === "queued") ?? [];
  const recent = jobs?.slice(0, 10) ?? [];
  return (
    <>
      <div className="page-head">
        <div>
          <h1>{t("nav.dashboard")}</h1>
          <p style={{ color: "var(--ink-faint)", margin: 0 }}>{t("app.subtitle")}</p>
        </div>
        <a className="button" href={href({ view: "submit" })}>
          {t("nav.submit")}
        </a>
      </div>
      {connection.kind === "connected" && <SystemPanel system={connection.system} />}
      <Panel title={`${t("jobs.title")} — ${running.length}`}>
        {jobs === null ? <Spinner /> : <JobsTable jobs={running} />}
      </Panel>
      <Panel title={t("jobs.title")}>
        {jobs === null ? <Spinner /> : <JobsTable jobs={recent} />}
      </Panel>
      <p className="notice" style={{ marginTop: 16 }}>
        {t("judgement.note")}
      </p>
    </>
  );
}

export function JobsPage() {
  const { t } = useI18n();
  const { jobs, error, reload } = useJobs();
  if (error) return <ErrorBox error={error} onRetry={reload} />;
  return (
    <>
      <div className="page-head">
        <h1>{t("jobs.title")}</h1>
        <a className="button" href={href({ view: "submit" })}>
          {t("nav.submit")}
        </a>
      </div>
      <Panel>{jobs === null ? <Spinner /> : <JobsTable jobs={jobs} />}</Panel>
    </>
  );
}
