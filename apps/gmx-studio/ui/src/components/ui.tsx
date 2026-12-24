// SPDX-License-Identifier: LGPL-2.1-or-later
// The small pieces every view uses.

import type { ReactNode } from "react";
import type { JobState } from "../api/types";
import type { MessageKey } from "../app/i18n";
import { useI18n } from "../app/i18n";

export function Spinner() {
  const { t } = useI18n();
  return <span className="spinner" role="status" aria-label={t("loading")} />;
}

export function Panel({
  title,
  children,
  actions,
}: {
  title?: ReactNode;
  children: ReactNode;
  actions?: ReactNode;
}) {
  return (
    <section className="panel">
      {(title || actions) && (
        <div className="page-head" style={{ marginBottom: 12 }}>
          {typeof title === "string" ? <h2>{title}</h2> : title}
          {actions}
        </div>
      )}
      {children}
    </section>
  );
}

export function Fact({
  label,
  value,
  small,
}: {
  label: string;
  value: ReactNode;
  small?: boolean;
}) {
  return (
    <div className="fact">
      <dt>{label}</dt>
      <dd className={small ? "small" : undefined}>{value}</dd>
    </div>
  );
}

export function StatePill({ state }: { state: JobState }) {
  const { t } = useI18n();
  return <span className={`pill ${state}`}>{t(`state.${state}` as MessageKey)}</span>;
}

export function Notice({ children, kind }: { children: ReactNode; kind?: "error" | "warn" }) {
  return <p className={kind ? `notice ${kind}` : "notice"}>{children}</p>;
}

export function Empty({ children }: { children: ReactNode }) {
  return <p className="empty">{children}</p>;
}

export function ErrorBox({ error, onRetry }: { error: unknown; onRetry?: () => void }) {
  const { t } = useI18n();
  const message = error instanceof Error ? error.message : String(error);
  return (
    <div className="panel" role="alert">
      <h2>{t("error.title")}</h2>
      <Notice kind="error">{message}</Notice>
      {onRetry && (
        <button type="button" onClick={onRetry} style={{ marginTop: 10 }}>
          {t("error.retry")}
        </button>
      )}
    </div>
  );
}

/**
 * What went wrong, in the words the server or the browser used.
 *
 * An `Error` carries its class name when it is turned into a string, so a person reading
 * the page is told `ApiError: job 4 has no compressed trajectory to measure`. The class
 * name is for us, not for them.
 */
export function said(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

/** A byte count a person can read. Powers of ten, as disks are sold. */
export function bytes(size: number): string {
  const units = ["B", "kB", "MB", "GB", "TB"];
  let value = size;
  let unit = 0;
  while (value >= 1000 && unit < units.length - 1) {
    value /= 1000;
    unit += 1;
  }
  return `${unit === 0 ? value : value.toFixed(value < 10 ? 1 : 0)} ${units[unit]}`;
}

/** A count with thin separators, so that 1200000 is readable. */
export function count(value: number): string {
  return value.toLocaleString(undefined, { useGrouping: true });
}

/** A time the server gave as seconds since 1970. */
export function when(seconds: number | null): string {
  if (seconds === null) return "—";
  return new Date(seconds * 1000).toLocaleString();
}
