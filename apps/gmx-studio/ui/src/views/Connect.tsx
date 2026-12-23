// SPDX-License-Identifier: LGPL-2.1-or-later
// Shown until the server accepts a token.

import { useState } from "react";
import type { MessageKey } from "../app/i18n";
import { useI18n } from "../app/i18n";
import { useSession } from "../app/session";
import { Logo } from "../components/Logo";
import { Notice, Spinner } from "../components/ui";

export function Connect() {
  const { t } = useI18n();
  const { connection, connect } = useSession();
  const [token, setToken] = useState("");
  const [busy, setBusy] = useState(false);

  const reason =
    connection.kind === "unauthorised"
      ? connection.reason
      : connection.kind === "unreachable"
        ? connection.reason
        : undefined;
  // A reason that is one of our keys is a message; anything else is the system's words.
  const message = reason?.startsWith("connect.") ? t(reason as MessageKey) : reason;

  return (
    <main className="main" style={{ maxWidth: 520, margin: "10vh auto" }}>
      <div className="row" style={{ gap: 12, alignItems: "center" }}>
        <Logo size={44} title="" />
        <h1 style={{ margin: 0 }}>{t("connect.title")}</h1>
      </div>
      <p style={{ color: "var(--ink-soft)" }}>{t("connect.explain")}</p>
      {message && <Notice kind="error">{message}</Notice>}
      <form
        className="panel"
        style={{ marginTop: 16 }}
        onSubmit={(e) => {
          e.preventDefault();
          setBusy(true);
          void connect(token.trim()).finally(() => setBusy(false));
        }}
      >
        <label className="field">
          <span>{t("connect.token")}</span>
          <input
            type="password"
            autoComplete="off"
            spellCheck={false}
            value={token}
            onChange={(e) => setToken(e.target.value)}
            // The token is 64 hexadecimal characters; a paste of the whole file works too.
            placeholder="0123456789abcdef…"
          />
        </label>
        <button type="submit" className="primary" disabled={busy || token.trim().length === 0}>
          {busy ? <Spinner /> : t("connect.submit")}
        </button>
      </form>
    </main>
  );
}
