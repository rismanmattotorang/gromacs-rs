// SPDX-License-Identifier: LGPL-2.1-or-later
// Language, theme and the connection.

import type { Language } from "../app/i18n";
import { languages, useI18n } from "../app/i18n";
import { useSession } from "../app/session";
import type { ThemeChoice } from "../app/theme";
import { useTheme } from "../app/theme";
import { Panel } from "../components/ui";

const themes: ThemeChoice[] = ["system", "light", "dark"];
const names: Record<Language, string> = { en: "English", zh: "中文" };

export function Settings() {
  const { t, language, setLanguage } = useI18n();
  const [theme, setTheme] = useTheme();
  const { connection, disconnect } = useSession();
  return (
    <>
      <h1>{t("nav.settings")}</h1>
      <Panel>
        <label className="field">
          <span>{t("language")}</span>
          <select value={language} onChange={(e) => setLanguage(e.target.value as Language)}>
            {languages.map((code) => (
              <option key={code} value={code}>
                {names[code]}
              </option>
            ))}
          </select>
        </label>
        <label className="field">
          <span>{t("theme.title")}</span>
          <select value={theme} onChange={(e) => setTheme(e.target.value as ThemeChoice)}>
            {themes.map((choice) => (
              <option key={choice} value={choice}>
                {t(`theme.${choice}` as "theme.light" | "theme.dark" | "theme.system")}
              </option>
            ))}
          </select>
        </label>
      </Panel>
      <Panel title={t("connect.title")}>
        {connection.kind === "connected" && (
          <p className="mono" style={{ marginTop: 0 }}>
            gmx-control {connection.system.version} · {connection.system.os}{" "}
            {connection.system.arch}
          </p>
        )}
        <button type="button" onClick={disconnect}>
          {t("connect.forget")}
        </button>
      </Panel>
    </>
  );
}
