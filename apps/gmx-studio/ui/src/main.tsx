// SPDX-License-Identifier: LGPL-2.1-or-later
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { inDesktop, pageOf, startServer } from "./api/desktop";
import { App, Boundary } from "./app/App";
import { I18nProvider } from "./app/i18n";
import { SessionProvider } from "./app/session";
import "./app/styles.css";

const root = document.getElementById("root");
if (!root) throw new Error("the page has no #root");

/**
 * This is the page built into the desktop shell. The shell normally opens the page its
 * own server serves and this one is never seen; it is what the person gets when no
 * server could be started, so it asks the shell for one and then goes to it.
 *
 * A shell that still cannot start one is not a reason to show nothing: the page then
 * asks for a server as the browser build does.
 */
async function openTheServersOwnPage(): Promise<void> {
  if (!inDesktop()) return;
  try {
    const page = pageOf(await startServer());
    if (page) window.location.replace(page);
  } catch (error) {
    console.error("the shell could not start a server", error);
  }
}

await openTheServersOwnPage();

createRoot(root).render(
  <StrictMode>
    <Boundary>
      <I18nProvider>
        <SessionProvider>
          <App />
        </SessionProvider>
      </I18nProvider>
    </Boundary>
  </StrictMode>,
);
