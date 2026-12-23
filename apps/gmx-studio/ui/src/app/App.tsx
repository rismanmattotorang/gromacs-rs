// SPDX-License-Identifier: LGPL-2.1-or-later
// The shell: navigation, the route, and what is shown while there is no connection.

import type { ErrorInfo, ReactNode } from "react";
import { Component, lazy, Suspense } from "react";
import { Logo } from "../components/Logo";
import { ErrorBox, Spinner } from "../components/ui";
import { Connect } from "../views/Connect";
import { JobPage } from "../views/JobPage";
import { Dashboard, JobsPage } from "../views/Jobs";
import { Settings } from "../views/Settings";
import { Submit } from "../views/Submit";

// Mol* is a large bundle and only the viewer needs it, so it is fetched when the viewer
// is first opened and not before.
const Viewer = lazy(async () => ({ default: (await import("../views/Viewer")).Viewer }));

import { Analyses } from "../views/Analyses";
import { Compare } from "../views/Compare";
import { Packs } from "../views/Packs";
import { WorkflowPage, Workflows } from "../views/Workflows";
import type { MessageKey } from "./i18n";
import { useI18n } from "./i18n";
import type { Route } from "./router";
import { href, useRoute } from "./router";
import { useSession } from "./session";
import { useTheme } from "./theme";

/** A failure in one view must not take the whole program down. */
export class Boundary extends Component<{ children: ReactNode }, { error: unknown }> {
  constructor(props: { children: ReactNode }) {
    super(props);
    this.state = { error: null };
  }

  static getDerivedStateFromError(error: unknown) {
    return { error };
  }

  componentDidCatch(error: unknown, info: ErrorInfo) {
    console.error("Studio failed to draw a view", error, info);
  }

  render() {
    if (this.state.error) {
      return <ErrorBox error={this.state.error} onRetry={() => this.setState({ error: null })} />;
    }
    return this.props.children;
  }
}

const links: { route: Route; label: MessageKey }[] = [
  { route: { view: "dashboard" }, label: "nav.dashboard" },
  { route: { view: "jobs" }, label: "nav.jobs" },
  { route: { view: "submit" }, label: "nav.submit" },
  { route: { view: "viewer" }, label: "nav.viewer" },
  { route: { view: "packs" }, label: "nav.packs" },
  { route: { view: "workflows" }, label: "nav.workflows" },
  { route: { view: "analyses" }, label: "nav.analyses" },
  { route: { view: "compare" }, label: "nav.compare" },
  { route: { view: "settings" }, label: "nav.settings" },
];

function Sidebar({ route }: { route: Route }) {
  const { t } = useI18n();
  const [theme, setTheme] = useTheme();
  return (
    <nav className="sidebar" aria-label={t("app.name")}>
      <div className="brand">
        <div className="brand-row">
          <Logo size={28} title="" />
          <strong>{t("app.name")}</strong>
        </div>
        <span>{t("app.subtitle")}</span>
      </div>
      {links.map((link) => (
        <a
          key={link.label}
          className="nav-link"
          href={href(link.route)}
          aria-current={link.route.view === route.view ? "page" : undefined}
        >
          {t(link.label)}
        </a>
      ))}
      <div className="sidebar-foot">
        <button
          type="button"
          onClick={() => setTheme(theme === "dark" ? "light" : "dark")}
          aria-label={t(theme === "dark" ? "theme.light" : "theme.dark")}
        >
          {t(theme === "dark" ? "theme.light" : "theme.dark")}
        </button>
      </div>
    </nav>
  );
}

function View({ route }: { route: Route }) {
  switch (route.view) {
    case "dashboard":
      return <Dashboard />;
    case "jobs":
      return <JobsPage />;
    case "job":
      return <JobPage id={route.id} />;
    case "submit":
      return <Submit />;
    case "viewer":
      return (
        <Suspense fallback={<Spinner />}>
          <Viewer job={route.job ?? null} />
        </Suspense>
      );
    case "packs":
      return <Packs />;
    case "analyses":
      return <Analyses job={route.job ?? null} />;
    case "compare":
      return <Compare />;
    case "workflows":
      return <Workflows />;
    case "workflow":
      return <WorkflowPage id={route.id} />;
    case "settings":
      return <Settings />;
    case "unknown":
      return (
        <p className="empty">
          {route.path} — <a href={href({ view: "dashboard" })}>back</a>
        </p>
      );
  }
}

export function App() {
  const [route] = useRoute();
  const { connection } = useSession();

  if (connection.kind === "connecting") {
    return (
      <main className="main">
        <Spinner />
      </main>
    );
  }
  if (connection.kind !== "connected") return <Connect />;

  return (
    <div className="chrome">
      <Sidebar route={route} />
      <main className="main">
        <Boundary key={href(route)}>
          <View route={route} />
        </Boundary>
      </main>
    </div>
  );
}
