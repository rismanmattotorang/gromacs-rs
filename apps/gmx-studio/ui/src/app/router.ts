// SPDX-License-Identifier: LGPL-2.1-or-later
// A router of our own, over the address fragment. It is forty lines, works the same in
// the desktop shell (where there is no server to rewrite paths) and in a browser, and
// saves a dependency that would need an ADR.

import { useCallback, useEffect, useState } from "react";

/** Where the person is. */
export type Route =
  | { view: "dashboard" }
  | { view: "jobs" }
  | { view: "job"; id: number }
  | { view: "submit" }
  | { view: "viewer"; job?: number }
  | { view: "packs" }
  | { view: "analyses"; job?: number }
  | { view: "compare" }
  | { view: "workflows" }
  | { view: "workflow"; id: number }
  | { view: "settings" }
  | { view: "unknown"; path: string };

/** Reads a route from a path such as `/jobs/12`. */
export function parseRoute(path: string): Route {
  const parts = path
    .replace(/^#?\/?/, "")
    .split("/")
    .filter(Boolean);
  const [head, second] = parts;
  if (head === undefined || head === "dashboard") return { view: "dashboard" };
  if (head === "jobs") {
    if (second === undefined) return { view: "jobs" };
    const id = Number(second);
    if (Number.isInteger(id) && id >= 0) return { view: "job", id };
  }
  if (head === "submit") return { view: "submit" };
  if (head === "viewer") {
    const id = second === undefined ? Number.NaN : Number(second);
    return Number.isInteger(id) ? { view: "viewer", job: id } : { view: "viewer" };
  }
  if (head === "packs") return { view: "packs" };
  if (head === "analyses") {
    const id = second === undefined ? Number.NaN : Number(second);
    return Number.isInteger(id) ? { view: "analyses", job: id } : { view: "analyses" };
  }
  if (head === "compare") return { view: "compare" };
  if (head === "workflows") {
    if (second === undefined) return { view: "workflows" };
    const id = Number(second);
    if (Number.isInteger(id) && id >= 0) return { view: "workflow", id };
  }
  if (head === "settings") return { view: "settings" };
  return { view: "unknown", path: `/${parts.join("/")}` };
}

/** The address of a route, for a link the person can copy. */
export function href(route: Route): string {
  switch (route.view) {
    case "dashboard":
      return "#/";
    case "jobs":
      return "#/jobs";
    case "job":
      return `#/jobs/${route.id}`;
    case "submit":
      return "#/submit";
    case "viewer":
      return route.job === undefined ? "#/viewer" : `#/viewer/${route.job}`;
    case "packs":
      return "#/packs";
    case "analyses":
      return route.job === undefined ? "#/analyses" : `#/analyses/${route.job}`;
    case "compare":
      return "#/compare";
    case "workflows":
      return "#/workflows";
    case "workflow":
      return `#/workflows/${route.id}`;
    case "settings":
      return "#/settings";
    case "unknown":
      return `#${route.path}`;
  }
}

function current(): Route {
  return parseRoute(typeof window === "undefined" ? "" : window.location.hash);
}

/** The route now, and a way to go to another. */
export function useRoute(): [Route, (route: Route) => void] {
  const [route, setRoute] = useState<Route>(current);
  useEffect(() => {
    const onChange = () => setRoute(current());
    window.addEventListener("hashchange", onChange);
    return () => window.removeEventListener("hashchange", onChange);
  }, []);
  const go = useCallback((next: Route) => {
    window.location.hash = href(next);
  }, []);
  return [route, go];
}
