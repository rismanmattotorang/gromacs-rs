// SPDX-License-Identifier: LGPL-2.1-or-later
import { describe, expect, it } from "vitest";
import { href, parseRoute } from "./router";

describe("the router", () => {
  it("reads the routes the links produce", () => {
    const routes = [
      { view: "dashboard" },
      { view: "jobs" },
      { view: "job", id: 12 },
      { view: "submit" },
      { view: "viewer" },
      { view: "viewer", job: 3 },
      { view: "packs" },
      { view: "settings" },
    ] as const;
    for (const route of routes) {
      expect(parseRoute(href(route))).toEqual(route);
    }
  });

  it("takes an empty address for the dashboard", () => {
    expect(parseRoute("")).toEqual({ view: "dashboard" });
    expect(parseRoute("#/")).toEqual({ view: "dashboard" });
  });

  it("does not take a job number that is not one", () => {
    expect(parseRoute("#/jobs/abc")).toEqual({ view: "unknown", path: "/jobs/abc" });
    expect(parseRoute("#/jobs/-1")).toEqual({ view: "unknown", path: "/jobs/-1" });
  });

  it("names an address it does not know, rather than guessing", () => {
    expect(parseRoute("#/nowhere")).toEqual({ view: "unknown", path: "/nowhere" });
  });
});
