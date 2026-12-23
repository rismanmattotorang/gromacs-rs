// SPDX-License-Identifier: LGPL-2.1-or-later
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { Client } from "../api/client";
import type { Job, ObservedTerm } from "../api/types";
import { I18nProvider } from "../app/i18n";
import { SessionProvider } from "../app/session";
import { Compare, rowsOf } from "./Compare";

function run(id: number, over: Partial<Job> = {}): Job {
  return {
    id,
    name: `run ${id}`,
    state: "finished",
    tpr: "a".repeat(64),
    engine: "b".repeat(64),
    threads: 4,
    atoms: 923,
    nsteps: 1000,
    timestep: "0.002",
    parent: null,
    created: 0,
    started: 1,
    ended: 2,
    error: null,
    outputs: [],
    ...over,
  };
}

const term = (name: string, mean: number): ObservedTerm => ({
  name,
  unit: "K",
  points: [
    [0, mean - 1],
    [1, mean + 1],
  ],
  mean,
  drift: 0.01,
  moved: true,
});

function server() {
  return vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url.includes("/v1/hello/")) return new Response("f".repeat(64));
    if (url.endsWith("/v1/jobs")) return new Response(JSON.stringify([run(1), run(2)]));
    if (url.endsWith("/v1/jobs/1/observables")) {
      return new Response(JSON.stringify([term("Temperature", 300)]));
    }
    if (url.endsWith("/v1/jobs/2/observables")) {
      return new Response(JSON.stringify([term("Temperature", 310)]));
    }
    return new Response(JSON.stringify({ error: `no route for ${url}` }), { status: 404 });
  });
}

function show() {
  return render(
    <I18nProvider language="en">
      <SessionProvider client={new Client("t".repeat(64))}>
        <Compare />
      </SessionProvider>
    </I18nProvider>,
  );
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("comparing runs", () => {
  it("marks the facts the runs disagree on, and only those", () => {
    const rows = rowsOf([run(1), run(2, { threads: 8 })]);
    const threads = rows.find((row) => row.name === "threads");
    const atoms = rows.find((row) => row.name === "atoms");
    expect(threads?.same).toBe(false);
    expect(atoms?.same).toBe(true);
  });

  it("asks for at least two runs before it compares anything", async () => {
    vi.stubGlobal("fetch", server());
    show();
    expect(await screen.findByRole("button", { name: "Compare" })).toBeEnabled();
  });

  it("shows what was different and what each run did", async () => {
    vi.stubGlobal("fetch", server());
    show();
    await screen.findByRole("button", { name: "Compare" });
    await userEvent.click(screen.getByRole("button", { name: "Compare" }));
    expect(await screen.findByText("What was different")).toBeVisible();
    expect(await screen.findByText("Temperature")).toBeVisible();
    expect(screen.getByText("300")).toBeVisible();
    expect(screen.getByText("310")).toBeVisible();
  });

  it("says so when a run has written no energies, instead of showing an empty chart", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("/v1/hello/")) return new Response("f".repeat(64));
        if (url.endsWith("/v1/jobs")) return new Response(JSON.stringify([run(1), run(2)]));
        return new Response(JSON.stringify({ error: "run 2 has written no energy file yet" }), {
          status: 404,
        });
      }),
    );
    show();
    await screen.findByRole("button", { name: "Compare" });
    await userEvent.click(screen.getByRole("button", { name: "Compare" }));
    expect(await screen.findAllByText(/no energy file yet/)).toHaveLength(2);
  });
});
