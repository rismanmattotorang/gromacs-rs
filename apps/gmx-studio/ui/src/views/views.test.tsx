// SPDX-License-Identifier: LGPL-2.1-or-later
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { Client } from "../api/client";
import type { Job, System } from "../api/types";
import { App } from "../app/App";
import { I18nProvider } from "../app/i18n";
import { SessionProvider } from "../app/session";
import { JobsTable } from "./Jobs";

const system: System = {
  version: "0.1.0",
  os: "linux",
  arch: "x86_64",
  threads: 8,
  simd: "AVX2_256",
  engine: "abc123def456",
  max_running: 1,
};

const job: Job = {
  id: 1,
  name: "water box",
  state: "running",
  tpr: "a".repeat(64),
  engine: "abc123def456",
  threads: 4,
  atoms: 3000,
  nsteps: 5000,
  timestep: "0.002",
  parent: null,
  created: 1_766_000_000,
  started: 1_766_000_001,
  ended: null,
  error: null,
  outputs: [],
};

/** A server that answers the few requests the shell makes at startup. */
function server(answers: Record<string, unknown> = {}) {
  return vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url.includes("/v1/hello/")) return new Response("f".repeat(64), { status: 200 });
    if (url.endsWith("/v1/system")) return new Response(JSON.stringify(answers.system ?? system));
    if (url.endsWith("/v1/jobs")) return new Response(JSON.stringify(answers.jobs ?? [job]));
    return new Response(JSON.stringify({ error: `no route for ${url}` }), { status: 404 });
  });
}

function show(client: Client) {
  return render(
    <I18nProvider language="en">
      <SessionProvider client={client}>
        <App />
      </SessionProvider>
    </I18nProvider>,
  );
}

afterEach(() => {
  vi.unstubAllGlobals();
  window.sessionStorage.clear();
  window.location.hash = "";
});

describe("the shell", () => {
  it("asks for a token when it has none", async () => {
    vi.stubGlobal("fetch", server());
    show(new Client(""));
    expect(await screen.findByRole("heading", { name: /connect to a server/i })).toBeVisible();
  });

  it("shows the machine and the runs once the token is accepted", async () => {
    vi.stubGlobal("fetch", server());
    show(new Client("good-token"));
    expect(await screen.findByText("AVX2_256")).toBeVisible();
    // It appears twice on the dashboard: once among the running runs, once among the
    // recent ones.
    expect((await screen.findAllByRole("link", { name: "water box" })).length).toBe(2);
  });

  it("says that the token was refused rather than showing an empty page", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) =>
        String(input).includes("/v1/hello/")
          ? new Response("f".repeat(64))
          : new Response(JSON.stringify({ error: "no" }), { status: 401 }),
      ),
    );
    show(new Client("wrong"));
    expect(await screen.findByText(/token was refused/i)).toBeVisible();
  });

  it("does not send the token to a program that cannot prove it knows it", async () => {
    const fetched = vi.fn(async (input: RequestInfo | URL, _init?: RequestInit) =>
      String(input).includes("/v1/hello/")
        ? new Response("not a proof", { status: 200 })
        : new Response("{}", { status: 200 }),
    );
    vi.stubGlobal("fetch", fetched);
    show(new Client("secret"));
    await screen.findByText(/did not prove/i);
    for (const call of fetched.mock.calls) {
      const headers = new Headers((call[1] as RequestInit | undefined)?.headers);
      expect(headers.get("Authorization")).toBeNull();
    }
  });

  it("goes to a run when its name is followed", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("/v1/hello/")) return new Response("f".repeat(64));
        if (url.endsWith("/v1/system")) return new Response(JSON.stringify(system));
        if (url.endsWith("/v1/jobs")) return new Response(JSON.stringify([job]));
        if (url.endsWith("/v1/jobs/1")) return new Response(JSON.stringify(job));
        if (url.includes("/events")) return new Response("", { status: 200 });
        return new Response("{}", { status: 404 });
      }),
    );
    show(new Client("good-token"));
    const [link] = await screen.findAllByRole("link", { name: "water box" });
    if (!link) throw new Error("the run is not listed");
    await userEvent.click(link);
    await waitFor(() => expect(window.location.hash).toBe("#/jobs/1"));
  });
});

describe("the table of runs", () => {
  it("says so when there are none, instead of showing an empty frame", () => {
    render(
      <I18nProvider language="en">
        <JobsTable jobs={[]} />
      </I18nProvider>,
    );
    expect(screen.getByText("No runs yet.")).toBeVisible();
  });

  it("names the state in words beside its colour", () => {
    render(
      <I18nProvider language="en">
        <JobsTable jobs={[{ ...job, state: "failed" }]} />
      </I18nProvider>,
    );
    expect(screen.getByText("failed")).toBeVisible();
  });
});
