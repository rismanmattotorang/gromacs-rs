// SPDX-License-Identifier: LGPL-2.1-or-later
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { Client } from "../api/client";
import type { WorkflowPack, WorkflowPlan } from "../api/types";
import { I18nProvider } from "../app/i18n";
import { SessionProvider } from "../app/session";
import { Packs } from "./Packs";

const pack: WorkflowPack = {
  id: "B5",
  name: "Film formation by solvent evaporation",
  domain: "cosmetics",
  summary: "Solvent is taken away round by round until a film is left.",
  reports: ["the density profile of each round"],
  caveats: ["A glass transition from a nanosecond anneal is not the measured one."],
  cost: "A day to a week",
  reference: "The density of the dry polymer",
  requires: [
    { kind: "forcefield", name: "An atomistic force field", why: "both phases", from: null },
  ],
  parameters: [
    {
      name: "rounds",
      kind: "integer",
      label: "Evaporation rounds",
      help: "How many times solvent is taken away.",
      default: "20",
      min: 2,
      max: 200,
      choices: [],
      unit: null,
    },
  ],
  steps: 6,
  missing: ["density"],
};

const plan: WorkflowPlan = {
  pack: "B5",
  name: pack.name,
  answers: { rounds: "3" },
  steps: [
    {
      id: "evaporate.1",
      step: "evaporate",
      label: "Take solvent away and run (1 of 3)",
      kind: "run",
      after: ["equilibrate"],
      note: null,
      options: {},
      needs: [],
      blocked: null,
    },
    {
      id: "density",
      step: "density",
      label: "Density profile of each round",
      kind: "analyse",
      after: ["evaporate.1"],
      note: null,
      options: {},
      needs: ["density"],
      blocked: "this build has no density",
    },
  ],
  missing: ["density"],
  caveats: pack.caveats,
  runnable: 1,
};

/** A server that answers the packs and the plan. */
function server(packs: WorkflowPack[] = [pack]) {
  return vi.fn(async (input: RequestInfo | URL, _init?: RequestInit) => {
    const url = String(input);
    if (url.includes("/v1/hello/")) return new Response("f".repeat(64));
    if (url.endsWith("/v1/packs")) return new Response(JSON.stringify(packs));
    if (url.endsWith("/v1/workflows/plan")) return new Response(JSON.stringify(plan));
    return new Response(JSON.stringify({ error: `no route for ${url}` }), { status: 404 });
  });
}

function show() {
  return render(
    <I18nProvider language="en">
      <SessionProvider client={new Client("t".repeat(64))}>
        <Packs />
      </SessionProvider>
    </I18nProvider>,
  );
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("the workflows page", () => {
  it("lists the packs by domain", async () => {
    vi.stubGlobal("fetch", server());
    show();
    expect(await screen.findByText(pack.name)).toBeVisible();
    expect(screen.getByRole("heading", { name: /cosmetics/i })).toBeVisible();
  });

  it("says so when the server was started without packs, instead of showing nothing", async () => {
    vi.stubGlobal("fetch", server([]));
    show();
    expect(await screen.findByText(/started without workflow packs/i)).toBeVisible();
  });

  it("shows what the result does not mean before anything is planned", async () => {
    vi.stubGlobal("fetch", server());
    show();
    await userEvent.click(await screen.findByText(pack.name));
    expect(screen.getByRole("heading", { name: /does not mean/i })).toBeVisible();
    expect(screen.getByText(/glass transition/i)).toBeVisible();
  });

  it("makes a field for every question of the pack, with its default", async () => {
    vi.stubGlobal("fetch", server());
    show();
    await userEvent.click(await screen.findByText(pack.name));
    const field = screen.getByLabelText("Evaporation rounds");
    expect(field).toHaveValue("20");
  });

  it("plans, and marks the steps this build cannot run", async () => {
    const fetcher = server();
    vi.stubGlobal("fetch", fetcher);
    show();
    await userEvent.click(await screen.findByText(pack.name));
    await userEvent.click(screen.getByRole("button", { name: /plan this workflow/i }));
    expect(await screen.findByText("this build has no density")).toBeVisible();
    expect(screen.getByText(/1 this build can run/)).toBeVisible();
    const sent = fetcher.mock.calls.find((call) => String(call[0]).endsWith("/workflows/plan"));
    expect(JSON.parse(String(sent?.[1]?.body ?? "{}"))).toMatchObject({
      pack: "B5",
      answers: { rounds: "20" },
    });
  });

  it("shows what the server said when a plan is refused", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("/v1/hello/")) return new Response("f".repeat(64));
        if (url.endsWith("/v1/packs")) return new Response(JSON.stringify([pack]));
        return new Response(JSON.stringify({ error: "`rounds` is above 200" }), { status: 400 });
      }),
    );
    show();
    await userEvent.click(await screen.findByText(pack.name));
    await userEvent.click(screen.getByRole("button", { name: /plan this workflow/i }));
    expect(await screen.findByText(/is above 200/)).toBeVisible();
  });
});
