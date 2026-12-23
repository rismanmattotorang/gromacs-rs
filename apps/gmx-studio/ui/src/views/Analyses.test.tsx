// SPDX-License-Identifier: LGPL-2.1-or-later
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { Client } from "../api/client";
import type { AnalysisAnswer, AnalysisKind, Job } from "../api/types";
import { I18nProvider } from "../app/i18n";
import { SessionProvider } from "../app/session";
import { Analyses } from "./Analyses";

const kinds: AnalysisKind[] = [
  { id: "rmsd", title: "RMSD", summary: "How far the atoms have moved.", uses: [] },
  {
    id: "rdf",
    title: "Radial distribution function",
    summary: "How many neighbours there are at each distance.",
    uses: ["second", "cutoff", "bins"],
  },
];

const job: Job = {
  id: 3,
  name: "bilayer",
  state: "finished",
  tpr: "a".repeat(64),
  engine: "abc123def456",
  threads: 4,
  atoms: 923,
  nsteps: 1000,
  timestep: "0.002",
  parent: null,
  created: 1_766_000_000,
  started: 1_766_000_001,
  ended: 1_766_000_100,
  error: null,
  outputs: [],
};

const answer: AnalysisAnswer = {
  id: "rmsd",
  title: "RMSD of all",
  x_name: "time",
  x_unit: "ps",
  series: [
    {
      name: "RMSD",
      unit: "nm",
      points: [
        [0, 0],
        [1, 0.12],
      ],
    },
  ],
  notes: ["The fit was least squares over the same atoms."],
  frames: 2,
  atoms: 923,
  warnings: ["`water` chose no atom in this group."],
};

function server(sent: { body?: unknown } = {}) {
  return vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (url.includes("/v1/hello/")) return new Response("f".repeat(64));
    if (url.endsWith("/v1/analyses") && (init?.method ?? "GET") === "GET") {
      return new Response(JSON.stringify(kinds));
    }
    if (url.endsWith("/v1/analyses")) {
      sent.body = JSON.parse(String(init?.body ?? "{}"));
      return new Response(JSON.stringify(answer));
    }
    if (url.endsWith("/v1/jobs")) return new Response(JSON.stringify([job]));
    return new Response(JSON.stringify({ error: `no route for ${url}` }), { status: 404 });
  });
}

function show() {
  return render(
    <I18nProvider language="en">
      <SessionProvider client={new Client("t".repeat(64))}>
        <Analyses />
      </SessionProvider>
    </I18nProvider>,
  );
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("the analyses page", () => {
  it("offers what the server says it can measure", async () => {
    vi.stubGlobal("fetch", server());
    show();
    expect(await screen.findByRole("option", { name: "RMSD" })).toBeInTheDocument();
    expect(screen.getByRole("option", { name: /radial distribution/i })).toBeInTheDocument();
  });

  it("asks only for the fields the chosen analysis uses", async () => {
    vi.stubGlobal("fetch", server());
    show();
    await screen.findByRole("option", { name: "RMSD" });
    expect(screen.queryByLabelText(/cut-off/i)).toBeNull();
    await userEvent.selectOptions(screen.getByLabelText("Analysis"), "rdf");
    expect(screen.getByLabelText(/cut-off/i)).toBeVisible();
    expect(screen.getByLabelText("Second group")).toBeVisible();
  });

  it("measures, and shows the notes beside the answer", async () => {
    vi.stubGlobal("fetch", server());
    show();
    await screen.findByRole("option", { name: "RMSD" });
    await userEvent.click(screen.getByRole("button", { name: "Measure" }));
    expect(await screen.findByText(/least squares/i)).toBeVisible();
    expect(screen.getByText(/Over 2 frames and 923 atoms/)).toBeVisible();
  });

  it("shows a warning of the selection rather than hiding it", async () => {
    vi.stubGlobal("fetch", server());
    show();
    await screen.findByRole("option", { name: "RMSD" });
    await userEvent.click(screen.getByRole("button", { name: "Measure" }));
    expect(await screen.findByText(/chose no atom/i)).toBeVisible();
  });

  it("sends the run and the selection the person chose", async () => {
    const sent: { body?: unknown } = {};
    vi.stubGlobal("fetch", server(sent));
    show();
    await screen.findByRole("option", { name: "RMSD" });
    const selection = screen.getByLabelText("Atoms");
    await userEvent.clear(selection);
    await userEvent.type(selection, "protein");
    await userEvent.click(screen.getByRole("button", { name: "Measure" }));
    await screen.findByText(/least squares/i);
    expect(sent.body).toMatchObject({ job: 3, kind: "rmsd", selection: "protein" });
  });

  it("refuses to ask with no atoms named, and says why", async () => {
    vi.stubGlobal("fetch", server());
    show();
    await screen.findByRole("option", { name: "RMSD" });
    await userEvent.clear(screen.getByLabelText("Atoms"));
    await userEvent.click(screen.getByRole("button", { name: "Measure" }));
    expect(screen.getByText(/which atoms to measure/i)).toBeVisible();
  });

  it("offers the numbers and the chart as files", async () => {
    vi.stubGlobal("fetch", server());
    show();
    await screen.findByRole("option", { name: "RMSD" });
    await userEvent.click(screen.getByRole("button", { name: "Measure" }));
    expect(await screen.findByRole("button", { name: /CSV/ })).toBeVisible();
    expect(screen.getByRole("button", { name: /SVG/ })).toBeVisible();
    expect(screen.getByRole("button", { name: /PNG/ })).toBeVisible();
  });
});
