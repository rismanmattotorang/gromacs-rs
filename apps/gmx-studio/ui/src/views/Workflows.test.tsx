// SPDX-License-Identifier: LGPL-2.1-or-later
import { render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { Client } from "../api/client";
import type { WorkflowDetail, WorkflowStep } from "../api/types";
import { I18nProvider } from "../app/i18n";
import { SessionProvider } from "../app/session";
import { reasonIsEnough, runnableSteps } from "./StartWorkflow";
import { WorkflowPage, Workflows } from "./Workflows";

function step(over: Partial<WorkflowStep> & { id: string }): WorkflowStep {
  return {
    label: over.id,
    kind: "run",
    after: [],
    note: null,
    state: "waiting",
    job: null,
    why: null,
    options: {},
    ...over,
  };
}

const detail: WorkflowDetail = {
  workflow: {
    id: 3,
    pack: "H5",
    name: "poses, one step",
    standing: "finished",
    created: 1_700_000_000,
    ended: 1_700_000_900,
    done: 1,
    total: 3,
  },
  answers: { pose_count: "10" },
  caveats: ["MM/PBSA is a ranking, not a measurement."],
  missing: ["mmpbsa"],
  steps: [
    step({ id: "produce", state: "done", job: 7, note: "A run input file was given for it." }),
    step({
      id: "prepare",
      kind: "build",
      state: "skipped",
      why: "The control plane does not build systems.",
    }),
    step({
      id: "rank",
      kind: "analyse",
      state: "skipped",
      why: "the step it waits for, `prepare`, will not finish",
    }),
  ],
};

function serving(answer: unknown) {
  return vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url.includes("/v1/hello/")) return new Response("f".repeat(64));
    return new Response(JSON.stringify(answer));
  });
}

function show(what: "list" | "one") {
  return render(
    <I18nProvider language="en">
      <SessionProvider client={new Client("t".repeat(64))}>
        {what === "list" ? <Workflows /> : <WorkflowPage id={3} />}
      </SessionProvider>
    </I18nProvider>,
  );
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

describe("workflow runs", () => {
  it("lists what has been started, and how far each got", async () => {
    vi.stubGlobal("fetch", serving([detail.workflow]));
    show("list");
    expect(await screen.findByText("poses, one step")).toBeVisible();
    expect(screen.getByText("1 of 3")).toBeVisible();
    expect(screen.getByText("finished")).toBeVisible();
  });

  it("says where to start one when nothing has been started", async () => {
    vi.stubGlobal("fetch", serving([]));
    show("list");
    expect(await screen.findByText(/Nothing has been started yet/)).toBeVisible();
  });

  it("names every step that did not run, and the reason, rather than hiding it", async () => {
    vi.stubGlobal("fetch", serving(detail));
    show("one");
    expect(await screen.findByText("What did not run, and why")).toBeVisible();
    // Twice on purpose: beside the step, and again in the list of what did not run.
    expect(screen.getAllByText(/does not build systems/)).toHaveLength(2);
    expect(screen.getAllByText(/will not finish/)).toHaveLength(2);
  });

  it("links the step that ran to its job, and says why it did not wait", async () => {
    vi.stubGlobal("fetch", serving(detail));
    show("one");
    expect(await screen.findByRole("link", { name: "job 7" })).toBeVisible();
    expect(screen.getByText("A run input file was given for it.")).toBeVisible();
  });

  it("carries what the result does not mean onto the page of the run", async () => {
    vi.stubGlobal("fetch", serving(detail));
    show("one");
    expect(await screen.findByText(/MM\/PBSA is a ranking/)).toBeVisible();
    expect(screen.getByText(/mmpbsa/)).toBeVisible();
  });
});

describe("starting a workflow", () => {
  it("offers a file only for the steps that are a run this build can do", () => {
    const plan = {
      pack: "H5",
      name: "Dock and simulate",
      answers: {},
      missing: [],
      caveats: [],
      runnable: 1,
      steps: [
        { ...step({ id: "produce" }), step: "produce", blocked: null, needs: [] },
        { ...step({ id: "prepare", kind: "build" }), step: "prepare", blocked: null, needs: [] },
        {
          ...step({ id: "rank", kind: "run" }),
          step: "rank",
          blocked: "This build has no mmpbsa.",
          needs: ["mmpbsa"],
        },
      ],
    };
    // biome-ignore lint/suspicious/noExplicitAny: the fixture is shaped by the two types above
    const ids = runnableSteps(plan as any).map((one) => one.id);
    expect(ids).toEqual(["produce"]);
  });

  it("will not call a few words a reason for raising -maxwarn", () => {
    expect(reasonIsEnough("because")).toBe(false);
    expect(reasonIsEnough("   ")).toBe(false);
    expect(reasonIsEnough("The box is small on purpose; the warning is about that.")).toBe(true);
  });
});
