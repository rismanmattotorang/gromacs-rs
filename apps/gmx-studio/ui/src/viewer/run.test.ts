// SPDX-License-Identifier: LGPL-2.1-or-later
import { afterEach, describe, expect, it, vi } from "vitest";
import { Client } from "../api/client";
import type { Selected } from "../api/types";
import { parseCommand } from "./commands";
import type { Viewer } from "./plugin";
import { atomsOf, runCommand, type Scene } from "./run";

const chose: Selected = {
  ok: true,
  error: null,
  start: 0,
  end: 0,
  count: 3,
  total: 10,
  indices: [0, 1, 2],
  truncated: false,
  warnings: [],
};

/** A viewer that records what it was asked to draw. */
function viewer() {
  return {
    showSelection: vi.fn(async () => 3),
    show: vi.fn(async () => undefined),
    hideAll: vi.fn(async () => undefined),
    colour: vi.fn(async () => undefined),
    resetCamera: vi.fn(() => undefined),
  };
}

function scene(answer: Selected = chose) {
  const drawn = viewer();
  const fetcher = vi.fn(
    async (_input: RequestInfo | URL, _init?: RequestInit) => new Response(JSON.stringify(answer)),
  );
  vi.stubGlobal("fetch", fetcher);
  const client = new Client("t".repeat(64));
  const one: Scene = {
    client,
    viewer: drawn as unknown as Viewer,
    job: 3,
    named: new Map<string, string>(),
  };
  return { scene: one, drawn, fetcher };
}

function command(line: string) {
  const parsed = parseCommand(line);
  if (!parsed.ok) throw new Error(parsed.error.message);
  return parsed.command;
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("running a command", () => {
  it("asks the server which atoms a selection holds, over the trajectory's atoms", async () => {
    const { scene, fetcher } = scene0();
    await atomsOf(scene, "protein");
    const sent = fetcher.mock.calls[0];
    expect(sent).toBeDefined();
    const body = JSON.parse(String(sent?.[1]?.body ?? "{}"));
    expect(body).toMatchObject({ text: "protein", job: 3, atoms: "trajectory" });
  });

  it("draws a representation over the chosen atoms", async () => {
    const { scene, drawn } = scene0();
    const said = await runCommand(scene, command("show cartoon, polymer"));
    expect(drawn.showSelection).toHaveBeenCalledWith("polymer", [0, 1, 2], "cartoon");
    expect(said.kind).toBe("ok");
    expect(said.text).toContain("3 atoms");
  });

  it("draws a representation over everything when there is no selection", async () => {
    const { scene, drawn } = scene0();
    await runCommand(scene, command("show sticks"));
    expect(drawn.show).toHaveBeenCalledWith("sticks");
  });

  it("keeps a named selection as the text it stands for, not as its atoms", async () => {
    const { scene, fetcher } = scene0();
    await runCommand(scene, command("select pocket, resn LIG"));
    expect(scene.named.get("pocket")).toBe("resn LIG");
    await runCommand(scene, command("show spheres, pocket"));
    const sent = fetcher.mock.calls[1];
    expect(JSON.parse(String(sent?.[1]?.body ?? "{}")).text).toBe("resn LIG");
  });

  it("resolves a name built on another name", async () => {
    const { scene, fetcher } = scene0();
    scene.named.set("lig", "resn LIG");
    scene.named.set("pocket", "lig");
    await atomsOf(scene, "pocket");
    const sent = fetcher.mock.calls[0];
    expect(JSON.parse(String(sent?.[1]?.body ?? "{}")).text).toBe("resn LIG");
  });

  it("hides everything", async () => {
    const { scene, drawn } = scene0();
    await runCommand(scene, command("hide everything"));
    expect(drawn.hideAll).toHaveBeenCalled();
  });

  it("colours what is drawn", async () => {
    const { scene, drawn } = scene0();
    await runCommand(scene, command("color element"));
    expect(drawn.colour).toHaveBeenCalledWith("element");
  });

  it("says what is wrong with a selection instead of drawing", async () => {
    const refused: Selected = {
      ...chose,
      ok: false,
      error: "there is no selector `wibble`",
      count: 0,
      indices: [],
    };
    const { scene, drawn } = scene0(refused);
    const said = await runCommand(scene, command("show cartoon, wibble"));
    expect(said.kind).toBe("error");
    expect(said.text).toContain("wibble");
    expect(drawn.showSelection).not.toHaveBeenCalled();
  });

  it("passes the server's warning on", async () => {
    const warned: Selected = { ...chose, warnings: ["this system carries no chain identifier"] };
    const { scene } = scene0(warned);
    const said = await runCommand(scene, command("show cartoon, chain A"));
    expect(said.kind).toBe("warn");
    expect(said.text).toContain("chain");
  });

  it("says so when a selection chose no atom", async () => {
    const none: Selected = { ...chose, count: 0, indices: [] };
    const { scene, drawn } = scene0(none);
    const said = await runCommand(scene, command("show cartoon, resn XXX"));
    expect(said.kind).toBe("warn");
    expect(drawn.showSelection).not.toHaveBeenCalled();
  });

  // The helper is named apart so that the tests above read as sentences.
  function scene0(answer: Selected = chose) {
    return scene(answer);
  }
});
