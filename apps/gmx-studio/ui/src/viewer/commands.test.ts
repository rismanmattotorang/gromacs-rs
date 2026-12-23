// SPDX-License-Identifier: LGPL-2.1-or-later
import { describe, expect, it } from "vitest";
import { type Command, parseCommand, selectionOf } from "./commands";

function command(line: string): Command {
  const parsed = parseCommand(line);
  if (!parsed.ok) throw new Error(parsed.error.message);
  return parsed.command;
}

describe("the command bar's language", () => {
  it("reads a representation and the selection after the comma", () => {
    expect(command("show cartoon, polymer")).toEqual({
      verb: "show",
      representation: "cartoon",
      selection: "polymer",
    });
  });

  it("reads a representation on its own", () => {
    expect(command("show sticks")).toEqual({
      verb: "show",
      representation: "sticks",
      selection: null,
    });
  });

  it("reads `hide everything`", () => {
    expect(command("hide everything")).toEqual({
      verb: "hide",
      representation: "everything",
      selection: null,
    });
    expect(command("hide")).toEqual({
      verb: "hide",
      representation: "everything",
      selection: null,
    });
  });

  it("names a selection", () => {
    expect(command("select pocket, byres (resn LIG around 0.5)")).toEqual({
      verb: "select",
      name: "pocket",
      selection: "byres (resn LIG around 0.5)",
    });
  });

  it("takes a bare selection as one to name `sele`", () => {
    expect(command("protein and name CA")).toEqual({
      verb: "select",
      name: "sele",
      selection: "protein and name CA",
    });
  });

  it("reads a colouring, with or without a selection", () => {
    expect(command("color element")).toEqual({
      verb: "color",
      colouring: "element",
      selection: null,
    });
    expect(command("colour chainbows, polymer")).toEqual({
      verb: "color",
      colouring: "chainbows",
      selection: "polymer",
    });
  });

  it("reads the camera commands", () => {
    expect(command("reset")).toEqual({ verb: "reset" });
    expect(command("zoom resn LIG")).toEqual({ verb: "zoom", selection: "resn LIG" });
  });

  it("refuses an empty line and says so", () => {
    const parsed = parseCommand("   ");
    expect(parsed.ok).toBe(false);
    if (!parsed.ok) expect(parsed.error.message).toContain("command");
  });

  it("refuses a colouring that is missing", () => {
    const parsed = parseCommand("color");
    expect(parsed.ok).toBe(false);
  });

  it("knows which commands carry a selection", () => {
    expect(selectionOf(command("show cartoon, polymer"))).toBe("polymer");
    expect(selectionOf(command("show cartoon"))).toBeNull();
    expect(selectionOf(command("reset"))).toBeNull();
  });
});
