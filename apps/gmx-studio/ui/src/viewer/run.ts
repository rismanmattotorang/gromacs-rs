// SPDX-License-Identifier: LGPL-2.1-or-later
// Running a command of the bar: the selection goes to the server, the drawing to Mol*.

import type { Client } from "../api/client";
import type { Selected } from "../api/types";
import type { Command } from "./commands";
import type { Viewer } from "./plugin";

/** What the bar has: the viewer, the server, the job, and the names given so far. */
export interface Scene {
  readonly client: Client;
  readonly viewer: Viewer | null;
  /** The job whose system selections are evaluated over. */
  readonly job: number | null;
  /**
   * Named selections, as `select pocket, …` made them: the name and the text it stands
   * for. The text and not the atoms, so that a name a person made over one run means the
   * same thing over the next, which is what makes a named selection worth keeping.
   */
  readonly named: Map<string, string>;
}

/** What running a command said, for the line under the bar. */
export interface Said {
  readonly text: string;
  readonly kind: "ok" | "warn" | "error";
}

/** Asks the server which atoms a selection holds, over the atoms the viewer was given. */
export async function atomsOf(scene: Scene, selection: string): Promise<Selected> {
  const text = resolve(scene, selection);
  if (scene.job === null) {
    throw new Error("open a run first: a selection is evaluated over its system");
  }
  return await scene.client.select({
    text,
    job: scene.job,
    structure: null,
    // The viewer holds the atoms the trajectory holds, so the indices must count those.
    atoms: "trajectory",
    frame: null,
    limit: null,
  });
}

/**
 * The text a selection stands for: a name that `select` made is replaced by what it was
 * made from, at most a few times over, so that a name built on a name still ends in the
 * language the server reads.
 */
function resolve(scene: Scene, selection: string): string {
  let text = selection.trim();
  for (let round = 0; round < 8; round += 1) {
    const stored = scene.named.get(text);
    if (stored === undefined || stored === text) return text;
    text = stored;
  }
  return text;
}

/** Runs one command, and says what happened in one line. */
export async function runCommand(scene: Scene, command: Command): Promise<Said> {
  const viewer = scene.viewer;
  if (!viewer) return { text: "the viewer is not ready yet", kind: "warn" };

  switch (command.verb) {
    case "reset":
      viewer.resetCamera();
      return { text: "view reset", kind: "ok" };

    case "zoom":
      viewer.resetCamera();
      return { text: "view reset", kind: "ok" };

    case "select": {
      const answer = await atomsOf(scene, command.selection);
      if (!answer.ok) return { text: answer.error ?? "that is not a selection", kind: "error" };
      scene.named.set(command.name, resolve(scene, command.selection));
      await viewer.showSelection(command.name, answer.indices, "sticks");
      return said(answer, `${command.name}: ${answer.count} atoms`);
    }

    case "hide": {
      await viewer.hideAll();
      return { text: "everything hidden", kind: "ok" };
    }

    case "show": {
      const name = command.representation === "everything" ? "sticks" : command.representation;
      if (command.selection === null) {
        await viewer.show(name);
        return { text: `${name} shown`, kind: "ok" };
      }
      const answer = await atomsOf(scene, command.selection);
      if (!answer.ok) return { text: answer.error ?? "that is not a selection", kind: "error" };
      if (answer.count === 0) {
        return { text: `${command.selection}: no atom`, kind: "warn" };
      }
      await viewer.showSelection(command.selection, answer.indices, name);
      return said(answer, `${name} over ${answer.count} atoms`);
    }

    case "color": {
      if (command.selection === null) {
        await viewer.colour(command.colouring);
        return { text: `coloured ${command.colouring}`, kind: "ok" };
      }
      const answer = await atomsOf(scene, command.selection);
      if (!answer.ok) return { text: answer.error ?? "that is not a selection", kind: "error" };
      await viewer.showSelection(command.selection, answer.indices, "sticks", command.colouring);
      return said(answer, `${answer.count} atoms coloured ${command.colouring}`);
    }

    default:
      return { text: "that command is not known", kind: "error" };
  }
}

/** The line to show, with the server's warning when it had one. */
function said(answer: Selected, text: string): Said {
  const warning = answer.warnings[0];
  if (warning) return { text: `${text} — ${warning}`, kind: "warn" };
  if (answer.truncated) {
    return { text: `${text} (only the first ${answer.indices.length} are drawn)`, kind: "warn" };
  }
  return { text, kind: "ok" };
}
