// SPDX-License-Identifier: LGPL-2.1-or-later
// The command bar's language: PyMOL's commands, parsed into typed commands.
//
// Only the commands that draw are here. Anything that chooses atoms is written in the
// selection language and is answered by the server (`/v1/select`), so the command bar
// and `gmx selection` agree by construction; this file is the verb in front of it.

/** A command the viewer can run. */
export type Command =
  | { readonly verb: "select"; readonly name: string; readonly selection: string }
  | {
      readonly verb: "show" | "hide";
      readonly representation: string;
      readonly selection: string | null;
    }
  | { readonly verb: "color"; readonly colouring: string; readonly selection: string | null }
  | { readonly verb: "reset" }
  | { readonly verb: "zoom"; readonly selection: string | null };

/** What a command could not be read as, and where. */
export interface CommandError {
  readonly message: string;
  /** Where in the line the trouble is, in characters. */
  readonly start: number;
  readonly end: number;
}

/** A parsed command, or the reason it could not be parsed. */
export type Parsed = { ok: true; command: Command } | { ok: false; error: CommandError };

const VERBS = ["select", "show", "hide", "color", "colour", "reset", "zoom", "orient"] as const;

/** Every verb the bar takes, for completion. */
export const verbs: readonly string[] = VERBS;

/**
 * Reads one line of the command bar.
 *
 * `show cartoon, polymer` — representation first, then the selection, as PyMOL writes
 * it. `select pocket, byres (resn LIG around 0.5)` — a name, then the selection. A line
 * that is only a selection is taken as `select sele, <that>`, because that is what a
 * person typing a selection into a bar means.
 */
export function parseCommand(line: string): Parsed {
  const text = line.trim();
  if (text === "") {
    return { ok: false, error: { message: "write a command or a selection", start: 0, end: 0 } };
  }
  const space = text.search(/\s/);
  const head = (space === -1 ? text : text.slice(0, space)).toLowerCase();
  const rest = space === -1 ? "" : text.slice(space + 1).trim();
  const at = (fragment: string): { start: number; end: number } => {
    const start = line.indexOf(fragment);
    return start === -1 ? { start: 0, end: line.length } : { start, end: start + fragment.length };
  };

  if (!VERBS.includes(head as (typeof VERBS)[number])) {
    // Not a verb: the whole line is a selection.
    return { ok: true, command: { verb: "select", name: "sele", selection: text } };
  }

  switch (head) {
    case "reset":
      return { ok: true, command: { verb: "reset" } };
    case "orient":
    case "zoom":
      return { ok: true, command: { verb: "zoom", selection: rest === "" ? null : rest } };
    case "select": {
      const comma = rest.indexOf(",");
      if (comma === -1) {
        if (rest === "") {
          return {
            ok: false,
            error: { message: "`select` needs a selection", ...at(head) },
          };
        }
        return { ok: true, command: { verb: "select", name: "sele", selection: rest } };
      }
      const name = rest.slice(0, comma).trim();
      const selection = rest.slice(comma + 1).trim();
      if (selection === "") {
        return {
          ok: false,
          error: { message: "`select` needs a selection after the name", ...at(name) },
        };
      }
      return { ok: true, command: { verb: "select", name: name || "sele", selection } };
    }
    case "color":
    case "colour": {
      const comma = rest.indexOf(",");
      const colouring = (comma === -1 ? rest : rest.slice(0, comma)).trim();
      const selection = comma === -1 ? null : rest.slice(comma + 1).trim() || null;
      if (colouring === "") {
        return { ok: false, error: { message: "`color` needs a colouring", ...at(head) } };
      }
      return { ok: true, command: { verb: "color", colouring, selection } };
    }
    default: {
      // show and hide.
      const comma = rest.indexOf(",");
      const representation = (comma === -1 ? rest : rest.slice(0, comma)).trim() || "everything";
      const selection = comma === -1 ? null : rest.slice(comma + 1).trim() || null;
      return {
        ok: true,
        command: {
          verb: head === "show" ? "show" : "hide",
          representation: representation.toLowerCase(),
          selection,
        },
      };
    }
  }
}

/**
 * The selection a command works on, when it has one. The command bar asks the server
 * about this text before it draws anything.
 */
export function selectionOf(command: Command): string | null {
  switch (command.verb) {
    case "select":
      return command.selection;
    case "show":
    case "hide":
    case "color":
    case "zoom":
      return command.selection;
    default:
      return null;
  }
}
