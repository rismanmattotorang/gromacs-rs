// SPDX-License-Identifier: LGPL-2.1-or-later
// Scenes (docs/gui-plan.md, 7-3): a named view of a structure — where the camera stands
// and which commands made what it shows.
//
// A scene is kept as the commands themselves, not as the state of the viewer, for the
// same reason the command bar exists: a person can read it, change it, send it to a
// colleague, and run the same words on the command line. Restoring a scene re-runs those
// commands and then puts the camera back.
//
// Scenes live in the browser, as named selections do. They are not artefacts of a run:
// nothing about them belongs in the provenance of a simulation, and a scene that moved
// the camera is not a result.

/** Where the camera stands; Mol*'s own snapshot, kept as plain data. */
export type Camera = Record<string, unknown>;

/** A named view. */
export interface Scene {
  /** What the person called it. */
  name: string;
  /** The run it was made over, so a scene is not restored onto another run silently. */
  job: number | null;
  /** The commands that made what it shows, in the order they were run. */
  commands: string[];
  /** Where the camera stood, when it could be read. */
  camera: Camera | null;
  /** When it was saved, in milliseconds since 1970. */
  saved: number;
}

/** Where scenes are kept for this browser. */
export const KEY = "gmx.scenes";

/** Most scenes kept, so that one browser cannot fill up with them. */
export const MOST = 50;

function isScene(value: unknown): value is Scene {
  if (typeof value !== "object" || value === null) return false;
  const one = value as Partial<Scene>;
  return (
    typeof one.name === "string" &&
    one.name.length > 0 &&
    Array.isArray(one.commands) &&
    one.commands.every((command) => typeof command === "string")
  );
}

/** The scenes in this text, leaving out anything that is not one. */
export function parseScenes(text: string | null): Scene[] {
  if (!text) return [];
  try {
    const value: unknown = JSON.parse(text);
    if (!Array.isArray(value)) return [];
    return value.filter(isScene).map((one) => ({
      name: one.name,
      job: typeof one.job === "number" ? one.job : null,
      commands: one.commands,
      camera: typeof one.camera === "object" && one.camera !== null ? one.camera : null,
      saved: typeof one.saved === "number" ? one.saved : 0,
    }));
  } catch {
    return [];
  }
}

/** Adds a scene, replacing one of the same name, newest first. */
export function addScene(scenes: Scene[], one: Scene): Scene[] {
  return [one, ...scenes.filter((other) => other.name !== one.name)].slice(0, MOST);
}

/** Without the scene of that name. */
export function removeScene(scenes: Scene[], name: string): Scene[] {
  return scenes.filter((one) => one.name !== name);
}

/** The scenes of this run, and those that belong to no run. */
export function scenesOf(scenes: Scene[], job: number | null): Scene[] {
  return scenes.filter((one) => one.job === null || one.job === job);
}

/** Reads the scenes of this browser. */
export function readScenes(): Scene[] {
  try {
    return parseScenes(window.localStorage.getItem(KEY));
  } catch {
    return [];
  }
}

/** Keeps them. A browser that forbids storage simply keeps none. */
export function writeScenes(scenes: Scene[]): void {
  try {
    window.localStorage.setItem(KEY, JSON.stringify(scenes));
  } catch {
    // Nothing to do: the scenes then last as long as the page does.
  }
}

/** The scenes as a file a person can keep or send. */
export function toJson(scenes: Scene[]): string {
  return `${JSON.stringify(scenes, null, 2)}\n`;
}
