// SPDX-License-Identifier: LGPL-2.1-or-later
import { describe, expect, it } from "vitest";
import type { Scene } from "./scenes";
import { addScene, MOST, parseScenes, removeScene, scenesOf, toJson } from "./scenes";

function scene(name: string, over: Partial<Scene> = {}): Scene {
  return {
    name,
    job: 3,
    commands: ["show cartoon, polymer"],
    camera: { position: { x: 1, y: 2, z: 3 } },
    saved: 1,
    ...over,
  };
}

describe("scenes", () => {
  it("keeps the commands that made the view, so a person can read and change them", () => {
    const text = toJson([scene("pocket")]);
    expect(text).toContain("show cartoon, polymer");
    expect(parseScenes(text)[0]?.commands).toEqual(["show cartoon, polymer"]);
  });

  it("reads nothing out of text that is not scenes, instead of failing", () => {
    expect(parseScenes("not json")).toEqual([]);
    expect(parseScenes("{}")).toEqual([]);
    expect(parseScenes(null)).toEqual([]);
  });

  it("leaves out an entry that is not a scene", () => {
    const mixed = JSON.stringify([scene("good"), { name: "", commands: 3 }, 7]);
    expect(parseScenes(mixed).map((one) => one.name)).toEqual(["good"]);
  });

  it("a scene saved again under the same name replaces the first", () => {
    const all = addScene(
      addScene([], scene("view")),
      scene("view", { commands: ["colour element"] }),
    );
    expect(all).toHaveLength(1);
    expect(all[0]?.commands).toEqual(["colour element"]);
  });

  it("keeps the newest first and no more than it should", () => {
    let all: Scene[] = [];
    for (let i = 0; i < MOST + 10; i++) all = addScene(all, scene(`view ${i}`));
    expect(all).toHaveLength(MOST);
    expect(all[0]?.name).toBe(`view ${MOST + 9}`);
  });

  it("forgets one by name", () => {
    const all = addScene(addScene([], scene("a")), scene("b"));
    expect(removeScene(all, "a").map((one) => one.name)).toEqual(["b"]);
  });

  it("shows the scenes of this run, and those that belong to no run", () => {
    const all = [scene("here"), scene("elsewhere", { job: 9 }), scene("anywhere", { job: null })];
    expect(scenesOf(all, 3).map((one) => one.name)).toEqual(["here", "anywhere"]);
  });

  it("carries the camera as plain data", () => {
    const back = parseScenes(toJson([scene("pocket")]))[0];
    expect(back?.camera).toEqual({ position: { x: 1, y: 2, z: 3 } });
  });

  it("a scene with no camera is still a scene", () => {
    const back = parseScenes(toJson([scene("pocket", { camera: null })]))[0];
    expect(back?.camera).toBeNull();
    expect(back?.commands).toHaveLength(1);
  });
});
