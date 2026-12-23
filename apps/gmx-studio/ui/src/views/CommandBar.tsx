// SPDX-License-Identifier: LGPL-2.1-or-later
// The command bar of the viewer: PyMOL's commands over our selection language.

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { Word } from "../api/types";
import { useSession } from "../app/session";
import { download } from "../charts/export";
import { parseCommand, selectionOf, verbs } from "../viewer/commands";
import type { Viewer } from "../viewer/plugin";
import { atomsOf, runCommand, type Said, type Scene } from "../viewer/run";
import type { Scene as SavedScene } from "../viewer/scenes";
import { addScene, readScenes, removeScene, scenesOf, toJson, writeScenes } from "../viewer/scenes";

/** How long the bar waits after a keystroke before it asks the server what it matches. */
const PAUSE = 250;

export function CommandBar({ viewer, job }: { viewer: Viewer | null; job: number | null }) {
  const { client } = useSession();
  const [line, setLine] = useState("");
  const [said, setSaid] = useState<Said | null>(null);
  const [vocabulary, setVocabulary] = useState<Word[]>([]);
  const [history, setHistory] = useState<string[]>([]);
  const [back, setBack] = useState<number | null>(null);
  const named = useRef(readNames());
  const [names, setNames] = useState<string[]>([...named.current.keys()]);
  // What has been run since this structure was loaded: that is what a scene keeps.
  const done = useRef<string[]>([]);
  const [scenes, setScenes] = useState<SavedScene[]>(() => readScenes());
  const [sceneName, setSceneName] = useState("");
  const input = useRef<HTMLInputElement>(null);

  const scene: Scene = useMemo(
    () => ({ client, viewer, job, named: named.current }),
    [client, viewer, job],
  );

  useEffect(() => {
    let live = true;
    void client
      .vocabulary()
      .then((words) => live && setVocabulary(words))
      .catch(() => undefined);
    return () => {
      live = false;
    };
  }, [client]);

  // While the person types, the server says how many atoms the selection holds. It is
  // the same answer the command will use, so what the bar promises is what it draws.
  useEffect(() => {
    const parsed = parseCommand(line);
    if (line.trim() === "") {
      setSaid(null);
      return;
    }
    if (!parsed.ok) {
      setSaid({ text: parsed.error.message, kind: "error" });
      return;
    }
    const selection = selectionOf(parsed.command);
    if (selection === null || job === null) return;
    let live = true;
    const timer = setTimeout(() => {
      void atomsOf(scene, selection)
        .then((answer) => {
          if (!live) return;
          setSaid(
            answer.ok
              ? { text: `${answer.count} of ${answer.total} atoms`, kind: "ok" }
              : { text: answer.error ?? "that is not a selection", kind: "error" },
          );
        })
        .catch((cause: unknown) => {
          if (live) setSaid({ text: String(cause), kind: "error" });
        });
    }, PAUSE);
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [line, job, scene]);

  const run = useCallback(() => {
    const text = line.trim();
    if (text === "") return;
    const parsed = parseCommand(text);
    if (!parsed.ok) {
      setSaid({ text: parsed.error.message, kind: "error" });
      return;
    }
    setHistory((old) => [text, ...old].slice(0, 50));
    setBack(null);
    void runCommand(scene, parsed.command)
      .then((answer) => {
        setSaid(answer);
        if (answer.kind !== "error") done.current = [...done.current, text];
        if (parsed.command.verb === "select") {
          writeNames(named.current);
          setNames([...named.current.keys()]);
        }
      })
      .catch((cause: unknown) => setSaid({ text: String(cause), kind: "error" }));
    setLine("");
  }, [line, scene]);

  const complete = useCallback(() => {
    const word = line.split(/[\s,()]/).pop() ?? "";
    if (word === "") return;
    const all = [...verbs, ...vocabulary.map((w) => w.word)];
    const match = all.find((w) => w.startsWith(word.toLowerCase()) && w !== word);
    if (match) setLine(`${line.slice(0, line.length - word.length)}${match}`);
  }, [line, vocabulary]);

  const onKey = (event: React.KeyboardEvent<HTMLInputElement>) => {
    if (event.key === "Enter") {
      event.preventDefault();
      run();
    } else if (event.key === "Tab") {
      event.preventDefault();
      complete();
    } else if (event.key === "ArrowUp" && history.length > 0) {
      event.preventDefault();
      const at = back === null ? 0 : Math.min(back + 1, history.length - 1);
      setBack(at);
      setLine(history[at] ?? "");
    } else if (event.key === "ArrowDown") {
      event.preventDefault();
      const at = back === null ? null : back - 1;
      setBack(at !== null && at >= 0 ? at : null);
      setLine(at !== null && at >= 0 ? (history[at] ?? "") : "");
    }
  };

  /** Runs a scene's commands again and puts the camera back where it stood. */
  const restore = useCallback(
    async (one: SavedScene) => {
      for (const text of one.commands) {
        const parsed = parseCommand(text);
        if (!parsed.ok) continue;
        await runCommand(scene, parsed.command).catch(() => undefined);
      }
      viewer?.setCamera(one.camera);
      done.current = one.commands;
      setSaid({ text: `scene ${one.name} (${one.commands.length} commands)`, kind: "ok" });
    },
    [scene, viewer],
  );

  const help = useMemo(() => {
    const word =
      line
        .split(/[\s,()]/)
        .pop()
        ?.toLowerCase() ?? "";
    if (word.length < 2) return null;
    return vocabulary.find((w) => w.word.startsWith(word)) ?? null;
  }, [line, vocabulary]);

  return (
    <div style={{ marginTop: 10 }}>
      <div className="row">
        <span className="mono" style={{ color: "var(--ink-soft)" }}>
          &gt;
        </span>
        <input
          ref={input}
          className="mono"
          value={line}
          onChange={(e) => setLine(e.target.value)}
          onKeyDown={onKey}
          placeholder="show cartoon, polymer   ·   select pocket, byres (resn LIG around 0.5)"
          aria-label="Command"
          style={{ flex: 1 }}
          spellCheck={false}
          autoComplete="off"
        />
        <button type="button" onClick={run} disabled={line.trim() === ""}>
          Run
        </button>
      </div>
      <div
        className="mono"
        style={{
          marginTop: 6,
          minHeight: 18,
          fontSize: 12,
          color:
            said?.kind === "error"
              ? "var(--bad)"
              : said?.kind === "warn"
                ? "var(--warn)"
                : "var(--ink-soft)",
        }}
        role="status"
      >
        {said?.text ?? (help ? `${help.word} — ${help.help}` : "")}
      </div>
      {names.length > 0 && (
        <div className="row" style={{ marginTop: 4, flexWrap: "wrap" }}>
          <span style={{ fontSize: 12, color: "var(--ink-soft)" }}>Selections:</span>
          {names.map((name) => (
            <button
              key={name}
              type="button"
              className="chip"
              title={named.current.get(name) ?? ""}
              onClick={() => setLine(`show sticks, ${name}`)}
            >
              {name}
            </button>
          ))}
          <button
            type="button"
            className="chip"
            onClick={() => {
              named.current.clear();
              writeNames(named.current);
              setNames([]);
            }}
          >
            Forget all
          </button>
        </div>
      )}
      <div className="row" style={{ marginTop: 6, flexWrap: "wrap" }}>
        <span style={{ fontSize: 12, color: "var(--ink-soft)" }}>Scenes:</span>
        <input
          value={sceneName}
          onChange={(e) => setSceneName(e.target.value)}
          placeholder="name this view"
          aria-label="Scene name"
          style={{ width: 160 }}
          spellCheck={false}
        />
        <button
          type="button"
          className="chip"
          disabled={sceneName.trim() === ""}
          onClick={() => {
            const saved: SavedScene = {
              name: sceneName.trim(),
              job,
              commands: done.current,
              camera: viewer?.camera() ?? null,
              saved: Date.now(),
            };
            const all = addScene(scenes, saved);
            setScenes(all);
            writeScenes(all);
            setSceneName("");
            setSaid({
              text: `scene ${saved.name} saved (${saved.commands.length} commands)`,
              kind: "ok",
            });
          }}
        >
          Save view
        </button>
        {scenesOf(scenes, job).map((one) => (
          <span key={one.name} className="chip" style={{ gap: 4 }}>
            <button
              type="button"
              className="plain"
              title={one.commands.join(" · ")}
              onClick={() => {
                void restore(one);
              }}
            >
              {one.name}
            </button>
            <button
              type="button"
              className="plain"
              aria-label={`Forget ${one.name}`}
              onClick={() => {
                const all = removeScene(scenes, one.name);
                setScenes(all);
                writeScenes(all);
              }}
            >
              ×
            </button>
          </span>
        ))}
        {scenes.length > 0 && (
          <button
            type="button"
            className="chip"
            onClick={() => download("gromacs-rs-scenes.json", toJson(scenes), "application/json")}
          >
            Export
          </button>
        )}
      </div>
    </div>
  );
}

/** Where named selections are kept between visits. */
const NAMES = "gmx.selections";

/**
 * The names made in earlier sessions. They are kept in this browser, not in the store:
 * a name stands for a line of the selection language and means the same over any run, so
 * it belongs to the person, not to a job's files.
 */
function readNames(): Map<string, string> {
  try {
    const held = window.localStorage.getItem(NAMES);
    if (!held) return new Map();
    const parsed: unknown = JSON.parse(held);
    if (!Array.isArray(parsed)) return new Map();
    const pairs = parsed.filter(
      (pair): pair is [string, string] =>
        Array.isArray(pair) && typeof pair[0] === "string" && typeof pair[1] === "string",
    );
    return new Map(pairs);
  } catch {
    return new Map();
  }
}

function writeNames(named: Map<string, string>): void {
  try {
    window.localStorage.setItem(NAMES, JSON.stringify([...named.entries()]));
  } catch {
    // A browser that refuses storage keeps the names for this visit only.
  }
}
