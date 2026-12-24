// SPDX-License-Identifier: LGPL-2.1-or-later
// The viewer page: a structure, its trajectory, and the controls over both.

import { useCallback, useEffect, useRef, useState } from "react";
import type { Client } from "../api/client";
import type { Frame } from "../api/frames";
import { useI18n } from "../app/i18n";
import { href } from "../app/router";
import { useSession } from "../app/session";
import { Notice, Panel, Spinner, said } from "../components/ui";
import { parseCommand } from "../viewer/commands";
import { Viewer as MolViewer } from "../viewer/plugin";
import { presets, representations } from "../viewer/representations";
import { runCommand } from "../viewer/run";
import { CommandBar } from "./CommandBar";
import { useJobs } from "./Jobs";

/** Frames kept in memory. Beyond this the oldest are dropped, so that a long run does
 *  not grow without bound; the person can ask for a range again. */
const MAX_FRAMES = 500;

export function Viewer({ job }: { job: number | null }) {
  const { t } = useI18n();
  const { client } = useSession();
  const { jobs } = useJobs();
  const host = useRef<HTMLDivElement>(null);
  const viewer = useRef<MolViewer | null>(null);
  const [ready, setReady] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [loading, setLoading] = useState(false);
  const [frames, setFrames] = useState<Frame[]>([]);
  const [index, setIndex] = useState(0);
  const [playing, setPlaying] = useState(false);

  // One plugin for the life of the page.
  useEffect(() => {
    const node = host.current;
    if (!node) return;
    const one = new MolViewer();
    viewer.current = one;
    // A handle for debugging and for end-to-end tests, as Mol*'s own viewer exposes one.
    // It gives no access that the page does not already have.
    (window as unknown as { __gmxViewer?: MolViewer }).__gmxViewer = one;
    let live = true;
    void one
      .mount(node)
      .then(() => live && setReady(true))
      .catch(setError);
    return () => {
      live = false;
      one.dispose();
      viewer.current = null;
    };
  }, []);

  // The chosen job's structure, then its frames.
  useEffect(() => {
    if (!ready || job === null) return;
    const one = viewer.current;
    if (!one) return;
    let live = true;
    const abort = new AbortController();
    setLoading(true);
    setError(null);
    setFrames([]);
    setIndex(0);
    const load = async () => {
      // The atoms of the compressed trajectory, which is what the frames hold; for a run
      // that writes the whole system this is the whole system.
      const text = await client.structure(job, "trajectory");
      if (!live) return;
      await one.loadStructure(text, `run ${job}`);
      setLoading(false);
      const held: Frame[] = [];
      for await (const frame of client.frames(job, {}, abort.signal)) {
        if (!live) return;
        held.push(frame);
        if (held.length > MAX_FRAMES) held.shift();
        // Redrawing on every frame of a long trajectory would spend the whole budget on
        // state updates; a batch of eight is still smooth to scrub.
        if (held.length % 8 === 0) {
          setFrames([...held]);
          await one.setFrames(held, held.length - 1);
        }
      }
      if (!live) return;
      setFrames([...held]);
      if (held.length > 0) await one.setFrames(held, held.length - 1);
      setIndex(Math.max(0, held.length - 1));
    };

    void load().catch((cause) => {
      if (live) {
        setError(cause);
        setLoading(false);
      }
    });
    return () => {
      live = false;
      abort.abort();
    };
  }, [ready, job, client]);

  // Playback.
  useEffect(() => {
    if (!playing || frames.length === 0) return;
    const timer = setInterval(() => {
      setIndex((at) => {
        const next = (at + 1) % frames.length;
        void viewer.current?.showFrame(next);
        return next;
      });
    }, 60);
    return () => clearInterval(timer);
  }, [playing, frames.length]);

  const seek = useCallback((to: number) => {
    setIndex(to);
    void viewer.current?.showFrame(to);
  }, []);

  const runnable = jobs?.filter((one) => one.atoms > 0) ?? [];
  const frame = frames[index];

  return (
    <>
      <div className="page-head">
        <div>
          <h1>{t("nav.viewer")}</h1>
          {job !== null && <a href={href({ view: "job", id: job })}>run {job}</a>}
        </div>
        <div className="row">
          <select
            value={job ?? ""}
            onChange={(e) => {
              const id = Number(e.target.value);
              window.location.hash = href(
                Number.isInteger(id) ? { view: "viewer", job: id } : { view: "viewer" },
              );
            }}
            style={{ width: 240 }}
          >
            <option value="">—</option>
            {runnable.map((one) => (
              <option key={one.id} value={one.id}>
                {one.name}
              </option>
            ))}
          </select>
        </div>
      </div>

      {error ? <Notice kind="error">{said(error)}</Notice> : null}

      <Panel>
        <div className="row" style={{ marginBottom: 10 }}>
          <select
            onChange={(e) => {
              const preset = presets.find((p) => p.name === e.target.value);
              if (preset) void applyPreset(client, viewer.current, job, preset.commands);
            }}
            style={{ width: 200 }}
            aria-label="Preset"
            defaultValue="default"
          >
            {presets.map((preset) => (
              <option key={preset.name} value={preset.name}>
                {preset.label}
              </option>
            ))}
          </select>
          {representations.slice(0, 6).map((one) => (
            <button
              key={one.name}
              type="button"
              onClick={() => void viewer.current?.show(one.name)}
            >
              {one.label}
            </button>
          ))}
          <button type="button" onClick={() => void viewer.current?.hideAll()}>
            Hide all
          </button>
          <button type="button" onClick={() => viewer.current?.resetCamera()}>
            Reset view
          </button>
        </div>

        <div
          ref={host}
          style={{
            position: "relative",
            height: "60vh",
            minHeight: 360,
            borderRadius: 8,
            overflow: "hidden",
            border: "1px solid var(--line)",
          }}
        />

        <CommandBar viewer={ready ? viewer.current : null} job={job} />

        <div className="row" style={{ marginTop: 10 }}>
          <button
            type="button"
            onClick={() => setPlaying((on) => !on)}
            disabled={frames.length < 2}
          >
            {playing ? "Pause" : "Play"}
          </button>
          <input
            type="range"
            min={0}
            max={Math.max(0, frames.length - 1)}
            value={index}
            onChange={(e) => seek(Number(e.target.value))}
            style={{ flex: 1 }}
            aria-label="Frame"
          />
          <span className="mono" style={{ minWidth: 180, textAlign: "right" }}>
            {frames.length === 0
              ? loading
                ? t("loading")
                : "no frames"
              : `frame ${index + 1}/${frames.length} · ${frame ? `${frame.time.toFixed(1)} ps` : ""}`}
          </span>
          {loading && <Spinner />}
        </div>
      </Panel>
    </>
  );
}

/**
 * Runs a preset's commands. They go through the same parser and the same selections as
 * the command bar, so a preset can do nothing a person could not type, and nothing a
 * person types is a second code path.
 */
async function applyPreset(
  client: Client,
  viewer: MolViewer | null,
  job: number | null,
  commands: string[],
): Promise<void> {
  if (!viewer) return;
  const scene = { client, viewer, job, named: new Map<string, string>() };
  for (const line of commands) {
    const parsed = parseCommand(line);
    if (!parsed.ok) continue;
    try {
      await runCommand(scene, parsed.command);
    } catch (cause) {
      console.error(`the preset command '${line}' failed`, cause);
    }
  }
}
