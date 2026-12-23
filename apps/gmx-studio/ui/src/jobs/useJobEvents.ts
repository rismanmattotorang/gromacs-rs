// SPDX-License-Identifier: LGPL-2.1-or-later
// Follows one job: its events, and the job record itself.

import { useEffect, useRef, useState } from "react";
import { ApiError } from "../api/client";
import type { Job } from "../api/types";
import { useClient } from "../app/session";
import type { Progress } from "./events";
import { apply, emptyProgress } from "./events";

/** How long to wait before connecting again after the stream failed. */
const RETRY_MS = 2000;
/** At most this often does a stream of events redraw the page. */
const FRAME_MS = 100;

export interface JobFeed {
  job: Job | null;
  progress: Progress;
  error: unknown;
  /** The stream is open. */
  live: boolean;
  reload: () => void;
}

/**
 * Subscribes to a job's events and keeps its record fresh.
 *
 * Redraws are limited to ten a second: a run writes energies far faster than a person
 * can read them, and React does not need to see every one.
 */
export function useJobEvents(id: number | null): JobFeed {
  const client = useClient();
  const [job, setJob] = useState<Job | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [live, setLive] = useState(false);
  const [, redraw] = useState(0);
  const [reloads, setReloads] = useState(0);
  const progress = useRef<Progress>(emptyProgress());

  // `reloads` is not read here: it is how `reload` asks for the stream again.
  // biome-ignore lint/correctness/useExhaustiveDependencies: reloads is the trigger.
  useEffect(() => {
    if (id === null) return;
    progress.current = emptyProgress();
    setError(null);
    let stop = false;
    const abort = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    let pending = false;

    const show = () => {
      if (pending) return;
      pending = true;
      timer = setTimeout(() => {
        pending = false;
        redraw((n) => n + 1);
      }, FRAME_MS);
    };

    const follow = async () => {
      while (!stop) {
        try {
          setJob(await client.job(id));
          setLive(true);
          const after = progress.current.step ?? undefined;
          for await (const event of client.events(id, after, abort.signal)) {
            if (stop) return;
            apply(progress.current, event);
            show();
          }
          setLive(false);
          // The stream ends when the job has ended; the record then has its outputs.
          setJob(await client.job(id));
          return;
        } catch (cause) {
          if (stop) return;
          setLive(false);
          if (cause instanceof ApiError && (cause.unauthorised || cause.status === 404)) {
            setError(cause);
            return;
          }
          setError(cause);
          await new Promise((resolve) => setTimeout(resolve, RETRY_MS));
        }
      }
    };

    void follow();
    return () => {
      stop = true;
      abort.abort();
      if (timer) clearTimeout(timer);
    };
  }, [client, id, reloads]);

  return {
    job,
    progress: progress.current,
    error,
    live,
    reload: () => setReloads((n) => n + 1),
  };
}
