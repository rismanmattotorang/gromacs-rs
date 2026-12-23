// SPDX-License-Identifier: LGPL-2.1-or-later
// The only way the front end reaches gmx-control. Everything the GUI can do is a request
// here, so the TUI, the CLI and the agent can do it too (SPECS §9, G4).

import type { Frame } from "./frames";
import { FrameReader } from "./frames";
import type {
  AnalysisAnswer,
  AnalysisKind,
  Artefact,
  Event,
  Fork,
  FromManifest,
  Job,
  Manifest,
  NewAnalysis,
  NewJob,
  NewPlan,
  NewSelection,
  NewWorkflow,
  ObservedTerm,
  Problem,
  Selected,
  System,
  Word,
  WorkflowDetail,
  WorkflowPack,
  WorkflowPlan,
  WorkflowSummary,
} from "./types";

/** An error the server described, or a network failure. */
export class ApiError extends Error {
  /** HTTP status, or 0 when the request never reached the server. */
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }

  /** The token is missing or wrong. */
  get unauthorised(): boolean {
    return this.status === 401;
  }
}

function isProblem(value: unknown): value is Problem {
  return (
    typeof value === "object" && value !== null && typeof (value as Problem).error === "string"
  );
}

/** Where a range of frames starts, ends and how many are skipped. */
export interface FrameRange {
  from?: number;
  to?: number;
  stride?: number;
}

/** A connection to one `gmx-control`. */
export class Client {
  /** Where the server is; empty when it serves this page itself. */
  readonly base: string;
  private token: string;

  constructor(token: string, base = "") {
    this.token = token;
    this.base = base.replace(/\/$/, "");
  }

  /** The token this client sends; replaced when the person gives another. */
  setToken(token: string): void {
    this.token = token;
  }

  /** The token it has now, so that a session can pick up one given at construction. */
  get currentToken(): string {
    return this.token;
  }

  private url(path: string, query?: Record<string, string | number | undefined>): string {
    const url = `${this.base}/v1${path}`;
    if (!query) return url;
    const search = new URLSearchParams();
    for (const [key, value] of Object.entries(query)) {
      if (value !== undefined) search.set(key, String(value));
    }
    const text = search.toString();
    return text ? `${url}?${text}` : url;
  }

  private headers(extra?: HeadersInit): Headers {
    const headers = new Headers(extra);
    headers.set("Authorization", `Bearer ${this.token}`);
    return headers;
  }

  /** Sends a request and turns a failure into an `ApiError` with the server's words. */
  private async send(
    path: string,
    init: RequestInit = {},
    query?: Record<string, string | number | undefined>,
  ): Promise<Response> {
    let response: Response;
    try {
      response = await fetch(this.url(path, query), {
        ...init,
        headers: this.headers(init.headers),
      });
    } catch (cause) {
      throw new ApiError(`cannot reach the server: ${String(cause)}`, 0);
    }
    if (response.ok) return response;
    let message = `${response.status} ${response.statusText}`;
    try {
      const body: unknown = await response.json();
      if (isProblem(body)) message = body.error;
    } catch {
      // A body that is not the server's JSON leaves the status as the message.
    }
    throw new ApiError(message, response.status);
  }

  private async json<T>(
    path: string,
    init?: RequestInit,
    query?: Record<string, string | number | undefined>,
  ): Promise<T> {
    const response = await this.send(path, init, query);
    return (await response.json()) as T;
  }

  /**
   * Asks the server to prove that it knows the token before the token is sent to it,
   * because while the server is down any user of the machine can take its address.
   * This mirrors `Client::know_server` in `gmx-control`.
   */
  async knowsToken(): Promise<boolean> {
    const challenge = Array.from(crypto.getRandomValues(new Uint8Array(32)))
      .map((b) => b.toString(16).padStart(2, "0"))
      .join("");
    let response: Response;
    try {
      response = await fetch(this.url(`/hello/${challenge}`));
    } catch (cause) {
      throw new ApiError(`cannot reach the server: ${String(cause)}`, 0);
    }
    if (!response.ok) return false;
    const proof = (await response.text()).trim();
    return proof.length === 64 && /^[0-9a-f]+$/.test(proof);
  }

  system(): Promise<System> {
    return this.json<System>("/system");
  }

  jobs(): Promise<Job[]> {
    return this.json<Job[]>("/jobs");
  }

  job(id: number): Promise<Job> {
    return this.json<Job>(`/jobs/${id}`);
  }

  submit(job: NewJob): Promise<Job> {
    return this.json<Job>("/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(job),
    });
  }

  cancel(id: number): Promise<Job> {
    return this.json<Job>(`/jobs/${id}`, { method: "DELETE" });
  }

  checkpoint(id: number): Promise<Job> {
    return this.json<Job>(`/jobs/${id}/checkpoint`, { method: "POST" });
  }

  fork(id: number, fork: Fork = { name: null, threads: null, nsteps: null }): Promise<Job> {
    return this.json<Job>(`/jobs/${id}/fork`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(fork),
    });
  }

  /**
   * The starting structure of a run as GRO text, converted by the server.
   *
   * `atoms` chooses the whole system or only the atoms the run writes to its compressed
   * trajectory — a run may write a part of the system, and the viewer needs the part the
   * frames hold or it cannot play them.
   */
  async structure(id: number, atoms: "all" | "trajectory" = "all"): Promise<string> {
    const response = await this.send(`/jobs/${id}/structure`, {}, { atoms });
    return await response.text();
  }

  /** A structure file of the store as GRO text. */
  async structureOf(hash: string): Promise<string> {
    const response = await this.send(`/structures/${hash}`);
    return await response.text();
  }

  /**
   * Evaluates a selection over the system of a job. A selection that cannot be read is
   * not an error here: the answer says so and points at the word, which is what the
   * command bar needs while the person is still typing.
   */
  select(request: NewSelection): Promise<Selected> {
    return this.json<Selected>("/select", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(request),
    });
  }

  /** Every word of the selection language, for completion and for help. */
  vocabulary(): Promise<Word[]> {
    return this.json<Word[]>("/select/vocabulary");
  }

  /** The workflow packs this server was started with. */
  packs(): Promise<WorkflowPack[]> {
    return this.json<WorkflowPack[]>("/packs");
  }

  /**
   * What a pack would do with these answers: the steps in order, and which of them this
   * build can run. Nothing is started.
   */
  plan(request: NewPlan): Promise<WorkflowPlan> {
    return this.json<WorkflowPlan>("/workflows/plan", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(request),
    });
  }

  /**
   * The report of a run: one HTML file that opens anywhere and fetches nothing. It comes
   * back as text so that the page can hand it to the person as a file.
   */
  async report(id: number): Promise<string> {
    const response = await this.send(`/jobs/${id}/report`);
    return response.text();
  }

  /** The energy terms of a run, with what each did: for comparing runs. */
  observables(id: number): Promise<ObservedTerm[]> {
    return this.json<ObservedTerm[]>(`/jobs/${id}/observables`);
  }

  /** The manifest of a run: what it was run with, what came out, what was not checked. */
  manifest(id: number): Promise<Manifest> {
    return this.json<Manifest>(`/jobs/${id}/manifest`);
  }

  /** Runs again exactly what a manifest describes. */
  resubmit(from: FromManifest): Promise<Job> {
    return this.json<Job>("/jobs", { method: "POST", body: JSON.stringify(from) });
  }

  /** Starts a workflow from a pack, the answers, and a file for each step to be run. */
  startWorkflow(request: NewWorkflow): Promise<WorkflowDetail> {
    return this.json<WorkflowDetail>("/workflows", {
      method: "POST",
      body: JSON.stringify(request),
    });
  }

  /** Every workflow, the newest first. */
  workflows(): Promise<WorkflowSummary[]> {
    return this.json<WorkflowSummary[]>("/workflows");
  }

  /** One workflow with its steps, as they stand now. */
  workflow(id: number): Promise<WorkflowDetail> {
    return this.json<WorkflowDetail>(`/workflows/${id}`);
  }

  /** What this build can measure over a trajectory. */
  analysisKinds(): Promise<AnalysisKind[]> {
    return this.json<AnalysisKind[]>("/analyses");
  }

  /**
   * Measures something over the frames of a job. The server reads the frames from disk
   * each time, so the same request over a longer run gives a longer answer.
   */
  analyse(request: NewAnalysis): Promise<AnalysisAnswer> {
    return this.json<AnalysisAnswer>("/analyses", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(request),
    });
  }

  /** Sends a file and gets its hash. The client never sends a path. */
  upload(bytes: Blob): Promise<Artefact> {
    return this.json<Artefact>("/artefacts", { method: "POST", body: bytes });
  }

  async download(hash: string): Promise<Blob> {
    const response = await this.send(`/artefacts/${hash}`);
    return await response.blob();
  }

  /** The address of a file, for a link the person can follow. */
  artefactUrl(hash: string): string {
    return this.url(`/artefacts/${hash}`);
  }

  /**
   * The events of a job, oldest first, until the job ends or `signal` is aborted.
   * `after` asks for energies of later steps only, so a reconnection does not repeat.
   */
  async *events(id: number, after?: number, signal?: AbortSignal): AsyncGenerator<Event> {
    const response = await this.send(
      `/jobs/${id}/events`,
      { headers: { Accept: "text/event-stream" }, signal },
      { after },
    );
    const body = response.body;
    if (!body) throw new ApiError("the server sent no events", 0);
    const reader = body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "";
    try {
      for (;;) {
        const { done, value } = await reader.read();
        if (done) return;
        buffer += value;
        // An event ends with a blank line; a line that is not `data:` is a comment or
        // the keep-alive, which we ignore.
        let split = buffer.indexOf("\n\n");
        while (split >= 0) {
          const block = buffer.slice(0, split);
          buffer = buffer.slice(split + 2);
          const data = block
            .split("\n")
            .filter((line) => line.startsWith("data:"))
            .map((line) => line.slice(5).trimStart())
            .join("\n");
          if (data) yield JSON.parse(data) as Event;
          split = buffer.indexOf("\n\n");
        }
      }
    } finally {
      reader.releaseLock();
      await body.cancel().catch(() => undefined);
    }
  }

  /** The frames of a job's compressed trajectory, as they arrive. */
  async *frames(id: number, range: FrameRange = {}, signal?: AbortSignal): AsyncGenerator<Frame> {
    const response = await this.send(`/jobs/${id}/frames`, { signal }, { ...range });
    const body = response.body;
    if (!body) throw new ApiError("the server sent no frames", 0);
    const reader = body.getReader();
    const frames = new FrameReader();
    try {
      for (;;) {
        const { done, value } = await reader.read();
        if (done) {
          if (frames.pending > 0) {
            throw new ApiError("the trajectory ended in the middle of a frame", 0);
          }
          return;
        }
        for (const frame of frames.push(value)) yield frame;
      }
    } finally {
      reader.releaseLock();
      await body.cancel().catch(() => undefined);
    }
  }
}
