// SPDX-License-Identifier: LGPL-2.1-or-later
import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, Client } from "./client";
import type { Event } from "./types";

function body(text: string): ReadableStream<Uint8Array> {
  const bytes = new TextEncoder().encode(text);
  return new ReadableStream({
    start(controller) {
      // In pieces, because a network does not deliver an event at a time.
      for (let at = 0; at < bytes.length; at += 7) controller.enqueue(bytes.slice(at, at + 7));
      controller.close();
    },
  });
}

afterEach(() => vi.unstubAllGlobals());

describe("the client", () => {
  it("sends the token on every request", async () => {
    const fetched = vi.fn(
      async (_input: RequestInfo | URL, _init?: RequestInit) => new Response("[]", { status: 200 }),
    );
    vi.stubGlobal("fetch", fetched);
    await new Client("secret").jobs();
    const init = fetched.mock.calls[0]?.[1] as RequestInit | undefined;
    const headers = new Headers(init?.headers);
    expect(headers.get("Authorization")).toBe("Bearer secret");
  });

  it("raises the server's own words, not the status line", async () => {
    vi.stubGlobal(
      "fetch",
      async () => new Response(JSON.stringify({ error: "there is no job 9" }), { status: 404 }),
    );
    await expect(new Client("t").job(9)).rejects.toThrow("there is no job 9");
  });

  it("says plainly when the token is refused", async () => {
    vi.stubGlobal("fetch", async () => new Response("", { status: 401 }));
    const error = await new Client("t").jobs().catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect((error as ApiError).unauthorised).toBe(true);
  });

  it("turns a failure to reach the server into an error of its own", async () => {
    vi.stubGlobal("fetch", async () => {
      throw new TypeError("connection refused");
    });
    const error = await new Client("t").system().catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect((error as ApiError).status).toBe(0);
  });

  it("reads events that arrive in pieces", async () => {
    const stream = [
      'data: {"type":"state","state":"running"}\n\n',
      ": keep alive\n\n",
      'data: {"type":"log","text":"step 0\\n","again":false}\n\n',
    ].join("");
    vi.stubGlobal("fetch", async () => new Response(body(stream), { status: 200 }));
    const got: Event[] = [];
    for await (const event of new Client("t").events(1)) got.push(event);
    expect(got).toEqual([
      { type: "state", state: "running" },
      { type: "log", text: "step 0\n", again: false },
    ]);
  });

  it("asks a server to prove it knows the token before sending it", async () => {
    const fetched = vi.fn(
      async (_input: RequestInfo | URL, _init?: RequestInit) =>
        new Response("a".repeat(64), { status: 200 }),
    );
    vi.stubGlobal("fetch", fetched);
    await expect(new Client("secret").knowsToken()).resolves.toBe(true);
    const init = fetched.mock.calls[0]?.[1] as RequestInit | undefined;
    expect(init).toBeUndefined();
    expect(String(fetched.mock.calls[0]?.[0])).toContain("/v1/hello/");
  });

  it("does not believe an answer that is not a proof", async () => {
    vi.stubGlobal("fetch", async () => new Response("no", { status: 200 }));
    await expect(new Client("secret").knowsToken()).resolves.toBe(false);
  });

  it("asks for frames in the range it was given", async () => {
    const fetched = vi.fn(
      async (_input: RequestInfo | URL, _init?: RequestInit) =>
        new Response(new Uint8Array(0), { status: 200 }),
    );
    vi.stubGlobal("fetch", fetched);
    const frames = new Client("t").frames(3, { from: 10, to: 20, stride: 2 });
    await frames.next();
    expect(String(fetched.mock.calls[0]?.[0])).toContain("from=10&to=20&stride=2");
  });
});
