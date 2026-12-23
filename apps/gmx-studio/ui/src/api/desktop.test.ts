// SPDX-License-Identifier: LGPL-2.1-or-later
import { describe, expect, it } from "vitest";
import { inDesktop, pageOf } from "./desktop";
import { baseUrl } from "./session";

const running = {
  running: true,
  address: "127.0.0.1:8790",
  token: "a".repeat(64),
  store: "/home/me/.gromacs-rs/store",
  log: ["gmx-control listens at http://127.0.0.1:8790"],
  error: null,
};

describe("the desktop shell", () => {
  it("is not there in a browser, and nothing asks it for anything", () => {
    expect(inDesktop()).toBe(false);
  });

  it("sends the window to the page its own server serves", () => {
    expect(pageOf(running)).toBe(`http://127.0.0.1:8790/#token=${"a".repeat(64)}`);
  });

  it("keeps the token after the #, where no browser sends it to a server", () => {
    const page = pageOf(running) ?? "";
    const [before] = page.split("#");
    expect(before).not.toContain("a".repeat(64));
  });

  it("has no page while the server is not running", () => {
    expect(pageOf({ ...running, running: false })).toBeNull();
    expect(pageOf({ ...running, token: null })).toBeNull();
  });

  it("the page always talks to the server that served it", () => {
    expect(baseUrl()).toBe("");
  });
});
