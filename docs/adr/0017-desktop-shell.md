# ADR 0017 — The desktop shell: Tauri 2, and what it is allowed to do

Status: accepted (phase G6)
Date: 2026-12-23
Supersedes: nothing. Extends ADR 0014 (the Studio front end).

## Context

Studio runs in a browser against a `gmx-control` the person started themselves. That is
enough for a server in a laboratory, and too much ceremony for a person on their own
machine: they must start a program on a command line, find a token in a file, and paste
it into a page. The plan (`docs/gui-plan.md`, G6) calls for a desktop application that
starts the server itself.

The engine's workspace must not grow a dependency on a system web view. A build of
`gmx mdrun` on a cluster has no reason to need GTK, WebKit or a window.

## Decision

**The shell is a Tauri 2 application in a workspace of its own**, at
`apps/gmx-studio/src-tauri`, with its own `Cargo.lock`. `cargo build --workspace` in the
engine's workspace neither builds it nor needs its dependencies. `cargo xtask ui tauri`
checks, lints and tests it, and says plainly that it skipped it on a machine with no
`webkit2gtk-4.1` rather than passing silently.

New dependencies, all of them in that workspace alone:

| Crate | Version | Why |
|---|---|---|
| `tauri` | 2.9 | The window and the bridge between it and Rust. |
| `tauri-build` | 2.5 | Generates the context from `tauri.conf.json` at build time. |
| `tauri-plugin-dialog` | 2.4 | The person's own file dialog, which a web page cannot open. |
| `tauri-plugin-notification` | 2.3 | "Your run has finished" in the place they already look. |
| `@tauri-apps/api` (npm) | 2.13.0 | The page's side of the bridge; it is the published interface to the same commands, and writing to `window.__TAURI_INTERNALS__` by hand would be the same thing without the guarantee. |

Why Tauri and not Electron: the shell is a few hundred lines of Rust around a web view
the system already has, which is a 10 MB application rather than a 200 MB one, and it
keeps one language for everything below the page. The cost is that the web view differs
between platforms — WebKit on macOS and Linux, WebView2 on Windows — which the viewer
already has to live with in a browser.

**What the shell may do is listed, not assumed.** `capabilities/default.json` gives the
window exactly: the core commands, opening a file dialog, and showing a notification. It
has no shell, no file system and no HTTP permission: everything else goes through the
control plane, over the loopback address, with the token.

**The process work is not in the shell.** `gmx_control::supervisor` starts a server,
watches whether it is alive, keeps the last 500 lines it wrote, and stops it. It is in
`gmx-control` because that is where knowledge of the store's lock and token lives, and
because there it is tested — the shell's workspace cannot be built on a machine without a
web view, so logic kept there would be logic nobody runs.

**Handover of the token.** The shell starts the server, reads the token from the store,
and the page asks for it over the bridge (`start_server`). It is never written into the
address, into a file the page can read, or into `localStorage` — the same rule as ADR
0014, by a different route.

**Stopping the shell does not stop the science.** Closing the window stops the server;
the runs it started go on and the next server over the same store finds them. A second
shell on a store that is already in use says so instead of starting a server that would
refuse the lock.

**The window shows the server's own page.** The shell does not talk to the control plane
from a page of its own: it starts the server and then opens
`http://127.0.0.1:PORT/#token=…`, which is the same page a browser gets, served by the
same program. That was not the first design — the first one fetched the API from the
page built into the shell, and the web view refused the cross-origin request before it
reached the network. Rather than widen the server for one window (an allowance for
`tauri://localhost`, which was written and then removed), the shell removes the origin
boundary altogether. What it keeps built in is a page that appears only when no server
could be started, and that offers to start one.

**The application carries the programs it runs.** `gmx-control` and `gmx` are installed
beside the shell's executable; the shell looks for `gmx-control` there, and the server
looks for `gmx` beside itself. A bundle without them opens a window that says no server
could be started — which is what happened on the first run here, and is why the shell
says what the server said rather than failing silently.

**The mark.** `apps/gmx-studio/ui/public/logo.svg` is the one drawing: the sidebar and
the connect page draw it as a component, and `apps/gmx-studio/src-tauri/icons/` is cut
from it by `apps/gmx-studio/icons.py` — the square PNGs, an `.icns` whose art sits inside
a tenth of the canvas as the macOS dock expects, and an `.ico`. No image editor and no
new dependency: both container formats are a small header around PNGs.

## Consequences

* A machine without `webkit2gtk-4.1` (most cloud containers, including the one this was
  developed in until it was installed) can build and test everything except the shell.
  The gate says so by name.
* Packaging is configured for `deb`, `appimage`, `dmg`, `app`, `msi` and `nsis`. Nothing
  is signed: we have no key, and `tauri.conf.json` says so rather than implying one.
* The updater is not enabled. An application that can replace itself needs a signing key
  and a feed, and until both exist, saying "no updater" is more honest than shipping one
  that cannot be trusted.
* `@tauri-apps/api` is imported by one module, `src/api/desktop.ts`, and `isTauri()`
  there is the only test for which shell the page is in. In a browser that module costs
  one small import and answers `false`.
