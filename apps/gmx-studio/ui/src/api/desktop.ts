// SPDX-License-Identifier: LGPL-2.1-or-later
// The desktop shell, from the page's side (docs/gui-spec.md §3, phase G6).
//
// One bundle, two shells: in a browser the person pastes the token of a server they
// started; in the desktop window the shell starts a server beside itself and hands over
// its address and token. Everything else — every request, every view — is the same code,
// because the desktop must not become a second way of running a simulation.

import { invoke, isTauri } from "@tauri-apps/api/core";

/** What the shell says about the server behind the window. */
export interface ServerStatus {
  running: boolean;
  address: string | null;
  token: string | null;
  store: string | null;
  log: string[];
  error: string | null;
}

/** Whether this page is running inside the desktop shell. */
export function inDesktop(): boolean {
  try {
    return isTauri();
  } catch {
    return false;
  }
}

/** What the shell's server is doing now. */
export function serverStatus(): Promise<ServerStatus> {
  return invoke<ServerStatus>("server_status");
}

/** Starts the shell's own server, or returns the one it already has. */
export function startServer(options: { store?: string; address?: string } = {}) {
  return invoke<ServerStatus>("start_server", options);
}

/** Stops it. Runs it started go on; the next server finds them. */
export function stopServer(): Promise<ServerStatus> {
  return invoke<ServerStatus>("stop_server");
}

/** What the server has said, oldest line first. */
export function serverLog(): Promise<string[]> {
  return invoke<string[]>("server_log");
}

/** Asks the person for a file through their own system's dialog. */
export function chooseFile(extensions: string[] = []): Promise<string | null> {
  return invoke<string | null>("choose_file", { extensions });
}

/** Tells them something through their own system's notifications. */
export function notify(title: string, body: string): Promise<void> {
  return invoke<void>("notify", { title, body });
}

/**
 * The page that server serves, with the token in the fragment — which no browser sends
 * to any server, and which the page takes out of the address bar at once.
 *
 * The window goes to that page rather than talking to the server from the page built
 * into the shell: then the desktop shows the same page the browser does, served by the
 * same program, and nothing it asks for crosses an origin.
 */
export function pageOf(status: ServerStatus): string | null {
  if (!status.running || !status.address || !status.token) return null;
  return `http://${status.address}/#token=${status.token}`;
}
