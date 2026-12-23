// SPDX-License-Identifier: LGPL-2.1-or-later
// Where the token comes from, and where it is kept.
//
// Never `localStorage`: that outlives the browser and is readable by anything that gets
// script into the page. The token arrives in the address bar (`gmx-control --open` puts
// it in the fragment, which the browser does not send to any server), is taken out of the
// address bar at once, and is kept in `sessionStorage`, which belongs to the one tab and
// is gone when the tab closes. In the desktop build the shell hands it over instead.

const KEY = "gmx-studio-token";

declare global {
  interface Window {
    /** The desktop shell puts the token here before the page loads. */
    __GMX_TOKEN__?: string;
  }
}

/** Reads a token from the fragment or the query, and removes it from the address bar. */
function fromAddress(): string | null {
  const { hash, search } = window.location;
  const fragment = new URLSearchParams(hash.startsWith("#") ? hash.slice(1) : hash);
  const query = new URLSearchParams(search);
  const token = fragment.get("token") ?? query.get("token");
  if (!token) return null;
  fragment.delete("token");
  query.delete("token");
  const rest = fragment.toString();
  const url = `${window.location.pathname}${query.toString() ? `?${query}` : ""}${
    rest ? `#${rest}` : ""
  }`;
  window.history.replaceState(null, "", url);
  return token;
}

/** The token for this tab, from the shell, the address bar or an earlier load. */
export function readToken(): string | null {
  if (typeof window === "undefined") return null;
  const given = window.__GMX_TOKEN__ ?? fromAddress();
  if (given) {
    rememberToken(given);
    return given;
  }
  try {
    return window.sessionStorage.getItem(KEY);
  } catch {
    // A browser that forbids storage still works, for this tab only.
    return null;
  }
}

/** Keeps the token for this tab, so a reload does not ask for it again. */
export function rememberToken(token: string): void {
  try {
    window.sessionStorage.setItem(KEY, token);
  } catch {
    // Nothing to do: the session simply does not survive a reload.
  }
}

/** Forgets it. */
export function forgetToken(): void {
  try {
    window.sessionStorage.removeItem(KEY);
  } catch {
    // Already gone.
  }
}

/**
 * Where the server is: itself. The page is always served by the server it talks to —
 * in a browser because that is where it came from, in the desktop shell because the
 * shell opens that same page (see `desktop.ts`). So every request is relative, and
 * nothing the page does crosses an origin.
 */
export function baseUrl(): string {
  return "";
}
