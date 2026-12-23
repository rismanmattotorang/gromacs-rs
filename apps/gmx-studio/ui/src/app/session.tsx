// SPDX-License-Identifier: LGPL-2.1-or-later
// The connection to gmx-control, shared by every view.

import type { ReactNode } from "react";
import { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";
import { ApiError, Client } from "../api/client";
import { baseUrl, forgetToken, readToken, rememberToken } from "../api/session";
import type { System } from "../api/types";

/** Where the connection stands. */
export type Connection =
  | { kind: "connecting" }
  /** No token yet, or the one we had was refused. */
  | { kind: "unauthorised"; reason?: string }
  | { kind: "unreachable"; reason: string }
  | { kind: "connected"; system: System };

interface Session {
  client: Client;
  connection: Connection;
  /** Tries a token; keeps it only if the server accepts it. */
  connect: (token: string) => Promise<void>;
  /** Forgets the token and goes back to asking for one. */
  disconnect: () => void;
  /** Asks the server again, as after a server restart. */
  refresh: () => Promise<void>;
}

const Context = createContext<Session | null>(null);

export function SessionProvider({
  children,
  client: given,
}: {
  children: ReactNode;
  client?: Client;
}) {
  const client = useMemo(() => given ?? new Client(readToken() ?? "", baseUrl()), [given]);
  const [connection, setConnection] = useState<Connection>({ kind: "connecting" });

  const check = useCallback(
    async (token: string | null): Promise<Connection> => {
      if (!token) return { kind: "unauthorised" };
      try {
        // Never send the token to a program that cannot prove it knows it.
        if (!(await client.knowsToken())) {
          return { kind: "unreachable", reason: "connect.unknown" };
        }
        client.setToken(token);
        const system = await client.system();
        return { kind: "connected", system };
      } catch (error) {
        if (error instanceof ApiError && error.unauthorised) {
          return { kind: "unauthorised", reason: "connect.refused" };
        }
        return {
          kind: "unreachable",
          reason: error instanceof Error ? error.message : String(error),
        };
      }
    },
    [client],
  );

  // The client's own token is read at startup; a later change goes through `connect`.
  useEffect(() => {
    let live = true;
    // A token given to the client (the desktop shell, or a test) counts as one we have.
    void check(readToken() ?? client.currentToken ?? null).then((state) => {
      if (live) setConnection(state);
    });
    return () => {
      live = false;
    };
  }, [check, client.currentToken]);

  const value = useMemo<Session>(
    () => ({
      client,
      connection,
      connect: async (token: string) => {
        setConnection({ kind: "connecting" });
        const state = await check(token);
        if (state.kind === "connected") rememberToken(token);
        setConnection(state);
      },
      disconnect: () => {
        forgetToken();
        client.setToken("");
        setConnection({ kind: "unauthorised" });
      },
      refresh: async () => {
        setConnection(await check(readToken() ?? client.currentToken ?? null));
      },
    }),
    [client, connection, check],
  );

  return <Context.Provider value={value}>{children}</Context.Provider>;
}

export function useSession(): Session {
  const session = useContext(Context);
  if (!session) throw new Error("useSession outside a SessionProvider");
  return session;
}

/** The client, for a view that is only rendered once connected. */
export function useClient(): Client {
  return useSession().client;
}
