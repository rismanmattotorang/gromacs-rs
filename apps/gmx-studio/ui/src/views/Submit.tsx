// SPDX-License-Identifier: LGPL-2.1-or-later
// Starting a run: a file goes to the store, and the job names it by hash.

import { useState } from "react";
import { useI18n } from "../app/i18n";
import { href } from "../app/router";
import { useSession } from "../app/session";
import { bytes, Notice, Panel, Spinner, said } from "../components/ui";

export function Submit() {
  const { t } = useI18n();
  const { client } = useSession();
  const [file, setFile] = useState<File | null>(null);
  const [name, setName] = useState("");
  const [threads, setThreads] = useState("");
  const [steps, setSteps] = useState("");
  const [over, setOver] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);

  const take = (chosen: File | null) => {
    setFile(chosen);
    if (chosen && name.trim() === "") setName(chosen.name.replace(/\.tpr$/i, ""));
  };

  const start = async () => {
    if (!file) return;
    setBusy(true);
    setError(null);
    try {
      const artefact = await client.upload(file);
      const job = await client.submit({
        name: name.trim() || file.name,
        tpr: artefact.hash,
        threads: threads === "" ? null : Number(threads),
        nsteps: steps === "" ? null : Number(steps),
      });
      window.location.hash = href({ view: "job", id: job.id });
    } catch (cause) {
      setError(cause);
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      <h1>{t("submit.title")}</h1>
      <Panel>
        {error ? <Notice kind="error">{said(error)}</Notice> : null}
        <label className="field">
          <span>{t("submit.file")}</span>
          {/* biome-ignore lint/a11y/noStaticElementInteractions: the input inside keeps it reachable */}
          <div
            className={over ? "dropzone over" : "dropzone"}
            onDragOver={(e) => {
              e.preventDefault();
              setOver(true);
            }}
            onDragLeave={() => setOver(false)}
            onDrop={(e) => {
              e.preventDefault();
              setOver(false);
              take(e.dataTransfer.files[0] ?? null);
            }}
          >
            <p style={{ marginTop: 0 }}>{t("submit.drop")}</p>
            <input type="file" accept=".tpr" onChange={(e) => take(e.target.files?.[0] ?? null)} />
            {file && (
              <p className="mono" style={{ marginBottom: 0 }}>
                {file.name} · {bytes(file.size)}
              </p>
            )}
          </div>
        </label>

        <label className="field">
          <span>{t("submit.name")}</span>
          <input value={name} onChange={(e) => setName(e.target.value)} />
        </label>

        <div className="grid two">
          <label className="field">
            <span>{t("submit.threads")}</span>
            <input
              type="number"
              min={1}
              placeholder={t("submit.threads.all")}
              value={threads}
              onChange={(e) => setThreads(e.target.value)}
            />
          </label>
          <label className="field">
            <span>{t("submit.steps")}</span>
            <input
              type="number"
              min={0}
              placeholder={t("submit.steps.file")}
              value={steps}
              onChange={(e) => setSteps(e.target.value)}
            />
          </label>
        </div>

        <button
          type="button"
          className="primary"
          onClick={() => void start()}
          disabled={!file || busy}
        >
          {busy ? (
            <>
              <Spinner /> {t("submit.uploading")}
            </>
          ) : (
            t("submit.start")
          )}
        </button>
      </Panel>
      <p className="notice" style={{ marginTop: 16 }}>
        {t("judgement.note")}
      </p>
    </>
  );
}
