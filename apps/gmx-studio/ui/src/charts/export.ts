// SPDX-License-Identifier: LGPL-2.1-or-later
// Taking a result out of Studio: the numbers as CSV, and the chart as SVG or PNG.
//
// An analysis a person cannot take with them is a dead end, so every chart offers the
// numbers themselves, not only the picture. The notes of the analysis travel in the CSV
// too, as comment lines, because what a number does not mean belongs beside it.

import type { AnalysisAnswer, AnalysisSeries } from "../api/types";

/** Puts a field in quotes when it holds a comma, a quote or a line break. */
export function field(text: string): string {
  if (!/[",\n\r]/.test(text)) return text;
  return `"${text.replace(/"/g, '""')}"`;
}

/**
 * The answer as CSV: the notes as comment lines, then one table when every series shares
 * its x values, and otherwise one block after another.
 */
export function toCsv(answer: AnalysisAnswer): string {
  const lines: string[] = [];
  lines.push(`# ${answer.title}`);
  for (const note of answer.notes) lines.push(`# ${note}`);
  for (const warning of answer.warnings) lines.push(`# warning: ${warning}`);
  lines.push(`# ${answer.frames} frames, ${answer.atoms} atoms`);
  const x = `${answer.x_name}${answer.x_unit ? ` (${answer.x_unit})` : ""}`;
  const [first, ...rest] = answer.series;
  if (!first) return `${lines.join("\n")}\n`;
  const shared =
    rest.length > 0 &&
    rest.every(
      (s) =>
        s.points.length === first.points.length &&
        s.points.every((p, i) => p[0] === first.points[i]?.[0]),
    );
  if (rest.length === 0 || shared) {
    lines.push([x, ...answer.series.map((s) => header(s))].map(field).join(","));
    first.points.forEach((point, i) => {
      const row = [String(point[0])];
      for (const s of answer.series) row.push(String(s.points[i]?.[1] ?? ""));
      lines.push(row.join(","));
    });
    return `${lines.join("\n")}\n`;
  }
  for (const s of answer.series) {
    lines.push("");
    lines.push([x, header(s)].map(field).join(","));
    for (const point of s.points) lines.push(`${point[0]},${point[1]}`);
  }
  return `${lines.join("\n")}\n`;
}

function header(series: AnalysisSeries): string {
  return series.unit ? `${series.name} (${series.unit})` : series.name;
}

/** A name for the file this answer goes into, with no character a file system minds. */
export function fileName(answer: AnalysisAnswer, extension: string): string {
  const stem = `${answer.id}-${answer.title}`
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 60);
  return `${stem || "analysis"}.${extension}`;
}

/** Offers `text` to the person as a file. Does nothing where there is no document. */
export function download(name: string, text: string, type: string): void {
  if (typeof document === "undefined" || typeof URL.createObjectURL !== "function") return;
  const url = URL.createObjectURL(new Blob([text], { type }));
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}

/**
 * The SVG of a chart, with the colours it is drawn in written into it, so that the file
 * looks the same outside the page where the stylesheet's variables do not reach.
 */
export function svgOf(node: Element | null): string | null {
  const svg = node?.querySelector("svg");
  if (!svg) return null;
  const copy = svg.cloneNode(true) as SVGElement;
  copy.setAttribute("xmlns", "http://www.w3.org/2000/svg");
  const surface = typeof window === "undefined" ? "#ffffff" : panel();
  copy.setAttribute("style", `background:${surface}`);
  return new XMLSerializer().serializeToString(copy);
}

function panel(): string {
  const value = getComputedStyle(document.documentElement).getPropertyValue("--panel").trim();
  return value || "#ffffff";
}

/**
 * Draws the SVG into a canvas and offers it as a PNG. Fails quietly where the browser
 * will not take the picture, which is what a test environment does.
 */
export async function downloadPng(text: string, name: string, scale = 2): Promise<boolean> {
  if (typeof document === "undefined" || typeof Image === "undefined") return false;
  const url = URL.createObjectURL(new Blob([text], { type: "image/svg+xml" }));
  try {
    const picture = await load(url);
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.round((picture.width || 800) * scale));
    canvas.height = Math.max(1, Math.round((picture.height || 400) * scale));
    const brush = canvas.getContext("2d");
    if (!brush) return false;
    brush.drawImage(picture, 0, 0, canvas.width, canvas.height);
    const data = canvas.toDataURL("image/png");
    const link = document.createElement("a");
    link.href = data;
    link.download = name;
    document.body.appendChild(link);
    link.click();
    link.remove();
    return true;
  } catch {
    return false;
  } finally {
    URL.revokeObjectURL(url);
  }
}

function load(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const picture = new Image();
    picture.onload = () => resolve(picture);
    picture.onerror = () => reject(new Error("the picture could not be drawn"));
    picture.src = url;
  });
}
