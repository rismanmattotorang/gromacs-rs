// SPDX-License-Identifier: LGPL-2.1-or-later
// A look inside the viewer, for when a scene is not what it should be.
import { readFileSync } from "node:fs";
import { chromium } from "playwright";
const [address, tokenFile, job] = process.argv.slice(2);
const token = readFileSync(tokenFile, "utf8").trim();
const browser = await chromium.launch({ channel: "chrome", args: ["--no-sandbox"] });
const page = await browser.newPage({ viewport: { width: 1400, height: 900 } });
page.on("console", (m) => console.log(`[${m.type()}] ${m.text()}`));
page.on("pageerror", (e) => console.log(`[pageerror] ${e}`));
await page.goto(`http://${address}/#token=${token}`);
await page.waitForSelector(".chrome");
await page.goto(`http://${address}/#/viewer/${job}`);
await page.waitForSelector("canvas");
await page.waitForTimeout(9000);
console.log(
  await page.evaluate(() => {
    const v = window.__gmxViewer;
    const plugin = v?.context;
    if (!plugin) return "no plugin";
    const cells = [];
    plugin.state.data.cells.forEach((cell, ref) => {
      cells.push(`${cell.transform.transformer.id} -> ${cell.obj?.type?.name ?? "none"} (${cell.status}) ${cell.errorText ?? ""}`);
    });
    const sphere = plugin.canvas3d?.boundingSphere;
    return [
      ...cells,
      `boundingSphere radius ${sphere?.radius}`,
      `camera ${JSON.stringify(plugin.canvas3d?.camera.state.position)}`,
    ].join("\n");
  }),
);
await browser.close();
