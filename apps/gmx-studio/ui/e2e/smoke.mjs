// SPDX-License-Identifier: LGPL-2.1-or-later
// A real browser against a real gmx-control. Run with:
//   node e2e/smoke.mjs <address> <token>
import { chromium } from "playwright";

const [address, token] = process.argv.slice(2);
if (!address || !token) {
  console.error("usage: node e2e/smoke.mjs 127.0.0.1:8791 <token>");
  process.exit(2);
}

const failures = [];
const check = (what, ok) => {
  console.log(`${ok ? "ok  " : "FAIL"}  ${what}`);
  if (!ok) failures.push(what);
};

const browser = await chromium.launch({ channel: "chrome", args: ["--no-sandbox"] });
const page = await browser.newPage({ viewport: { width: 1400, height: 900 } });
const problems = [];
page.on("console", (m) => m.type() === "error" && problems.push(m.text()));
page.on("pageerror", (e) => problems.push(String(e)));

await page.goto(`http://${address}/#token=${token}`);
await page.waitForSelector(".chrome", { timeout: 20000 });
check("the shell loads with the token from the address", true);
check(
  "the token is taken out of the address bar",
  !page.url().includes(token),
);
check("the machine is shown", (await page.getByText("Vector width").count()) > 0);

await page.getByRole("link", { name: "Runs", exact: true }).click();
await page.waitForSelector("table");
check("the runs are listed", (await page.locator("tbody tr").count()) > 0);

await page.locator("tbody tr a").first().click();
await page.waitForSelector("h1");
check("a run page opens", (await page.locator(".pill").count()) > 0);
await page.waitForSelector(".chart svg", { timeout: 30000 });
check("the energies are drawn", (await page.locator(".chart svg path").count()) > 0);
check("the log is shown", (await page.locator("pre.log").count()) > 0);

// The viewer of a run that wrote a trajectory: the structure must be drawn and the
// frames must arrive.
const viewerJob = process.env.VIEWER_JOB ?? "";
await page.goto(`http://${address}/#/viewer${viewerJob ? `/${viewerJob}` : ""}`);
await page.waitForSelector("canvas", { timeout: 60000 });
check("Mol* starts and gets a canvas", true);
if (viewerJob) {
  await page.waitForFunction(
    () => !document.body.textContent?.includes("no frames"),
    undefined,
    { timeout: 90000 },
  );
  const drawn = await page.evaluate(() => {
    const canvas = document.querySelector("canvas");
    if (!canvas) return 0;
    // A blank scene is one colour; a drawn structure is not.
    const shot = document.createElement("canvas");
    shot.width = canvas.width;
    shot.height = canvas.height;
    const ctx = shot.getContext("2d");
    if (!ctx) return 0;
    ctx.drawImage(canvas, 0, 0);
    const { data } = ctx.getImageData(0, 0, shot.width, shot.height);
    const seen = new Set();
    for (let i = 0; i < data.length; i += 4 * 97) {
      seen.add(`${data[i]},${data[i + 1]},${data[i + 2]}`);
    }
    return seen.size;
  });
  check(`the structure is drawn (${drawn} distinct colours on the canvas)`, drawn > 3);
  await page.getByRole("button", { name: "Play" }).click();
  await page.waitForTimeout(1500);
  check(
    "the trajectory plays",
    (await page.locator("text=/frame \\d+\\//").count()) > 0,
  );

  // The command bar: a selection is answered by the server as the person types, and the
  // command draws what the count promised.
  await page.getByRole("button", { name: "Pause" }).click();
  const bar = page.getByLabel("Command");
  await bar.fill("protein");
  await page.waitForTimeout(3000);
  const counted = await page.getByRole("status").innerText();
  check(`the bar counts a selection (${counted.trim()})`, /\d+ of \d+ atoms/.test(counted));

  await bar.fill("show spheres, protein");
  await bar.press("Enter");
  await page.waitForTimeout(1500);
  const said = await page.getByRole("status").innerText();
  check(`the bar draws a selection (${said.trim()})`, /spheres over \d+ atoms/.test(said));

  await bar.fill("wibble and name CA");
  await page.waitForTimeout(3000);
  const refused = await page.getByRole("status").innerText();
  check("the bar says what is wrong with a selection", refused.includes("wibble"));
  await bar.fill("");
}

// The workflow packs: the list, a pack's own words, and a plan from the server.
await page.getByRole("link", { name: "Workflows" }).click();
await page.waitForTimeout(1500);
check(
  "the workflow packs are listed",
  (await page.getByText("Film formation by solvent evaporation").count()) > 0,
);
await page.getByText("Film formation by solvent evaporation").first().click();
await page.waitForTimeout(600);
check(
  "a pack says what its result does not mean",
  (await page.getByRole("heading", { name: /does not mean/i }).count()) > 0,
);
await page.getByLabel(/Evaporation rounds/).fill("3");
await page.getByLabel(/The formulation/).fill("a".repeat(64));
await page.getByRole("button", { name: /plan this workflow/i }).click();
await page.waitForTimeout(1500);
const planned = await page.locator("table tbody tr").count();
check(`the plan has its steps (${planned} rows)`, planned >= 8);
check(
  "the plan says which steps this build cannot run",
  (await page.getByText(/This build has no|control plane does not/).count()) > 0,
);

// Starting it: the files for the steps that can be run, and the -maxwarn rule.
check(
  "a planned workflow offers to run the steps this build can run",
  (await page.getByRole("button", { name: /start this workflow/i }).count()) > 0,
);
await page.getByLabel(/warnings allowed/i).fill("2");
await page.waitForTimeout(300);
check(
  "raising -maxwarn asks for a reason before it will start",
  (await page.getByRole("button", { name: /start this workflow/i }).isDisabled()) &&
    (await page.getByText(/written reason/i).count()) > 0,
);
await page.getByLabel(/why those warnings/i).fill("The box is small on purpose, and that is what the warning is about.");
await page.waitForTimeout(300);
check(
  "a written reason lets it start",
  await page.getByRole("button", { name: /start this workflow/i }).isEnabled(),
);
await page.getByLabel(/warnings allowed/i).fill("0");

// The workflow runs page.
await page.getByRole("link", { name: "Workflow runs" }).click();
await page.waitForTimeout(1200);
check(
  "the workflow runs page says where a workflow begins",
  (await page.getByText(/Nothing has been started yet|Workflow/).count()) > 0,
);

// The analyses: what the server offers, an answer over real frames, and its notes.
// The run is named, not clicked: the newest run in a store is whatever ran last, and an
// analysis needs a run that wrote a trajectory.
await page.goto(`http://${address}/#/analyses${viewerJob ? `/${viewerJob}` : ""}`);
await page.waitForTimeout(1200);
const offered = await page.locator("#analysis-kind option").count();
check(`the analyses the server offers are listed (${offered})`, offered >= 8);
await page.getByLabel("Analysis").selectOption("gyrate");
await page.getByLabel("Atoms").fill("all");
await page.getByLabel(/Take one frame in/).fill("20");
await page.getByRole("button", { name: "Measure" }).click();
await page.waitForTimeout(4000);
check(
  "an analysis is drawn over the frames of a run",
  (await page.locator(".chart svg path").count()) > 0,
);
check(
  "the answer says what the number is not",
  (await page.getByRole("heading", { name: /what this number is/i }).count()) > 0,
);
check(
  "the numbers and the chart can be taken away",
  (await page.getByRole("button", { name: /CSV/ }).count()) > 0 &&
    (await page.getByRole("button", { name: /PNG/ }).count()) > 0,
);
await page.getByLabel("Analysis").selectOption("rdf");
check(
  "an analysis that needs a second group asks for one",
  (await page.getByLabel("Second group").count()) > 0,
);
await page.screenshot({ path: "e2e/analyses.png", fullPage: true });

// Comparing runs: the facts side by side, and the terms both runs wrote.
await page.getByRole("link", { name: "Compare runs" }).click();
await page.waitForTimeout(1200);
await page.getByRole("button", { name: "Compare" }).click();
await page.waitForTimeout(2500);
check(
  "two runs are compared fact by fact",
  (await page.getByText("What was different").count()) > 0,
);

// The report of a run: one file, no network.
const report = await page.evaluate(async () => {
  const token = window.sessionStorage.getItem("gmx-studio-token");
  const answer = await fetch("/v1/jobs/1/report", {
    headers: { Authorization: `Bearer ${token}` },
  });
  return { status: answer.status, text: await answer.text() };
});
check(`the report of a run is served (${report.status})`, report.status === 200);
check(
  "the report fetches nothing and carries its own charts",
  report.text.includes("<svg") && !report.text.includes("https://"),
);
check("the report says what it does not say", report.text.includes("does not say"));

await page.getByRole("link", { name: "New run" }).click();
await page.waitForSelector('input[type="file"]', { timeout: 15000 });
check("the submit page offers a file", true);

await page.getByRole("link", { name: "Settings" }).click();
await page.selectOption("select", "zh").catch(() => {});
check("the language can be changed", (await page.getByText("语言").count()) > 0);
check("no English is left on a translated page", (await page.getByText("Theme").count()) === 0);
await page.selectOption("select", "en").catch(() => {});

// Pictures of each view, so that a person can look at what the tests only measure.
for (const [name, link] of [
  ["dashboard", "Dashboard"],
  ["runs", "Runs"],
  ["analyses", "Analyses"],
]) {
  await page.getByRole("link", { name: link, exact: true }).first().click();
  await page.waitForTimeout(1200);
  await page.screenshot({ path: `e2e/${name}.png` });
}
await page.getByRole("link", { name: "Workflows" }).click();
await page.waitForTimeout(1200);
await page.screenshot({ path: "e2e/workflows.png" });
await page.getByText("Dock and simulate").first().click();
await page.waitForTimeout(800);
await page.screenshot({ path: "e2e/workflow.png", fullPage: true });

if (viewerJob) {
  await page.goto(`http://${address}/#/viewer/${viewerJob}`);
  await page.waitForSelector("canvas");
  await page.waitForTimeout(6000);
  await page.screenshot({ path: "e2e/viewer.png" });
}
await page.goto(`http://${address}/#/jobs/2`);
await page.waitForSelector(".chart svg", { timeout: 30000 });
await page.waitForTimeout(1200);
await page.screenshot({ path: "e2e/run.png" });
check("no errors in the console", problems.length === 0);
if (problems.length) console.error(problems.slice(0, 5).join("\n"));

await browser.close();
process.exit(failures.length === 0 ? 0 : 1);
