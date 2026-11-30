// Manual smoke run of the built page (not a gate): start, feed two facts, ask, print the answers.
import { chromium } from "@playwright/test";

const profile = process.argv[2] ?? "test-results/profile";
const query = process.argv[3] ?? "autostart=1";
const ctx = await chromium.launchPersistentContext(profile, {
  headless: true,
  args: ["--enable-unsafe-webgpu", "--use-angle=metal"],
});
const page = await ctx.newPage();
page.on("console", (m) => console.log("console:", m.text()));
page.on("pageerror", (e) => console.log("pageerror:", e.message));
const t0 = Date.now();
await page.goto(`http://127.0.0.1:4173/?${query}`);
await page.waitForSelector("body[data-ready=true]", { timeout: 15 * 60_000 });
console.log("ready in", (Date.now() - t0) / 1000, "s", await page.evaluate(() => JSON.stringify(window.poucetDemo.ready())));
const r1 = await page.evaluate(() => window.poucetDemo.feedLine("My sister Amara lives in Lagos with her husband."));
console.log("feed", JSON.stringify(r1));
const r2 = await page.evaluate(() => window.poucetDemo.feedLine("Our dog is called Biscuit."));
console.log("feed", JSON.stringify(r2));
for (const q of ["Where does Amara live?", "What is our dog called?"]) {
  const a = await page.evaluate((q) => window.poucetDemo.askLine(q), q);
  console.log(q, "| open:", JSON.stringify(a.open.text), a.open.unknown, a.open.tokens.map((x) => [x.readout, +x.memoryMass.toFixed(3)]).slice(0, 4),
    a.open.tokensPerSecond.toFixed(1), "| closed:", JSON.stringify(a.closed.text));
}
console.log(await page.evaluate(() => window.poucetDemo.request({ type: "bench", tokens: 64, memory: true })));
await page.screenshot({ path: "test-results/smoke.png", fullPage: true });
await ctx.close();
