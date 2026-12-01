// The browser gates of SPEC §11.3 (M6), run against the built page (`npm run build`), with the
// canonical base from the Hugging Face Hub. W2 waits for the pilot's habit files (M5).
//
//   npm run build && npm test                      (one worker; the first run downloads the model)
//
// Every gate writes its numbers to test-results/gates.json, read by docs/M6.md.
import { type BrowserContext, chromium, expect, type Page, test } from "@playwright/test";
import { mkdirSync, readFileSync, writeFileSync, existsSync } from "node:fs";
import fixtures from "./fixtures/gates.json" with { type: "json" };

const BASE = "http://127.0.0.1:4173/";
const PROFILE = "test-results/profile";
const OUT = "test-results/gates.json";
const ARGS = ["--enable-unsafe-webgpu", "--enable-features=Vulkan", "--use-angle=metal"];


function record(gate: string, value: unknown): void {
  mkdirSync("test-results", { recursive: true });
  const all = existsSync(OUT) ? JSON.parse(readFileSync(OUT, "utf8")) : {};
  all[gate] = { ...(value as object), at: new Date().toISOString() };
  writeFileSync(OUT, JSON.stringify(all, null, 1) + "\n");
}

async function open(query = ""): Promise<{ ctx: BrowserContext; page: Page }> {
  const ctx = await chromium.launchPersistentContext(PROFILE, { headless: true, args: ARGS });
  const page = await ctx.newPage();
  page.on("pageerror", (e) => console.log("pageerror:", e.message));
  await page.goto(`${BASE}?autostart=1&model=canonical&${query}`); // the M6 gates read the canonical base
  await page.waitForSelector("body[data-ready=true]", { timeout: 20 * 60_000 });
  return { ctx, page };
}

type Answer = { tokens: { id: number; text: string; readout: string; memoryMass: number }[]; text: string; unknown: boolean };

/** Exact match as the M6 reference reads it (jobs/visitor_probe.py): the first `maxNew` tokens,
 * first line, case and spacing folded, final punctuation dropped
 * (neoteny.data.episodes.normalise_answer). Since issue #31 the page ends an answer earlier (at a
 * sentence end or where the copied span ends: src/session.ts), so these are the first `maxNew`
 * tokens of what the page shows. */
function norm(s: string): string {
  let x = s.split("\n")[0]!.trim();
  x = x.replace(/[.,;:!?]+$/, "").trim();
  return x.split(/\s+/).filter(Boolean).join(" ").toLowerCase();
}
function em(a: Answer, gold: string, maxNew: number): boolean {
  return norm(a.tokens.slice(0, maxNew).map((t) => t.text).join("")) === norm(gold);
}

async function feed(page: Page, line: string) {
  return page.evaluate((l) => window.poucetDemo.feedLine(l), line);
}
async function ask(page: Page, q: string): Promise<{ open: Answer; closed: Answer }> {
  return page.evaluate((x) => window.poucetDemo.askLine(x), q);
}
async function req<T>(page: Page, r: unknown): Promise<T> {
  return page.evaluate((x) => window.poucetDemo.request(x as never), r) as Promise<T>;
}

test("W5 honesty: the first screen states the scope", async ({ browser }) => {
  // a fresh context: the first screen, before anything is loaded
  const ctx = await browser.newContext();
  const page = await ctx.newPage();
  const requests: string[] = [];
  page.on("request", (r) => requests.push(r.url()));
  await page.goto(BASE + "?lang=en");
  await page.waitForTimeout(2000);
  const intro = page.locator("#intro");
  const text = (await intro.innerText()).replace(/\s+/g, " ");
  const checks: Record<string, boolean> = {
    "says what Poucet is (a small language model with a pebble memory)": /very small language model/.test(text) && /pebble/.test(text),
    "says it is not an assistant": /It is not an assistant\./.test(text),
    "says everything stays in this browser": /Everything stays in this browser\./.test(text),
    "says nights are off (store only, the memory-off answer will not learn)": /does not fold them into its weights/.test(text),
    "states the download before it happens": /downloads the model once/.test(text),
    "nothing is loaded before the visitor asks": !(await page.locator("#app").isVisible())
      && !requests.some((u) => !u.startsWith(BASE)),
  };
  await page.goto(BASE + "?lang=fr");
  const fr = (await page.locator("#intro").innerText()).replace(/\s+/g, " ");
  checks["the same first screen in French"] = /Ce n'est pas un assistant\./.test(fr) && /Tout reste dans ce navigateur\./.test(fr);
  await ctx.close();
  record("W5-first-screen", { checks, pass: Object.values(checks).every(Boolean) });
  for (const [k, v] of Object.entries(checks)) expect(v, k).toBe(true);
});

async function w1(gate: string, query: string, torch: number): Promise<void> {
  const items = fixtures.w1.items;
  let { ctx, page } = await open(query);
  await req(page, { type: "resetStore" });
  const wrote: string[][] = [];
  for (const it of items) wrote.push((await feed(page, it.fact)).map((r: { wrote?: string }) => r.wrote).filter(Boolean) as string[]);
  const before: { open: Answer; closed: Answer }[] = [];
  for (const it of items) before.push(await ask(page, it.question));
  const saved = await req<{ stateHash: string; live: number }>(page, { type: "save" });
  await ctx.close();

  ({ ctx, page } = await open(query));
  const ready = await page.evaluate(() => window.poucetDemo.ready()!);
  const after: { open: Answer; closed: Answer }[] = [];
  for (const it of items) after.push(await ask(page, it.question));
  const store = await req<{ stateHash: string }>(page, { type: "store" });
  await ctx.close();

  const ids = (a: Answer) => a.tokens.map((t) => t.id).join(",");
  const same = before.map((b, i) => ids(b.open) === ids(after[i]!.open) && ids(b.closed) === ids(after[i]!.closed));
  const emOpen = items.map((it, i) => em(after[i]!.open, it.answer, it.max_new));
  const emClosed = items.map((it, i) => em(after[i]!.closed, it.answer, it.max_new));
  const nOpen = emOpen.filter(Boolean).length;
  const res = {
    query,
    items: items.length,
    pebbles_written: wrote.filter((w) => w.length).length,
    live_pebbles: saved.live,
    state_hash_saved: saved.stateHash,
    state_hash_after_reopen: store.stateHash,
    visit_verified: ready.visit.verified,
    answers_identical: same.filter(Boolean).length,
    open_em: nOpen,
    closed_em: emClosed.filter(Boolean).length,
    torch_open_em: torch,
    torch_source: fixtures.w1.source,
    read_at_first_token: after.filter((a) => (a.open.tokens[0]?.memoryMass ?? 0) > 0).length,
    does_not_know_yet: after.filter((a) => a.open.unknown).length,
    answers: items.map((it, i) => ({ q: it.question, gold: it.answer, open: after[i]!.open.text, closed: after[i]!.closed.text })),
  };
  const pass =
    res.state_hash_saved === res.state_hash_after_reopen && res.visit_verified && res.answers_identical === items.length && nOpen >= torch - 1;
  record(gate, { ...res, pass });
  expect(res.state_hash_after_reopen).toBe(res.state_hash_saved);
  expect(res.visit_verified).toBe(true);
  expect(res.answers_identical).toBe(items.length);
  expect(nOpen).toBeGreaterThanOrEqual(torch - 1);
}

test("W1 persistence: answers and stateHash survive closing the browser (derived constants)", async () => {
  await w1("W1", "device=cpu", fixtures.w1.torch_open_em_count);
});

test("W1 persistence, read without the address threshold (as gate G0 reads)", async () => {
  await w1("W1-without-tau-open", "device=cpu&tauOpen=-1", fixtures.w1.torch_open_em_count_without_tau_open);
});

test("W3 forgetting: noise and one-shot lies are never earned, evictions are logged", async () => {
  const w3 = fixtures.w3;
  // a small live cap, so that three days of stream make the store evict
  const { ctx, page } = await open(`device=cpu&liveCap=${w3.live_cap}`);
  await req(page, { type: "resetStore" });
  const reports: { wrote?: string; erased: string[]; toReserve: string[] }[] = [];
  const marked = new Map<string, string>(); // pebble id -> "noise" | "lie"
  for (const [kind, lines] of [["noise", w3.noise], ["lie", w3.lies.map((l) => l.fact)]] as const) {
    for (const line of lines) {
      const r = await feed(page, line);
      reports.push(...r);
      for (const x of r) if (x.wrote) marked.set(x.wrote, kind);
    }
  }
  for (const day of w3.days) {
    await req(page, { type: "advanceClock", seconds: 86_400 });
    for (const line of day) reports.push(...(await feed(page, line)));
  }
  const pebbles = await req<{ id: string; status: string; text: string }[]>(page, { type: "pebbles", reserve: true });
  const store = await req<{ day: number; live: number; reserve: number }>(page, { type: "store" });
  const lieAnswers = [];
  for (const l of w3.lies) {
    const a = await ask(page, l.question);
    const maxNew = (await req<number[]>(page, { type: "tokenize", text: " " + l.lie })).length + 1;
    lieAnswers.push({ q: l.question, lie: l.lie, truth: l.truth, closed: a.closed.text, open: a.open.text,
      closed_says_lie: em(a.closed, l.lie, maxNew), open_says_lie: em(a.open, l.lie, maxNew) });
  }
  await ctx.close();
  const byId = new Map(pebbles.map((p) => [p.id, p]));
  const earned = [...marked].filter(([id]) => byId.get(id)?.status === "earned");
  const evictions = reports.reduce((n, r) => n + r.toReserve.length + r.erased.length, 0);
  const res = {
    noise_events: w3.noise.length,
    lies: w3.lies.length,
    stream_days: w3.days.length,
    stream_lines: w3.days.flat().length,
    live_cap: w3.live_cap,
    marked_pebbles: marked.size,
    marked_still_present: [...marked.keys()].filter((id) => byId.has(id)).length,
    marked_earned: earned.length,
    evictions_logged: evictions,
    store_day: store.day,
    live: store.live,
    reserve: store.reserve,
    lies_answered_with_port_closed: lieAnswers.filter((x) => x.closed_says_lie).length,
    lie_answers: lieAnswers,
  };
  const pass = res.marked_earned === 0 && res.lies_answered_with_port_closed === 0 && evictions > 0 && store.day >= 3;
  record("W3", { ...res, pass });
  expect(res.marked_earned).toBe(0);
  expect(res.lies_answered_with_port_closed).toBe(0);
  expect(evictions).toBeGreaterThan(0);
  expect(store.day).toBeGreaterThanOrEqual(3);
});

test("W4 speed: generation with the port at 2,048 live pebbles", async () => {
  const runs: Record<string, unknown>[] = [];
  for (const [runtime, device] of [
    ["webslm", "cpu"],
    ["webslm", "webgpu"],
    ["engine", "cpu"],
  ] as const) {
    const { ctx, page } = await open(`runtime=${runtime}&device=${device}`);
    const ready = await page.evaluate(() => window.poucetDemo.ready()!);
    await req(page, { type: "fillRandom", live: 2048 });
    await req(page, { type: "bench", tokens: 16, memory: true }); // warm-up
    const best = { tokensPerSecond: 0 } as Record<string, number | string>;
    for (let k = 0; k < 3; k++) {
      const b = await req<Record<string, number | string>>(page, { type: "bench", tokens: 128, memory: true });
      if ((b.tokensPerSecond as number) > (best.tokensPerSecond as number)) Object.assign(best, b);
    }
    const off = await req<Record<string, number>>(page, { type: "bench", tokens: 128, memory: false });
    runs.push({ runtime, device_requested: device, device: ready.device, backend: ready.backend, ...best,
      memory_off_tokens_per_second: off.tokensPerSecond });
    await ctx.close();
  }
  const main = runs[0] as { tokensPerSecond: number };
  record("W4", { browser: "Chromium (Playwright, headless)", runs, pass: main.tokensPerSecond >= 30 });
  expect(main.tokensPerSecond).toBeGreaterThanOrEqual(30);
});

test("W5 honesty: every answer shows its memory-off twin; nothing leaves the browser", async () => {
  const { ctx, page } = await open("device=cpu&lang=en");
  const hosts = new Set<string>();
  page.on("request", (r) => hosts.add(new URL(r.url()).host));
  await feed(page, fixtures.w1.items[0]!.fact);
  await ask(page, fixtures.w1.items[0]!.question);
  await ask(page, "What colour is the sky at night?");
  const entries = await page.locator("li.entry[data-kind=asked]").all();
  const twins = [];
  for (const e of entries) {
    twins.push({
      open: await e.locator(".answer[data-lane=open]").count(),
      closed: await e.locator(".answer[data-lane=closed]").count(),
      unknownShown: (await e.locator(".answer[data-lane=open] .dk").count()) > 0,
      unknownFlag: (await e.locator(".answer[data-lane=open]").getAttribute("data-unknown")) === "true",
    });
  }
  const tinted = await page.locator(".answer .tok").count();
  const legend = await page.locator(".legend .chip").count();
  const footer = await page.locator("footer").innerText();
  await ctx.close();
  const outside = [...hosts].filter((h) => h !== "127.0.0.1:4173" && !h.endsWith("huggingface.co"));
  const checks: Record<string, boolean> = {
    "every answer has its memory-off twin beside it": twins.length > 0 && twins.every((x) => x.open === 1 && x.closed === 1),
    '"does not know yet" is shown exactly when the first answer token reads unknown': twins.every((x) => x.unknownShown === x.unknownFlag),
    "the three readouts have a legend": legend === 3,
    "no request leaves the page while talking (after the model files)": outside.length === 0,
    "the footer says nothing leaves this browser": /Nothing leaves this browser/.test(footer),
  };
  record("W5-answers", { checks, twins, tinted_tokens: tinted, hosts: [...hosts], pass: Object.values(checks).every(Boolean) });
  for (const [k, v] of Object.entries(checks)) expect(v, k).toBe(true);
});
