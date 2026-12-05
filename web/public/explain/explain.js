// How Poucet remembers: the explainer's logic. Plain JavaScript, no dependency.
// The math follows docs/SPEC.md §2.3 (the port), §2.5 (the day's credit) and §2.6 (the night).
// Every number here is a toy number, except EPSILON (prereg/gates.rederived-47.yaml).
"use strict";

const EPSILON = 0.2082; // nats, the clean-null value of prereg/gates.rederived-47.yaml (0.20816)
const READ_MASS = 0.05; // a pebble counts as read when it holds more than this mass (SPEC §2.5)

/**
 * One read through the pointer at the answer token.
 * a0: sentinel weight, pc: closed-book probability of the answer token, w: the pebbles' pointer
 * weights, holds: whether each pebble's span holds the answer token. The weights are one softmax,
 * so they are renormalised to sum to 1. Leave-one-out removes pebble i from the softmax and
 * renormalises the others with their scores fixed: p_o^{-i} = (p_o - w_i·[holds_i]) / (1 - w_i).
 */
function readPointer(a0, pc, w, holds) {
  const total = a0 + w.reduce((s, x) => s + x, 0);
  const an = a0 / total;
  const wn = w.map((x) => x / total);
  const mass = (skip) => an * pc + wn.reduce((s, x, j) => s + (j !== skip && holds[j] ? x : 0), 0);
  const po = mass(-1);
  const loo = wn.map((wi, i) => {
    const pmi = mass(i) / (1 - wi);
    const relief = Math.log(po / pmi);
    const verdict = relief > EPSILON ? "earns" : relief < -EPSILON ? "harm" : "none";
    return { weight: wi, read: wi > READ_MASS, pmi, relief, verdict };
  });
  return { a0: an, pc, po, loo };
}

/** The night's selection (SPEC §5.2): which pebbles an arm folds, and each one's share of the dose. */
function selectArm(arm, pebbles, opts) {
  const { M, R, Ecap, rand } = opts;
  const eligible = (p) => p.r - p.h >= R && p.E > 0;
  const byId = (a, b) => a.id - b.id;
  let chosen;
  if (arm === "A" || arm === "Au") {
    chosen = pebbles.filter(eligible).sort((a, b) => b.E - a.E || byId(a, b)).slice(0, M);
  } else if (arm === "Bp") {
    chosen = pebbles.slice().sort((a, b) => b.recur - a.recur || byId(a, b)).slice(0, M);
  } else {
    const pool = pebbles.slice();
    chosen = [];
    while (chosen.length < M && pool.length) chosen.push(pool.splice(Math.floor(rand() * pool.length), 1)[0]);
  }
  const raw = chosen.map((p) => (arm === "A" ? Math.min(p.E, Ecap) : 1));
  const sum = raw.reduce((s, x) => s + x, 0);
  const dose = new Map(chosen.map((p, k) => [p.id, raw[k] / sum]));
  return { eligible: new Set(pebbles.filter(eligible).map((p) => p.id)), dose };
}

/** The commit line search (SPEC §2.6): the largest a in {1, 1/2, 1/4} whose canon change passes. */
function commitScale(baseChanges, noise, bound) {
  const rows = baseChanges.map(({ a, change }) => {
    const measured = Math.round((change - noise) * 100) / 100;
    return { a, measured, pass: measured >= -bound };
  });
  const first = rows.find((r) => r.pass);
  return { rows, committed: first ? first.a : null };
}

/** Applies one scripted event to the ledger (SPEC §2.5, step 2 and step 4). */
function applyEvent(ledger, event) {
  const notes = [];
  for (const { id, u, distinct } of event.reads) {
    const p = ledger.find((q) => q.id === id);
    if (!p || p.status === "erased" || p.status === "retired") continue;
    if (u > EPSILON) {
      p.E += u;
      if (distinct) {
        p.r += 1;
        p.status = "earned";
        notes.push(`${p.name}: relief ${fmtSigned(u)} > ε, a distinct return: E and r rise.`);
      } else {
        notes.push(`${p.name}: relief ${fmtSigned(u)} > ε, but a near copy of its span: E rises, r does not.`);
      }
    } else if (u < -EPSILON) {
      p.E += u;
      p.h += 1;
      notes.push(`${p.name}: relief ${fmtSigned(u)} < −ε, a harm: E falls, h rises.`);
    } else {
      notes.push(`${p.name}: relief ${fmtSigned(u)}, within ±ε: read, no credit.`);
    }
    if (p.h - p.r >= 2) {
      p.status = p.status === "earned" ? "retired" : "erased";
      notes.push(`${p.name}: h − r = ${p.h - p.r} ≥ 2, so it is ${p.status}.`);
    }
  }
  return notes;
}

function fmtSigned(x, d = 3) {
  const s = Math.abs(x).toFixed(d);
  return (x >= 0 ? "+" : "−") + s;
}

// ---------------------------------------------------------------- the page

const $ = (id) => document.getElementById(id);
function el(tag, text, cls) {
  const e = document.createElement(tag);
  if (text != null) e.textContent = text;
  if (cls) e.className = cls;
  return e;
}
function row(cells, cls) {
  const tr = el("tr", null, cls);
  for (const c of cells) {
    const td = el("td", null, c.cls);
    if (c.node) td.append(c.node);
    else td.textContent = c.text;
    tr.append(td);
  }
  return tr;
}

// 1. The day.
function initDay() {
  const context = ["Good morning, everyone.", "It rained all day."];
  let nextId = 101;
  const stream = $("stream");
  for (const line of context) stream.append(el("li", line));
  const hash = (s) => {
    let h = 2166136261;
    const out = [];
    for (let k = 0; k < 16; k++) {
      for (const ch of s + k) h = Math.imul(h ^ ch.charCodeAt(0), 16777619) >>> 0;
      out.push(((h % 255) - 127) / 127);
    }
    return out;
  };
  $("fact-pick").addEventListener("change", (e) => {
    if (e.target.value) $("fact").value = e.target.value;
  });
  $("lay").addEventListener("click", () => {
    const text = $("fact").value.trim();
    if (!text) return;
    const events = text.split(/(?<=[.?!])\s+|\n+/).filter(Boolean);
    let pebble = null;
    for (const ev of events) {
      const cue = stream.lastElementChild ? stream.lastElementChild.textContent : "";
      const words = ev.split(/\s+/).slice(0, 32);
      stream.append(el("li", ev, "kept"));
      pebble = { id: nextId++, cue: cue.split(/\s+/).slice(-16).join(" "), span: words.join(" "), L: words.length };
    }
    while (stream.children.length > 6) stream.firstElementChild.remove();
    renderPebble(pebble, hash(pebble.span.toLowerCase()));
  });
  function renderPebble(p, addr) {
    const card = $("pebble-card");
    card.replaceChildren();
    card.append(el("h3", `Pebble #${p.id}`));
    const dl = el("dl", null, "pebble");
    const bars = el("span", null, "addr");
    bars.setAttribute("aria-hidden", "true");
    for (const v of addr) {
      const b = el("span");
      b.style.height = `${Math.round(4 + Math.abs(v) * 18)}px`;
      b.style.opacity = v >= 0 ? "1" : "0.45";
      bars.append(b);
    }
    const addrDd = el("dd");
    addrDd.append(bars, el("span", " 16 of 128 int8 values, from the mean reader state over the span (toy: drawn from a hash here)", "small muted"));
    const fields = [
      ["span", `"${p.span}" (${p.L} words here; at most 32 tokens in the model)`],
      ["cue", p.cue ? `"${p.cue}" (the context before the span, at most 16 tokens)` : "(none)"],
      ["address Â", addrDd],
      ["keys k̂", `${p.L} keys of 128 int8 values, one per token, each predicting that token`],
      ["origin", "user"],
      ["E", "0 nats (no relief earned yet)"],
      ["r, h", "0 returns, 0 harms"],
      ["status", "quarantine (never earned)"],
    ];
    for (const [k, v] of fields) {
      dl.append(el("dt", k));
      dl.append(typeof v === "string" ? el("dd", v) : v);
    }
    card.append(dl);
    card.append(
      el(
        "p",
        "It is laid in quarantine. It must now earn its keep: section 2 shows how one read is metered, section 3 how the ledger adds them up.",
        "small muted",
      ),
    );
  }
}

// 2. The pointer.
function initRead() {
  const ids = ["a0", "pc", "w1", "w2", "w3"];
  const paper = { a0: 0.3, pc: 0.02, w1: 0.6, w2: 0.07, w3: 0.03 };
  const update = () => {
    const v = Object.fromEntries(ids.map((k) => [k, Number($("s-" + k).value)]));
    const holds = [1, 2, 3].map((k) => $("c-" + k).checked);
    const res = readPointer(v.a0, v.pc, [v.w1, v.w2, v.w3], holds);
    $("o-a0").textContent = res.a0.toFixed(3);
    $("o-pc").textContent = v.pc.toFixed(3);
    res.loo.forEach((x, i) => ($("o-w" + (i + 1)).textContent = x.weight.toFixed(3)));
    const terms = res.loo.map((x, i) => (holds[i] ? x.weight.toFixed(3) : null)).filter(Boolean);
    $("po").textContent =
      `p_o(green) = α0·p_c + Σ α_i (pebbles holding green) = ${res.a0.toFixed(3)} × ${v.pc.toFixed(3)}` +
      (terms.length ? ` + ${terms.join(" + ")}` : "") +
      ` = ${res.po.toFixed(3)}`;
    const body = $("relief-body");
    body.replaceChildren();
    const riders = [];
    res.loo.forEach((x, i) => {
      const verdict = el("span", null, x.verdict === "earns" ? "earn" : x.verdict === "harm" ? "harm" : "");
      verdict.textContent =
        x.verdict === "earns" ? "earns credit" : x.verdict === "harm" ? "a harm" : "no credit";
      if (!x.read) verdict.textContent += " (mass ≤ 0.05: not even a read)";
      if (x.read && x.verdict === "none") riders.push(i + 1);
      body.append(
        row([
          { text: `pebble ${i + 1}` },
          { text: x.pmi.toFixed(3), cls: "num" },
          { text: fmtSigned(x.relief), cls: "num" },
          { node: verdict },
        ]),
      );
    });
    $("rider-note").textContent = riders.length
      ? `Free rider: pebble ${riders.join(" and ")} was read alongside, but removing it barely changes p_o, so it earns nothing, however often it is read.`
      : "";
  };
  for (const k of ids) $("s-" + k).addEventListener("input", update);
  for (const k of [1, 2, 3]) $("c-" + k).addEventListener("change", update);
  $("read-reset").addEventListener("click", () => {
    for (const k of ids) $("s-" + k).value = String(paper[k]);
    [1, 2, 3].forEach((k) => ($("c-" + k).checked = k === 1));
    update();
  });
  update();
}

// 3. The ledger.
const LEDGER_START = [
  { id: 1, name: "#1 \"My sister Ines lives in Lyon.\"" },
  { id: 2, name: "#2 \"My brother Tom lives in Paris.\"" },
  { id: 3, name: "#3 \"The bakery opens at seven.\"" },
];
const SCRIPT = [
  { text: "Where does Ines live? In Lyon.", reads: [{ id: 1, u: 2.4, distinct: true }, { id: 2, u: -0.06, distinct: true }] },
  { text: "My sister Ines lives in Lyon.", reads: [{ id: 1, u: 1.1, distinct: false }] },
  { text: "Ines took the train home to Lyon.", reads: [{ id: 1, u: 0.9, distinct: true }] },
  { text: "Where does Tom live? In Paris.", reads: [{ id: 2, u: 1.7, distinct: true }, { id: 1, u: -0.04, distinct: true }] },
  { text: "The bakery opens at nine on Sundays.", reads: [{ id: 3, u: -0.45, distinct: true }] },
  { text: "On Sundays the bakery opens at nine.", reads: [{ id: 3, u: -0.38, distinct: true }] },
  { text: "Ines moved to Nantes last week.", reads: [{ id: 1, u: -0.62, distinct: true }] },
];
function initLedger() {
  let ledger;
  let k;
  const render = () => {
    const body = $("ledger-body");
    body.replaceChildren();
    for (const p of ledger) {
      const gone = p.status === "erased" || p.status === "retired";
      body.append(
        row(
          [
            { text: p.name },
            { text: fmtSigned(p.E, 2), cls: "num" },
            { text: String(p.r), cls: "num" },
            { text: String(p.h), cls: "num" },
            { text: p.status },
          ],
          gone ? "gone" : "",
        ),
      );
    }
    $("step").disabled = k >= SCRIPT.length;
    $("step").textContent = k >= SCRIPT.length ? "End of the day" : `Next event (${k + 1} of ${SCRIPT.length})`;
  };
  const reset = () => {
    ledger = LEDGER_START.map((p) => ({ ...p, E: 0, r: 0, h: 0, status: "quarantine" }));
    k = 0;
    $("ledger-log").textContent = "Three pebbles, all in quarantine, nothing earned yet.";
    render();
  };
  $("step").addEventListener("click", () => {
    if (k >= SCRIPT.length) return;
    const ev = SCRIPT[k++];
    const notes = applyEvent(ledger, ev);
    $("ledger-log").textContent = `Event ${k}: "${ev.text}" ${notes.join(" ")}`;
    render();
  });
  $("ledger-reset").addEventListener("click", reset);
  reset();
}

// 4. The night.
const NIGHT_PEBBLES = [
  { id: 1, text: "My sister Ines lives in Lyon.", E: 3.78, r: 2, h: 1, recur: 3 },
  { id: 2, text: "My brother Tom lives in Paris.", E: 1.7, r: 1, h: 0, recur: 2 },
  { id: 3, text: "The flag of Tavomir is green.", E: 4.6, r: 3, h: 0, recur: 2 },
  { id: 4, text: "Lena's cat is called Pip.", E: 0.9, r: 1, h: 0, recur: 1 },
  { id: 5, text: "Good morning, everyone.", E: 0.15, r: 0, h: 0, recur: 9 },
  { id: 6, text: "It rained all day.", E: 0, r: 0, h: 0, recur: 6 },
  { id: 7, text: "The bus leaves at ten past eight.", E: 0.4, r: 0, h: 0, recur: 1 },
  { id: 8, text: "Mo works at the harbour.", E: 2.1, r: 1, h: 1, recur: 4 },
];
const NIGHT_OPTS = { M: 3, R: 1, Ecap: 3 };
const ARM_NOTES = {
  A: "A folds the eligible pebbles (r − h ≥ R = 1 and E > 0) with the highest E, each dosed by min(E, E_cap), E_cap = 3 here.",
  Au: "A-u chooses as A but gives each folded pebble the same dose: it isolates the dose.",
  Bp: "B′ folds what came back most often (recurrence), earned or not: greetings and weather lines come back a lot.",
  C: "C draws three live pebbles at random: the floor that any selection must beat.",
};
const SCALES = [
  { a: 1, label: "1", change: -3.4 },
  { a: 0.5, label: "½", change: -2.95 },
  { a: 0.25, label: "¼", change: -1.2 },
];
function initNight() {
  const render = () => {
    const arm = document.querySelector("input[name=arm]:checked").value;
    const sel = selectArm(arm, NIGHT_PEBBLES, { ...NIGHT_OPTS, rand: Math.random });
    $("redraw").hidden = arm !== "C";
    $("arm-note").textContent = ARM_NOTES[arm];
    const body = $("night-body");
    body.replaceChildren();
    for (const p of NIGHT_PEBBLES) {
      const d = sel.dose.get(p.id);
      const dose = el("span");
      if (d != null) {
        const bar = el("span", null, "bar");
        bar.style.width = `${Math.round(d * 80)}px`;
        bar.setAttribute("aria-hidden", "true");
        dose.append(bar, `${Math.round(d * 100)}%`);
      } else dose.textContent = "not folded";
      body.append(
        row(
          [
            { text: `#${p.id} "${p.text}"` },
            { text: p.E.toFixed(2), cls: "num" },
            { text: String(p.r), cls: "num" },
            { text: String(p.h), cls: "num" },
            { text: String(p.recur), cls: "num" },
            { text: sel.eligible.has(p.id) ? "yes" : "no" },
            { node: dose },
          ],
          d != null ? "sel" : "",
        ),
      );
    }
  };
  for (const r of document.querySelectorAll("input[name=arm]")) r.addEventListener("change", render);
  $("redraw").addEventListener("click", render);
  render();

  const commit = () => {
    const noise = Number($("s-noise").value);
    $("o-noise").textContent = fmtSigned(noise, 2);
    const res = commitScale(SCALES, noise, 3);
    const body = $("commit-body");
    body.replaceChildren();
    res.rows.forEach((r, i) => {
      body.append(
        row(
          [
            { text: SCALES[i].label },
            { text: fmtSigned(r.measured, 2), cls: "num" },
            { text: r.pass ? "passes" : "fails" },
            { text: res.committed === r.a ? "committed" : "" },
          ],
          res.committed === r.a ? "sel" : "",
        ),
      );
    });
    const label = SCALES.find((s) => s.a === res.committed);
    $("commit-note").textContent = label
      ? `The night commits a = ${label.label}. Move the noise by a few hundredths of a point around a threshold and the committed scale changes.`
      : "No scale passes: the night is rejected, and the habit stays as it was.";
  };
  $("s-noise").addEventListener("input", commit);
  commit();
}

if (typeof module === "object" && module.exports) {
  module.exports = { EPSILON, readPointer, selectArm, commitScale, applyEvent, NIGHT_PEBBLES, NIGHT_OPTS, SCALES, SCRIPT, LEDGER_START };
} else if (typeof document !== "undefined") {
  initDay();
  initRead();
  initLedger();
  initNight();
}
