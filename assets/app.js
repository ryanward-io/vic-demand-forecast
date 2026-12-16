// Victorian demand forecast page: fetches the latest forecast from the API and the backtest from this repo, draws two charts.
// For local work, serve the page on localhost and add ?api=http://localhost:8002 to point it at the dev server.
// Everything from the network is written with textContent or DOM calls, never as HTML.

const PROD_API = "https://ryanward-io--vic-demand-forecast.us-east.modal.run";
const LOCAL_HOST = /^(localhost|127\.0\.0\.1)$/;
const LOCAL_API = /^http:\/\/(localhost|127\.0\.0\.1)(:\d+)?$/;
const API = (() => {
  const asked = new URLSearchParams(location.search).get("api");
  return asked && LOCAL_HOST.test(location.hostname) && LOCAL_API.test(asked) ? asked : PROD_API;
})();

const SVG = "http://www.w3.org/2000/svg";
const MARGIN = { top: 20, right: 12, bottom: 22, left: 48 };
// Colour follows the model, never its rank or which models are shown. AEMO's forecast is the reference, so it gets a neutral grey.
// Every forecast also has its own line pattern, so no two are told apart by colour alone.
const COLOURS = { aemo: "--reference", lightgbm: "--series-2", chronos2: "--series-3", timestral: "--series-7",
  lstm: "--series-4", mstl: "--series-5", arima: "--series-8", mean_4w: "--series-6", naive_day: "--series-6", naive_week: "--series-6" };
const DASHES = { aemo: null, lightgbm: "7 3", chronos2: "2 3", timestral: "10 3 2 3", lstm: "14 4", mstl: "4 2 1 2 1 2", arima: "12 3 3 3",
  mean_4w: "5 4", naive_day: "1.5 3", naive_week: "9 3 1.5 3" };
const WIDTHS = { aemo: 2.5 };
// Left off the tables and chart: the average of LightGBM and Chronos-2 (still run, mentioned under More findings, but kept off to keep the
// comparison simple) and the backtest-only LightGBM without weather (quoted in the weather takeaway).
const HIDDEN = new Set(["ensemble", "lightgbm_noweather"]);
// Few lines by default: the bar to beat (AEMO), the best off-the-shelf AI, the best trained model and the lazy guess.
const SHOWN_BY_DEFAULT = ["aemo", "timestral", "lightgbm", "naive_week"];
// Only Timestral's range is drawn: its 80% range held the actual about 78% of the time over the past year.
const RANGE_MODELS = { timestral: "Timestral" };
const STALE_HOURS = 30;
const LATE_HOURS = 3;
const MIN_LIVE_DAYS = 7;
const STORE = "vdf:chart:v2";  // v2: new default lines and range, so old saved choices don't hide them
// Short names for the tooltip and the screen-reader readout, where the full labels don't fit.
const SHORT = { aemo: "AEMO", lightgbm: "LightGBM", chronos2: "Chronos-2", timestral: "Timestral", lstm: "LSTM",
  mstl: "Seasonal cycles", arima: "Seasonal cycles + weather", mean_4w: "Average of last 4 weeks", naive_day: "Same as yesterday",
  naive_week: "Same day last week", actual: "Actual" };
// Plain names: what kind of model each is now shows separately (FAMILY in the tables, groups in the model notes).
const NAMES = { lightgbm: "LightGBM", timestral: "Timestral", chronos2: "Chronos-2", lstm: "LSTM",
  mstl: "Seasonal cycles (MSTL)", arima: "Seasonal cycles + weather (ARIMA)" };
const nameOf = (m) => NAMES[m.name] ?? m.label;
// What kind of model each is, shown under its name in the score tables.
const FAMILY = { aemo: "The grid operator's own", timestral: "Off-the-shelf AI", chronos2: "Off-the-shelf AI",
  lightgbm: "Machine learning, trained on Victoria", lstm: "Neural network, trained on Victoria", arima: "Classical statistics", mstl: "Classical statistics",
  mean_4w: "Rule of thumb", naive_day: "Rule of thumb", naive_week: "Rule of thumb" };
// Shown next to a model in the backtest table.
const BACKTEST_NOTES = { timestral: "may have seen this year in training" };

const $ = (id) => document.getElementById(id);
// The data is in NEM time (AEST, UTC+10 all year). It's parsed as if it were UTC, so the browser's own zone never shifts it,
// and turned into the real moment (minus 10 hours) only to show it as a Melbourne clock would, daylight saving included.
const parse = (s) => new Date(s + ":00Z");
const MELB = { timeZone: "Australia/Melbourne" };
const real = (d) => new Date(+d - 10 * 36e5);
const fmtTime = (d) => real(d).toLocaleString("en-AU", { ...MELB, weekday: "short", day: "numeric", month: "short", hour: "numeric", minute: "2-digit" });
const fmtClock = (d) => real(d).toLocaleTimeString("en-AU", { ...MELB, hour: "numeric", minute: "2-digit" });
const fmtWeekday = (d) => real(d).toLocaleDateString("en-AU", { ...MELB, weekday: "short" });
const fmtDay = (d) => d.toLocaleDateString("en-AU", { timeZone: "UTC", weekday: "short", day: "numeric" });  // axis ticks sit on NEM midnights
const fmtDate = (s) => new Date(s + "T00:00Z").toLocaleDateString("en-AU", { timeZone: "UTC", day: "numeric", month: "short", year: "numeric" });
const isNum = (v) => typeof v === "number" && Number.isFinite(v);
const fmtMW = (v) => isNum(v) ? `${Math.round(v).toLocaleString("en-AU")} MW` : "–";
const round5 = (v) => Math.round(v / 5) * 5;

let backtest = null;  // set once results/backtest.json arrives; the chart's range labels use it

// ---- small DOM helpers ----
function h(tag, attrs = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === "class") e.className = v;
    else if (k === "text") e.textContent = v;
    else e.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children) if (c != null) e.append(c);
  return e;
}

function el(tag, attrs = {}, parent) {
  const e = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) if (v != null) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
}

function lineKey(s) {
  const svg = el("svg", { class: "key", viewBox: "0 0 22 6", "aria-hidden": "true" });
  el("line", { x1: 0, y1: 3, x2: 22, y2: 3, stroke: `var(${s.colorVar})`, "stroke-width": s.width || 2, "stroke-dasharray": s.dash }, svg);
  return svg;
}

const load = () => { try { return JSON.parse(localStorage.getItem(STORE)) || null; } catch { return null; } };
const save = (v) => { try { v ? localStorage.setItem(STORE, JSON.stringify(v)) : localStorage.removeItem(STORE); } catch { /* private mode */ } };

async function fetchJSON(url, waits = [0]) {
  let last;
  for (const wait of waits) {
    if (wait) await new Promise((r) => setTimeout(r, wait));
    try {
      const r = await fetch(url);
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      return await r.json();
    } catch (e) { last = e; }
  }
  throw last;
}

function niceTicks(lo, hi, n = 4) {
  const step0 = (hi - lo) / n, mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= step0);
  const ticks = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) ticks.push(v);
  return ticks;
}

// ---- charts ----
// series: [{name, label, colorVar, points: [[Date, value]], dash, width}]; bands: [{label, colorVar, points: [[Date, low, high]]}]
function lineChart(host, series, { x0, x1, now, unit, fmt, bands = [], label, temp = null }) {
  host.replaceChildren();
  host._listeners?.abort();  // a redraw (legend toggle, resize) replaces the previous draw's key and focus handlers
  const { signal } = host._listeners = new AbortController();
  host.tabIndex = 0;
  // "application" so screen readers pass the arrow keys through to the chart instead of using them to move their cursor.
  host.setAttribute("role", "application");
  host.setAttribute("aria-roledescription", "chart");
  host.setAttribute("aria-label", label);
  const W = host.clientWidth, H = host.clientHeight;
  const mb = temp ? 36 : MARGIN.bottom;  // room for a second row of labels: each day's high temperature
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, "aria-hidden": "true" }, host);
  const inView = (p) => p[0] >= x0 && p[0] <= x1;
  const vals = series.flatMap((s) => s.points.filter(inView).map((p) => p[1]))
    .concat(bands.flatMap((b) => b.points.filter(inView).flatMap((p) => [p[1], p[2]]))).filter(isNum);
  let lo = Math.min(...vals), hi = Math.max(...vals);
  const pad = (hi - lo) * 0.08; lo -= pad; hi += pad;
  const ticks = niceTicks(lo, hi);
  const x = (d) => MARGIN.left + ((d - x0) / (x1 - x0)) * (W - MARGIN.left - MARGIN.right);
  const y = (v) => H - mb - ((v - lo) / (hi - lo)) * (H - MARGIN.top - mb);

  el("rect", { class: "future", x: x(now), y: MARGIN.top, width: x(x1) - x(now), height: H - MARGIN.top - mb }, svg);
  el("text", { class: "axis-label", x: MARGIN.left - 6, y: 12, "text-anchor": "end" }, svg).textContent = unit;
  el("text", { class: "axis-label", x: x(now) + 6, y: 12 }, svg).textContent = "Forecast →";
  for (const t of ticks) {
    el("line", { class: "grid", x1: MARGIN.left, x2: W - MARGIN.right, y1: y(t), y2: y(t) }, svg);
    el("text", { x: MARGIN.left - 6, y: y(t) + 4, "text-anchor": "end" }, svg).textContent = t.toLocaleString("en-AU");
  }
  const dayMs = 864e5, every = (W - MARGIN.left) / ((x1 - x0) / dayMs) < 60 ? 2 : 1;
  // Each day is labelled at its midday, with Melbourne's high temperature for that day underneath (observed, then forecast).
  for (let d = new Date(Math.floor(x0 / dayMs) * dayMs), i = 0; d < x1; d = new Date(+d + dayMs), i++) {
    const mid = new Date(+d + dayMs / 2);
    if ((i % every && mid < now) || mid < x0 || mid > x1) continue;  // forecast days are always labelled
    el("text", { x: x(mid), y: H - (temp ? 20 : 6), "text-anchor": "middle" }, svg).textContent = fmtDay(d);
    const day = temp?.filter((p) => +p[0] > +d && +p[0] <= +d + dayMs && isNum(p[1])) ?? [];
    if (day.length) el("text", { class: "temp-label", x: x(mid), y: H - 5, "text-anchor": "middle" }, svg).textContent = `${Math.round(Math.max(...day.map((p) => p[1])))}°`;
  }
  el("line", { class: "now", x1: x(now), x2: x(now), y1: MARGIN.top, y2: H - mb }, svg);

  for (const band of bands) {  // a soft wash between the low and high edges, under the lines, with thin solid edges so they don't look like forecasts
    const pts = band.points.filter(inView);
    const edge = (k) => pts.map((p, i) => `${i ? "L" : "M"}${x(p[0]).toFixed(1)},${y(p[k]).toFixed(1)}`).join("");
    const bottom = [...pts].reverse().map((p) => `L${x(p[0]).toFixed(1)},${y(p[1]).toFixed(1)}`).join("");
    el("path", { class: "band", d: `${edge(2)}${bottom}Z`, fill: `var(${band.colorVar})` }, svg);
    for (const k of [1, 2]) el("path", { class: "band-edge", d: edge(k), stroke: `var(${band.colorVar})` }, svg);
  }
  for (const s of series) {
    const d = s.points.filter((p) => isNum(p[1]) && inView(p)).map((p, i) => `${i ? "L" : "M"}${x(p[0]).toFixed(1)},${y(p[1]).toFixed(1)}`).join("");
    el("path", { class: "line", d, stroke: `var(${s.colorVar})`, "stroke-width": s.width || 2, "stroke-dasharray": s.dash }, svg);
  }

  // Reading values: a crosshair, dots and a tooltip at one half-hour, driven by mouse, touch or the arrow keys.
  const cross = el("line", { class: "cross", y1: MARGIN.top, y2: H - mb, visibility: "hidden" }, svg);
  const dots = series.map((s) => el("circle", { class: "dot", r: 4, fill: `var(${s.colorVar})`, visibility: "hidden" }, svg));
  const hit = el("rect", { class: "hit", x: MARGIN.left, y: 0, width: W - MARGIN.left - MARGIN.right, height: H, fill: "transparent" }, svg);
  const tip = $("tooltip");
  let current = null;
  const hide = () => {
    if (current == null) return;
    current = null; tip.hidden = true; cross.setAttribute("visibility", "hidden");
    dots.forEach((d) => d.setAttribute("visibility", "hidden"));
  };
  const timeAt = (clientX) => {
    const box = svg.getBoundingClientRect();
    const px = (clientX - box.left) * (W / box.width);
    return new Date(Math.round((+x0 + ((px - MARGIN.left) / (W - MARGIN.left - MARGIN.right)) * (x1 - x0)) / 18e5) * 18e5);
  };
  const showAt = (t, { announce = false } = {}) => {
    t = new Date(Math.min(Math.max(+t, +x0), +x1));
    const rows = [];
    series.forEach((s, i) => {
      const p = s.points.find((q) => +q[0] === +t);
      if (!p || !isNum(p[1])) { dots[i].setAttribute("visibility", "hidden"); return; }
      dots[i].setAttribute("cx", x(p[0])); dots[i].setAttribute("cy", y(p[1])); dots[i].setAttribute("visibility", "visible");
      rows.push([s.colorVar, SHORT[s.name] ?? s.label, fmt(p[1]), false]);
    });
    for (const band of bands) {
      const b = band.points.find((q) => +q[0] === +t);
      if (b) rows.push([band.colorVar, `${band.short} range`, `${fmtMW(b[1])} – ${fmtMW(b[2])}`, true]);
    }
    const tp = temp?.find((q) => +q[0] === +t);
    if (tp && isNum(tp[1])) rows.push(["--temp", "Temperature", `${tp[1].toFixed(1)} °C`, false]);
    if (!rows.length) return hide();
    current = t;
    cross.setAttribute("x1", x(t)); cross.setAttribute("x2", x(t)); cross.setAttribute("visibility", "visible");
    tip.replaceChildren(h("strong", { text: fmtTime(t) }), ...rows.map(([c, name, v, isBand]) => {
      const key = h("span", { class: isBand ? "key band-key" : "key" });
      key.style.background = `var(${c})`;
      return h("div", { class: "row" }, key, name, h("span", { class: "val", text: v }));
    }));
    // The tooltip is hidden from screen readers; a keyboard step reads the same values out through a live region instead.
    if (announce) $("chart-readout").textContent = `${fmtTime(t)}: ${rows.map(([, name, v]) => `${name} ${v.replace(" – ", " to ")}`).join(", ")}`;
    // On a narrow screen there's no room beside the point, so the tooltip sits in the page just below the chart being read.
    const docked = host.clientWidth < 500;
    tip.classList.toggle("docked", docked);
    if (docked) {
      if (tip.previousElementSibling !== host) host.after(tip);
      tip.hidden = false;
      return;
    }
    tip.hidden = false;
    // Sit beside the point, on whichever side has more room, so the tooltip never covers the lines being read.
    const box = svg.getBoundingClientRect(), panel = tip.offsetParent.getBoundingClientRect();
    const cx = box.left - panel.left + x(t) * (box.width / W);
    const left = cx > panel.width / 2 ? cx - tip.offsetWidth - 14 : cx + 14;
    tip.style.left = `${Math.max(8, Math.min(left, panel.width - tip.offsetWidth - 8))}px`;
    tip.style.top = `${box.top - panel.top + 8}px`;
  };
  hit.addEventListener("pointermove", (ev) => showAt(timeAt(ev.clientX)));
  hit.addEventListener("pointerdown", (ev) => showAt(timeAt(ev.clientX)));  // a tap on a phone
  hit.addEventListener("pointerleave", (ev) => { if (ev.pointerType === "mouse") hide(); });  // touch keeps it until a tap elsewhere
  host.addEventListener("keydown", (ev) => {
    // Arrows step half an hour, Page Up / Page Down three hours; the first press starts from the forecast start (now).
    const step = { ArrowLeft: -18e5, ArrowRight: 18e5, PageUp: -108e5, PageDown: 108e5 }[ev.key];
    const go = (t) => { ev.preventDefault(); showAt(t, { announce: true }); };
    if (step) go(new Date(+(current ?? now) + step));
    else if (ev.key === "Home") go(x0);
    else if (ev.key === "End") go(x1);
    else if (ev.key === "Escape") hide();
  }, { signal });
  host.addEventListener("blur", hide, { signal });
  return { hide, owns: (node) => host.contains(node) || tip.contains(node) };
}

// ---- score tables ----
function scoreTable(table, scores, models, { minDays = 0, reference = "aemo", caption, notes = {} }) {
  scores = scores.filter((s) => !HIDDEN.has(s.model));
  models = models.filter((m) => !HIDDEN.has(m.name));
  const label = Object.fromEntries(models.map((m) => [m.name, nameOf(m)]));
  const by = {};
  for (const s of scores) (by[s.model] ??= {})[s.lead] = s;
  // One number per model: the average miss as a % of demand over the two days. The table is sorted by it.
  const avg = (m) => isNum(by[m]?.today?.mape) && isNum(by[m]?.tomorrow?.mape) ? (by[m].today.mape + by[m].tomorrow.mape) / 2 : Infinity;
  const days = (m) => by[m]?.today?.days ?? 0;
  const enough = (m) => days(m) >= minDays;
  const names = models.map((m) => m.name).filter((m) => by[m]);
  const ours = names.filter((m) => m !== reference && enough(m)).sort((a, b) => avg(a) - avg(b));
  const few = names.filter((m) => m !== reference && !enough(m)).sort((a, b) => avg(a) - avg(b));
  const order = [...(by[reference] ? [reference] : []), ...ours, ...few];
  const best = ours[0];
  const widest = Math.max(...order.map(avg).filter(isFinite));
  const pct = (v) => isNum(v) ? `${v.toFixed(1)}%` : "–";

  table.replaceChildren(
    h("caption", { class: "sr-only", text: caption }),
    h("thead", {}, h("tr", {},
      h("th", { scope: "col", text: "Model" }),
      h("th", { scope: "col", class: "bar-col", text: "Off by, on average" }),
      h("th", { scope: "col", class: "pct", text: "Same day" }),
      h("th", { scope: "col", class: "pct", text: "Next day" }))));
  const body = h("tbody");
  for (const m of order) {
    const r = by[m];
    const tags = [];
    if (m === reference) tags.push(h("span", { class: "tag", text: "reference, not ranked" }));
    if (m === best) tags.push(h("span", { class: "tag best", text: "best of the nine" }));
    if (m !== reference && !enough(m)) tags.push(h("span", { class: "tag", text: "too few days" }));
    if (notes[m]) tags.push(h("span", { class: "tag note-tag", text: notes[m] }));
    const bar = h("span", { class: "bar", "aria-hidden": "true" });
    if (isFinite(avg(m))) bar.style.width = `${(100 * avg(m)) / widest}%`;
    const cls = [m === best && "best", m === reference && "ref", !enough(m) && "few", FAMILY[m] === "Rule of thumb" && "minor"].filter(Boolean).join(" ");
    body.append(h("tr", { class: cls || null },
      h("th", { scope: "row" }, h("span", { class: "name", text: label[m] ?? m }), h("span", { class: "family", text: FAMILY[m] ?? "" }), ...tags),
      h("td", { class: "bar-col" }, h("span", { class: "bar-wrap" }, h("span", { class: "bar-track" }, bar), h("span", { class: "bar-val", text: pct(avg(m)) }))),
      h("td", { class: "pct", text: pct(r.today?.mape) }),
      h("td", { class: "pct", text: pct(r.tomorrow?.mape) })));
  }
  table.append(body);
  return by;
}

function updateScrollHints() {
  for (const wrap of document.querySelectorAll(".table-wrap")) {
    const scrolls = wrap.scrollWidth > wrap.clientWidth + 1;
    wrap.classList.toggle("scrolls", scrolls);
    // Focusable only when there's something to scroll, so keyboard users can scroll it without an extra stop otherwise.
    if (scrolls) wrap.tabIndex = 0; else wrap.removeAttribute("tabindex");
    const hint = wrap.nextElementSibling;
    if (hint?.classList.contains("scroll-hint")) hint.hidden = !scrolls;
  }
}

// ---- backtest panel ----
function fillFigures(bt) {
  const score = (m, l) => bt.scores.find((s) => s.model === m && s.lead === l);
  const cmp = (a, b) => (bt.comparisons || []).find((c) => c.a === a && c.b === b);
  const range = (m) => (bt.ranges || []).filter((r) => r.model === m);
  const benchmark = Math.min(...["naive_day", "naive_week", "mean_4w"].map((m) => (score(m, "today")?.mae ?? Infinity) + (score(m, "tomorrow")?.mae ?? Infinity)));
  const avgMape = (m) => isNum(score(m, "today")?.mape) && isNum(score(m, "tomorrow")?.mape) ? (score(m, "today").mape + score(m, "tomorrow").mape) / 2 : Infinity;
  const month = (m, ym) => (bt.monthly || []).find((r) => r.model === m && r.month === ym)?.mae;
  const figure = {
    avg: (m) => isFinite(avgMape(m)) ? avgMape(m).toFixed(1) : null,
    mape: (m, l) => l ? score(m, l)?.mape?.toFixed(1) : (isFinite(avgMape(m)) ? String(Math.round(avgMape(m))) : null),
    // The best benchmark's average miss: "rules of thumb by about 11% or more".
    bench: () => { const b = Math.min(...["naive_day", "naive_week", "mean_4w"].map(avgMape)); return isFinite(b) ? String(Math.round(b)) : null; },
    // How much smaller a's "vs last week" score is than b's, as a percentage.
    relcut: (a, b) => isNum(bt.relative?.[a]) && isNum(bt.relative?.[b]) ? `${round5(100 * (1 - bt.relative[a] / bt.relative[b]))}%` : null,
    // How much bigger a's average miss was than b's in one month.
    mdiff: (a, b, ym) => isNum(month(a, ym)) && isNum(month(b, ym)) ? String(round5(month(a, ym) - month(b, ym))) : null,
    cmp: (a, b, what) => { const c = cmp(a, b); return !c ? null : what === "pct" ? String(round5(c.a_better_pct)) : String(Math.round(c.mw)); },
    range: (m) => { const r = range(m); return r.length ? String(Math.round(r.reduce((t, x) => t + x.inside_pct, 0) / r.length)) : null; },
    cut: (m) => { const t = (score(m, "today")?.mae ?? NaN) + (score(m, "tomorrow")?.mae ?? NaN); return isNum(t) ? `${round5(100 * (1 - t / benchmark))}%` : null; },
  };
  for (const span of document.querySelectorAll("[data-fig]")) {
    const [kind, ...args] = span.dataset.fig.split(":");
    const v = figure[kind]?.(...args);
    if (v != null) span.textContent = v;
  }
}

function renderBacktest(bt) {
  backtest = bt;
  $("bt-start").textContent = fmtDate(bt.start);
  $("bt-end").textContent = fmtDate(bt.end);
  const by = scoreTable($("bt-table"), bt.scores, bt.models, { notes: BACKTEST_NOTES,
    caption: "Past year: average miss by model, lower is better" });
  // Say so when a model was scored on fewer half-hours than the rest (AEMO has a few unpublished runs).
  const n = (m) => (by[m]?.today?.n ?? 0) + (by[m]?.tomorrow?.n ?? 0);
  const most = Math.max(...Object.keys(by).map(n));
  const label = Object.fromEntries(bt.models.map((m) => [m.name, m.label]));
  const gaps = Object.keys(by).filter((m) => n(m) && n(m) < most)
    .map((m) => `${label[m]} is missing ${(most - n(m)).toLocaleString("en-AU")} of ${most.toLocaleString("en-AU")} half-hours, so it's scored on the rest.`);
  $("bt-gaps").textContent = gaps.join(" ");
  fillFigures(bt);
  const notes = Object.entries(RANGE_MODELS).map(([m, short]) => {
    const r = Object.fromEntries((bt.ranges || []).filter((x) => x.model === m).map((x) => [x.lead, x]));
    return r.today && r.tomorrow ? `${short}'s range held the actual demand ${r.today.inside_pct.toFixed(0)}% of the time on same-day forecasts and `
      + `${r.tomorrow.inside_pct.toFixed(0)}% on next-day ones, and was about ${fmtMW(r.today.width_mw)} wide (${fmtMW(r.tomorrow.width_mw)} next day).` : null;
  }).filter(Boolean);
  if (notes.length) $("range-note").textContent = `Likely ranges: a model's 80% range should hold the actual demand about 80% of the time. ${notes.join(" ")}`;
  const day = (s) => new Date(s).toLocaleDateString("en-AU", { day: "numeric", month: "short", year: "numeric" });
  if (bt.run) {
    const dates = bt.models.map((m) => m.run?.at).filter(Boolean).sort();
    $("bt-run").textContent = `Summary rebuilt on ${day(bt.run.at)} from commit ${bt.run.commit}; the README says how to rerun it.`
      + (dates.length ? ` Each model's forecasts were made between ${day(dates[0])} and ${day(dates.at(-1))}; the dates and commits are in results/backtest.json.` : "");
  }
  updateRangeLabels();
  updateScrollHints();
}

function rangeHeld(m) {
  const r = (backtest?.ranges || []).filter((x) => x.model === m);
  return r.length ? Math.round(r.reduce((t, x) => t + x.inside_pct, 0) / r.length) : null;
}

function updateRangeLabels() {
  for (const span of document.querySelectorAll("[data-range-label]")) {
    const m = span.dataset.rangeLabel, held = rangeHeld(m);
    span.textContent = held == null ? `${RANGE_MODELS[m]}'s likely range` : `${RANGE_MODELS[m]}'s likely range (held actual demand ${held}% of the time over the past year)`;
  }
}

// ---- forecast panel ----
function peaks(points, origin) {
  // Highest half-hour in each of the two forecast days. A half-hour belongs to the day it starts in (labels are period-ending).
  const out = [];
  for (let d = 0; d < 2; d++) {
    const start = +origin + d * 864e5, end = start + 864e5;
    const day = points.filter((p) => isNum(p[1]) && +p[0] > start && +p[0] <= end);
    if (day.length) out.push(day.reduce((a, b) => (b[1] > a[1] ? b : a)));
  }
  return out;
}

function summary(series, now, temp) {
  // The two forecasts worth quoting: AEMO's, and Timestral's (the closest of mine to AEMO so far).
  const aemo = series.find((s) => s.name === "aemo"), ai = series.find((s) => s.name === "timestral");
  const lead = aemo || ai;
  if (!lead) return null;
  const past = series[0].points.filter((p) => isNum(p[1]));
  const at = (pk) => [h("strong", { text: fmtMW(pk[1]) }), ` on ${fmtWeekday(pk[0])} around ${fmtClock(pk[0])}`];
  const theirs = peaks(lead.points, now), mine = ai && aemo ? peaks(ai.points, now) : [];
  const p = $("summary");
  p.replaceChildren(
    `${aemo ? "AEMO" : "Timestral"} expects demand to peak at `, ...at(theirs[0]), ...(theirs[1] ? [", then ", ...at(theirs[1])] : []), ".",
    mine.length === theirs.length ? ` Timestral expects ${mine.map((t) => fmtMW(t[1])).join(" and ")}.` : "",
    highs(temp, now),
    past.length ? ` For scale, the past week ran from ${fmtMW(Math.min(...past.map((q) => q[1])))} to ${fmtMW(Math.max(...past.map((q) => q[1])))}.` : "");
  p.hidden = false;
  return p.textContent;
}

// "Melbourne's high is forecast at 25° on Wed and 28° on Thu.", for anyone who can't read the labels under the chart.
function highs(temp, now) {
  const days = [0, 1].map((d) => {
    const start = +now + d * 864e5, pts = temp.filter((p) => isNum(p[1]) && +p[0] > start && +p[0] <= start + 864e5);
    return pts.length ? `${Math.round(Math.max(...pts.map((p) => p[1])))}° on ${fmtWeekday(new Date(start + 36e5))}` : null;
  }).filter(Boolean);
  return days.length ? ` Melbourne's high is forecast at ${days.join(" and ")}.` : "";
}

function metaLine(latest, now) {
  const issued = new Date(latest.issued);
  const made = issued.toLocaleString("en-AU", { ...MELB, weekday: "short", day: "numeric", month: "short", hour: "numeric", minute: "2-digit" });
  const parts = [`Forecast made ${made}, using demand data up to ${fmtTime(now)}.`];
  const offsetH = (issued - (now - 10 * 36e5)) / 36e5;  // issued minus origin, with the origin's NEM time turned into real UTC
  if (latest.late || offsetH > LATE_HOURS) parts.push("It was made late, from older data, so it isn't part of the track record.");
  const ageH = (Date.now() - issued) / 36e5;
  $("meta").classList.toggle("warn", ageH > STALE_HOURS);
  if (ageH > STALE_HOURS) parts.push(`That was ${Math.floor(ageH / 24)} day${ageH >= 48 ? "s" : ""} ago, so the nightly run may have failed and this isn't today's forecast.`);
  $("meta").textContent = parts.join(" ");
}

function renderForecast(latest) {
  const toPts = (a) => a.map(([t, v]) => [parse(t), v]);
  const now = parse(latest.origin);
  const labels = Object.fromEntries(latest.models.map((m) => [m.name, m.label]));
  const series = [{ name: "actual", label: "Actual", colorVar: "--actual", points: toPts(latest.actual), width: 2 }];
  for (const name of Object.keys(COLOURS).filter((n) => latest.forecasts[n])) {
    series.push({ name, label: NAMES[name] ?? labels[name] ?? name, colorVar: COLOURS[name], points: toPts(latest.forecasts[name]), dash: DASHES[name], width: WIDTHS[name] });
  }
  const temp = { points: toPts(latest.temp) };
  const x1 = series[1].points.at(-1)[0];
  const bands = Object.entries(RANGE_MODELS).filter(([n]) => latest.ranges?.[n]).map(([n, short]) => ({
    name: n, short, label: `${short} 80% range`, colorVar: COLOURS[n], dash: DASHES[n], points: latest.ranges[n].map(([t, lo, hi]) => [parse(t), lo, hi]) }));

  const saved = load();
  const state = {
    shown: new Set(saved?.shown?.filter((n) => series.some((s) => s.name === n)) ?? SHOWN_BY_DEFAULT),
    bands: new Set(saved?.bands ?? Object.keys(RANGE_MODELS)),
    more: false,
  };
  const persist = () => save({ shown: [...state.shown], bands: [...state.bands] });

  metaLine(latest, now);
  const takeaway = summary(series, now, temp.points);
  $("chart-status")?.remove();
  for (const id of ["howto", "controls"]) $(id).hidden = false;

  // The legend doubles as the show/hide control for each model; the less useful ones sit behind "More models".
  const legend = $("legend");
  const buttons = series.slice(1).map((s) => {
    // A non-breaking hyphen keeps "Chronos-2" from wrapping a lone "2" onto its own line.
    const b = h("button", { type: "button", "aria-pressed": String(state.shown.has(s.name)) }, h("span", { class: "tick", "aria-hidden": "true" }), lineKey(s),
      h("span", {}, ...s.label.split(/(\S*-\S*)/).filter(Boolean).map((w) => w.includes("-") ? h("span", { class: "nowrap", text: w }) : w)));
    b.addEventListener("click", () => {
      state.shown.has(s.name) ? state.shown.delete(s.name) : state.shown.add(s.name);
      persist(); sync(); draw();
    });
    return [s, h("li", { class: SHOWN_BY_DEFAULT.includes(s.name) ? null : "extra" }, b), b];
  });
  legend.replaceChildren(h("li", {}, h("span", { class: "static" }, lineKey(series[0]), "Actual")), ...buttons.map(([, li]) => li));
  const more = $("more");
  more.hidden = !buttons.some(([s]) => !SHOWN_BY_DEFAULT.includes(s.name));
  more.onclick = () => { state.more = !state.more; sync(); };
  $("reset").onclick = () => {
    state.shown = new Set(SHOWN_BY_DEFAULT); state.bands = new Set(Object.keys(RANGE_MODELS)); state.more = false;
    save(null); sync(); draw();
    $("chart-readout").textContent = "Chart reset to the default models.";
  };
  function sync() {
    for (const [s, li, b] of buttons) {
      b.setAttribute("aria-pressed", String(state.shown.has(s.name)));
      li.hidden = !state.more && !SHOWN_BY_DEFAULT.includes(s.name) && !state.shown.has(s.name);
    }
    more.textContent = state.more ? "Fewer models" : "More models";
    for (const input of $("range-toggle").querySelectorAll("input")) input.checked = state.bands.has(input.dataset.band);
  }

  // Timestral's likely range (its 10-90% quantiles), on by default.
  const toggle = $("range-toggle");
  toggle.querySelectorAll("label").forEach((l) => l.remove());
  if (bands.length) {
    toggle.hidden = false;
    for (const b of bands) {
      const input = h("input", { type: "checkbox", "data-band": b.name });
      input.addEventListener("change", () => { input.checked ? state.bands.add(b.name) : state.bands.delete(b.name); persist(); draw(); });
      toggle.append(h("label", { class: "check" }, input, h("span", { "data-range-label": b.name, text: b.short })));
    }
    updateRangeLabels();
  }
  sync();

  let charts = [];
  const draw = () => {
    // A few days of history, so the forecast gets a fair share of the width (three on a phone, four otherwise).
    const narrow = $("demand-chart").clientWidth < 500;
    const x0 = new Date(+now - (narrow ? 3 : 4) * 864e5);
    const shown = series.filter((s, i) => i === 0 || state.shown.has(s.name));
    const shownBands = bands.filter((b) => state.bands.has(b.name));
    charts.forEach((c) => c.hide());
    charts = [lineChart($("demand-chart"), shown, { x0, x1, now, unit: "MW", fmt: fmtMW, bands: shownBands, label: $("demand-chart").dataset.label,
      temp: temp.points })];
  };
  draw();
  // A tap anywhere outside the charts closes the tooltip (on touch screens it otherwise stays put), and so does Escape.
  document.addEventListener("pointerdown", (ev) => { if (!charts.some((c) => c.owns(ev.target))) charts.forEach((c) => c.hide()); });
  document.addEventListener("keydown", (ev) => { if (ev.key === "Escape") charts.forEach((c) => c.hide()); });
  let pending;
  addEventListener("resize", () => { clearTimeout(pending); pending = setTimeout(draw, 150); });

  if (latest.live_score?.length) {
    const minDays = latest.min_live_days ?? MIN_LIVE_DAYS;
    const by = scoreTable($("live-table"), latest.live_score, latest.models, { minDays,
      caption: "Live: average miss by model, lower is better" });
    if (latest.live_from) {
      $("live-from").textContent = fmtDate(latest.live_from);
      const days = Math.max(...Object.values(by).map((r) => r.today?.days ?? 0));
      $("live-days").textContent = `${days} days`;
      $("live-window").textContent = liveWindow(latest, minDays);
    }
    updateScrollHints();
  } else {
    $("live-table").closest(".table-wrap").hidden = true;
    $("live-status").textContent = "Nothing to score yet: the first forecasts are still in the future.";
  }
}

// Models join the live record on different days, so they're compared on the days they all forecast (see pipeline._shared).
function liveWindow(latest, minDays) {
  const label = Object.fromEntries(latest.models.map((m) => [m.name, SHORT[m.name] ?? m.label]));
  const byDay = {};
  for (const [m, d] of Object.entries(latest.live_since || {}).filter(([m]) => !HIDDEN.has(m))) (byDay[d] ??= []).push(label[m] ?? m);
  const days = Object.keys(byDay).sort();
  const joined = days.slice(1).map((d) => `${byDay[d].join(" and ")} from ${fmtDate(d)}`);
  return (joined.length ? `Models joined on different days (${joined.join("; ")}), so the table starts when the newest one did. ` : "")
    + `A model with under ${minDays} days of scores is greyed out and scored on its own days.`;
}

function showError(e, retry) {
  $("meta").textContent = "Couldn't load the latest forecast.";
  const status = $("chart-status") || $("demand-chart").appendChild(h("p", { class: "placeholder", id: "chart-status" }));
  const button = h("button", { type: "button", class: "retry", text: "Try again" });
  button.addEventListener("click", retry);
  status.replaceChildren("The forecast server didn't answer. It may be waking up or down for a moment. ", button);
  console.warn(e);
  $("so-what-live").hidden = true;  // it describes the live record, which can't be shown
  $("live-status").textContent = "The live track record comes from the same server, so it's unavailable too.";
  return button;
}

async function loadForecast() {
  // After "Try again" the button disappears, so put focus somewhere sensible rather than letting it drop to the page.
  const retried = document.activeElement?.classList.contains("retry");
  $("meta").textContent = "Loading the latest forecast…";
  const status = $("chart-status");
  if (status) status.textContent = "Loading…";
  if (retried) $("meta").focus();
  let latest;
  try {
    // A sleeping server can take a few seconds to wake, so try three times before giving up.
    latest = await fetchJSON(`${API}/forecast`, [0, 2000, 5000]);
  } catch (e) {
    const button = showError(e, loadForecast);
    if (retried) button.focus();
    return;
  }
  $("so-what-live").hidden = false;
  renderForecast(latest);
}

// The backtest is a file in this repo, so it shows even when the forecast server is down.
fetchJSON("results/backtest.json").then(renderBacktest).catch(() => {
  $("bt-table").closest(".table-wrap").hidden = true;
  $("bt-gaps").textContent = "The backtest results didn't load; try refreshing.";
});
loadForecast();
addEventListener("resize", updateScrollHints);
