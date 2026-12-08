// Dashboard tabs. Every number comes from our Flask API (built from the clean pipeline's outputs).
const C = Charts;
const pct = (v, d = 2) => `${Number(v).toFixed(d)}%`;
const num = (v, d = 3) => Number(v).toFixed(d);
const cache = {};

async function get(path) {
  if (!cache[path]) cache[path] = fetch(path).then(async (r) => {
    const body = await r.json();
    if (!r.ok) throw new Error(body.error || `request failed (${r.status})`);
    return body;
  });
  return cache[path];
}

// tiny DOM helper: h("div", {class: "x"}, child, "text", ...)
function h(tag, attrs = {}, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k === "class") n.className = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else n.setAttribute(k, v);
  }
  kids.flat().forEach((k) => k != null && n.append(k.nodeType ? k : document.createTextNode(String(k))));
  return n;
}
const tile = (k, v, s) => h("div", { class: "tile" }, h("div", { class: "k" }, k), h("div", { class: "v" }, v), s ? h("div", { class: "s" }, s) : null);
function card(title, note, opts = {}) {
  const body = h("div", { class: "chart" });
  const c = h("section", { class: "card" + (opts.wide ? " wide" : "") }, h("h2", {}, title), note ? h("p", { class: "note" }, note) : null, body);
  return { c, body };
}
// charts measure their width, so draw them after the card is on the page
function chartCard(grid, title, note, draw, opts) {
  const { c, body } = card(title, note, opts);
  grid.append(c);
  draw(body);
  return c;
}

// ------------------------------------------------------------------ tabs
const TABS = {
  Overview: overview, When: when, Where: where, Map: mapTab, Bikes: bikes,
  Recovery: recovery, Models: models, "Team & leakage": teamTab, Predict: predictTab, Hotspots: hotspots,
};
const nav = document.getElementById("tabs"), view = document.getElementById("view");
let current = null;

function show(name) {
  if (!TABS[name]) name = "Overview";
  current = name;
  [...nav.children].forEach((b) => b.setAttribute("aria-selected", b.textContent === name));
  if (location.hash.slice(1) !== name) history.replaceState(null, "", "#" + name);
  view.replaceChildren(h("p", { class: "intro" }, "Loading…"));
  TABS[name]().catch((e) => view.replaceChildren(h("p", { class: "error" }, "Could not load: " + e.message)));
}
Object.keys(TABS).forEach((name) => nav.append(h("button", { role: "tab", onclick: () => show(name) }, name)));
window.addEventListener("hashchange", () => show(decodeURIComponent(location.hash.slice(1))));
let resizeTimer;
window.addEventListener("resize", () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(() => current !== "Map" && show(current), 250); });
show(decodeURIComponent(location.hash.slice(1)) || "Overview");

// ------------------------------------------------------------------ Overview
async function overview() {
  const d = await get("/api/dashboard/overview"), r = await get("/api/dashboard/recovery"), k = d.kpis;
  view.replaceChildren(
    h("p", { class: "intro" }, `Every theft reported to Toronto Police from ${k.first_month} to ${k.last_month}. `
      + "We keep only reports where a victim lost a bike, and remove records where the police already had the bike, because those give the answer away."),
    h("div", { class: "tiles" },
      tile("Theft reports analysed", C.fmtInt(k.theft_reports), `of ${C.fmtInt(k.raw_records)} records in the file`),
      tile("Bikes recovered", C.fmtInt(k.recovered), `${pct(k["recovery_rate_%"])} of stolen bikes`),
      tile("Median bike cost", "$" + C.fmtInt(k.median_cost), "when a cost was given"),
      tile("Busiest month / hour", `${k.peak_month} · ${k.peak_hour}:00`, `quietest month: ${k.quietest_month}`),
      tile("Top neighbourhood", k.top_neighbourhood.replace(/ \(\d+\)$/, ""), `${C.fmtInt(k.top_neighbourhood_thefts)} thefts`),
      tile("Most common place", k.top_premises, `${k["top_premises_%"]}% of thefts`)));
  const grid = h("div", { class: "grid" });
  view.append(grid);
  chartCard(grid, "Why some records were removed: they leak the answer",
    "Recovery rate by record type (95% range). Records of bikes the police already had are 'recovered' far more often than real theft reports.",
    (b) => C.bar(b, r.by_record_type, { horizontal: true, format: (v) => pct(v, 1), valueName: "recovered",
      tableCols: ["record type", "bikes", "recovered", "rate"], tableRow: (x) => [x.label, C.fmtInt(x.n), C.fmtInt(x.k), pct(x.value)] }));
  chartCard(grid, "From the raw file to the modelling data",
    "Rows left after each cleaning rule. Every removed row keeps a written reason in the warehouse.",
    (b) => C.bar(b, d.funnel.map((f) => ({ ...f, label: f.label.replace(/^removed: /, "− "), note: `${C.fmtInt(f.removed)} removed: ${f.why}` })),
      { horizontal: true, labelWidth: 230, maxLabel: 34, valueName: "rows left", tableCols: ["step", "removed", "rows left", "recovered left", "why"],
        tableRow: (x) => [x.label, C.fmtInt(x.removed), C.fmtInt(x.value), C.fmtInt(x.recovered), x.why] }));
}

// ------------------------------------------------------------------ When
async function when() {
  const d = await get("/api/dashboard/when");
  view.replaceChildren(h("p", { class: "intro" }, "When bikes are stolen. 2026 is shown lighter because it covers January to August only."));
  const grid = h("div", { class: "grid" });
  view.append(grid);
  chartCard(grid, "Thefts per year", null, (b) => C.bar(b, d.by_year, { valueName: "thefts" }));
  chartCard(grid, "Thefts by month", "Summer is the peak season.", (b) => C.bar(b, d.by_month.map((x) => ({ ...x, label: x.label.slice(0, 3) })), { valueName: "thefts" }));
  chartCard(grid, "Thefts by day of week", null, (b) => C.bar(b, d.by_dow.map((x) => ({ ...x, label: x.label.slice(0, 3) })), { valueName: "thefts" }));
  chartCard(grid, "Thefts by hour", "Spikes at 00:00 and 12:00 are partly default times entered when the owner did not know.",
    (b) => C.bar(b, d.by_hour, { valueName: "thefts", xLabel: "hour of day" }));
  chartCard(grid, "Hour × day of week", "Darker = more thefts. After-work hours on weekdays stand out.",
    (b) => C.heatmap(b, { rows: d.hour_day.days.map((x) => x.slice(0, 3)), cols: d.hour_day.hours, values: d.hour_day.values },
      { fmtCol: (x) => String(x).padStart(2, "0") + ":00" }), { wide: true });
}

// ------------------------------------------------------------------ Where
async function where() {
  const d = await get("/api/dashboard/where");
  view.replaceChildren(h("p", { class: "intro" }, "Where bikes are stolen. Downtown neighbourhoods dominate, partly because far more bikes are parked there."));
  const grid = h("div", { class: "grid" });
  view.append(grid);
  chartCard(grid, "Top 15 neighbourhoods", null, (b) => C.bar(b, d.top_neighbourhoods, { horizontal: true, labelWidth: 210, valueName: "thefts" }));
  chartCard(grid, "Type of premises", null, (b) => C.bar(b, d.premises, { horizontal: true, valueName: "thefts" }));
  chartCard(grid, "Most common location types", null, (b) => C.bar(b, d.location_types, { horizontal: true, labelWidth: 230, valueName: "thefts" }), { wide: true });
}

// ------------------------------------------------------------------ Map
async function mapTab() {
  const p = await get("/api/dashboard/map");
  const years = [...new Set(p.year)].sort();
  const showAll = h("input", { type: "checkbox", checked: "" });
  const yearSel = h("select", {}, h("option", { value: "" }, "All years"), years.map((y) => h("option", { value: y }, y)));
  const count = h("span", { class: "pill" });
  const mapEl = h("div", { id: "map" });
  const { c } = card(`Map of ${C.fmtInt(p.lat.length)} bike thefts`,
    "Click a dot for details. Police moved each location to the nearest intersection for privacy, so dots line up along streets.", { wide: true });
  c.append(h("div", { class: "toolbar" },
    h("label", {}, showAll, " Show bikes that were not recovered"), h("label", {}, "Year ", yearSel),
    h("span", {}, h("i", { class: "dot", style: `background:${C.css("--muted")}` }), "not recovered"),
    h("span", {}, h("i", { class: "dot", style: `background:${C.css("--series-2")}` }), "recovered"), count), mapEl);
  view.replaceChildren(h("div", { class: "grid" }, c));
  if (typeof L === "undefined") { mapEl.replaceChildren(h("p", { class: "error" }, "The map library could not load (no internet?).")); return; }
  const map = L.map(mapEl, { preferCanvas: true }).setView([43.69, -79.39], 12);
  L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", { maxZoom: 19, attribution: "&copy; OpenStreetMap contributors" }).addTo(map);
  const renderer = L.canvas({ padding: 0.3 });
  let layer = null;
  function draw() {
    if (layer) layer.remove();
    layer = L.layerGroup();
    const y = yearSel.value ? Number(yearSel.value) : null;
    let n = 0;
    for (let i = 0; i < p.lat.length; i++) {
      const rec = p.recovered[i] === 1;
      if ((!rec && !showAll.checked) || (y && p.year[i] !== y)) continue;
      n++;
      const m = L.circleMarker([p.lat[i], p.lon[i]], { renderer, stroke: rec, color: "#fff", weight: 1, radius: rec ? 5.5 : 2.5,
        fillColor: rec ? C.css("--series-2") : C.css("--muted"), fillOpacity: rec ? 0.95 : 0.35 });
      m.on("click", () => L.popup().setLatLng([p.lat[i], p.lon[i]]).setContent(h("div", {},
        h("b", {}, p.hood[i]), h("br"), `${p.premises[i]} · ${p.type[i]} · ${p.year[i]}`, h("br"),
        h("b", {}, rec ? "Recovered" : "Not recovered"))).openOn(map));
      layer.addLayer(m);
    }
    layer.addTo(map);
    count.textContent = `${C.fmtInt(n)} shown`;
  }
  showAll.addEventListener("change", draw);
  yearSel.addEventListener("change", draw);
  draw();
}

// ------------------------------------------------------------------ Bikes
async function bikes() {
  const d = await get("/api/dashboard/bikes");
  view.replaceChildren(h("p", { class: "intro" }, "Which bikes are stolen. Brand names were cleaned: 1,270 spellings merged into 1,149 brands (for example GI → GIANT)."));
  const grid = h("div", { class: "grid" });
  view.append(grid);
  chartCard(grid, "Bike type (top 10)", null, (b) => C.bar(b, d.types, { horizontal: true, valueName: "thefts" }));
  chartCard(grid, "Bike cost", `Bikes with a known cost. ${C.fmtInt(d.cost_unknown)} had a cost of $0 or blank.`,
    (b) => C.bar(b, d.cost_bands, { horizontal: true, labelWidth: 120, valueName: "thefts" }));
  chartCard(grid, "Top 12 brands (cleaned)", null, (b) => C.bar(b, d.makes, { horizontal: true, valueName: "thefts" }));
  chartCard(grid, "Top 12 main colours", null, (b) => C.bar(b, d.colours, { horizontal: true, valueName: "thefts" }));
}

// ------------------------------------------------------------------ Recovery
async function recovery() {
  const r = await get("/api/dashboard/recovery");
  const ref = { value: r["overall_%"], label: `average ${pct(r["overall_%"])}` };
  const opts = (extra = {}) => ({ horizontal: true, format: (v) => pct(v), valueName: "recovered", ref,
    tableCols: ["", "bikes", "recovered", "rate", "95% range"],
    tableRow: (x) => [x.label, C.fmtInt(x.n), C.fmtInt(x.k), pct(x.value), `${pct(x.low)} – ${pct(x.high)}`], ...extra });
  view.replaceChildren(h("p", { class: "intro" },
    `Only ${pct(r["overall_%"])} of stolen bikes are recovered. Bars show the recovery rate with its 95% range: when ranges overlap, the difference may be chance.`));
  const grid = h("div", { class: "grid" });
  view.append(grid);
  chartCard(grid, "By how fast the theft was reported", "Same-day reports are recovered about twice as often: report quickly.",
    (b) => C.bar(b, r.by_report_delay, opts({ highlight: (x) => x.label === "same day" })));
  chartCard(grid, "By bike cost", "A blank or $0 cost is recovered more often, probably because the cost is filled in after the bike is found, so we do not use 'cost is missing' as a feature.",
    (b) => C.bar(b, r.by_cost, opts()));
  chartCard(grid, "By type of premises", null, (b) => C.bar(b, r.by_premises, opts()));
  chartCard(grid, "By bike type", null, (b) => C.bar(b, r.by_bike_type, opts()));
  chartCard(grid, "By year", "Recovery has fallen over time (recent bikes may also still be found later).",
    (b) => C.bar(b, r.by_year, opts({ labelWidth: 60 })), { wide: true });
}

// ------------------------------------------------------------------ Models
async function models() {
  const m = await get("/api/dashboard/models");
  const chosen = m.test.find((t) => t.model === m.chosen), base = m.test.find((t) => t.model.startsWith("always"));
  const high = m.tiers.find((t) => t.tier === "High");
  const fwd = m.forward.find((f) => f.model === m.chosen);
  const COL = { "Logistic Regression": C.css("--series-1"), "Random Forest": C.css("--series-2"), "Decision Tree": C.css("--series-3") };
  view.replaceChildren(
    h("p", { class: "callout" }, `Chosen model: ${m.chosen}. The rule was fixed BEFORE the test bikes were opened: `
      + `best cross-validated ROC-AUC, and a simpler model wins if it is within one standard error. `
      + `Trained on ${C.fmtInt(m.split.train)} bikes (${m.split.train_recovered} recovered); tested once on ${C.fmtInt(m.split.test)} unseen bikes (${m.split.test_recovered} recovered). Imbalance handled with ${m.imbalance}.`),
    h("div", { class: "tiles" },
      tile("Test ROC-AUC", num(chosen.roc_auc), `95% range ${num(chosen.low)} – ${num(chosen.high)} · random = 0.500`),
      tile("Forward in time", num(fwd.roc_auc), "learn 2014–2022, predict 2023–2026"),
      tile("High tier", `${num(high.times_average, 1)}×`, `recovered ${pct(high["rate_%"])} vs ${pct(m.test_avg ?? (chosen.cm.tp + chosen.cm.fn) / (chosen.cm.tp + chosen.cm.fn + chosen.cm.tn + chosen.cm.fp) * 100)} average`),
      tile("Accuracy is misleading", pct(base.accuracy * 100, 1), "for 'always not recovered', which finds 0 recovered bikes")));
  const grid = h("div", { class: "grid" });
  view.append(grid);

  chartCard(grid, "ROC curves on the test bikes", "Higher and further left is better. The dashed diagonal is random guessing.", (b) =>
    C.line(b, Object.entries(m.roc).map(([n, r]) => ({ name: `${n} (AUC ${num(m.test.find((t) => t.model === n).roc_auc)})`, color: COL[n], x: r.fpr, y: r.tpr })),
      { xDomain: [0, 1], yDomain: [0, 1], xLabel: "false positive rate", yLabel: "true positive rate", diagonal: "random guess", fmtX: (v) => v.toFixed(2), fmtY: (v) => v.toFixed(2) }));

  const { c: tc, body: tb } = card("Scores on the test bikes", "Flagging the top 10% of reports (cut-off frozen before the test).");
  const cols = ["model", "ROC-AUC", "95% range", "avg precision", "accuracy", "precision", "recall", "F1"];
  tb.append(h("table", {}, h("thead", {}, h("tr", {}, cols.map((x, i) => h("th", { class: i ? "num" : "" }, x)))),
    h("tbody", {}, m.test.map((t) => h("tr", { class: t.model === m.chosen ? "best" : "" },
      h("td", {}, t.model + (t.model === m.chosen ? " ★" : "")), h("td", { class: "num" }, num(t.roc_auc)),
      h("td", { class: "num" }, t.model.startsWith("always") ? "–" : `${num(t.low)}–${num(t.high)}`),
      [t.avg_precision, t.accuracy, t.precision, t.recall, t.f1].map((v) => h("td", { class: "num" }, num(v))))))));
  grid.append(tc);

  const cm = chosen.cm, tot = cm.tn + cm.fp + cm.fn + cm.tp;
  const cell = (v, cls) => h("td", { class: cls || "" }, h("b", {}, C.fmtInt(v)), h("span", {}, pct((v / tot) * 100, 1)));
  const { c: cc, body: cb } = card(`Confusion matrix: ${m.chosen}`,
    `Flagging the top 10% found ${cm.tp} of ${cm.tp + cm.fn} recovered bikes, with ${C.fmtInt(cm.fp)} false alarms.`);
  cb.append(h("table", { class: "cm" }, h("thead", {}, h("tr", {}, h("th"), h("th", {}, "Predicted: not recovered"), h("th", {}, "Predicted: recovered"))),
    h("tbody", {}, h("tr", {}, h("th", {}, "Actually not recovered"), cell(cm.tn, "hit"), cell(cm.fp)),
      h("tr", {}, h("th", {}, "Actually recovered"), cell(cm.fn), cell(cm.tp, "hit")))));
  grid.append(cc);

  chartCard(grid, "Priority tiers on the test bikes", "What a user sees. Recovery rate per tier, with its 95% range.", (b) =>
    C.bar(b, m.tiers.map((t) => ({ label: `${t.tier}`, value: t["rate_%"], low: t["low_%"], high: t["high_%"], n: t.bikes, k: t.recovered })),
      { horizontal: true, labelWidth: 80, format: (v) => pct(v), valueName: "recovered",
        tableCols: ["tier", "bikes", "recovered", "rate", "× average"], tableRow: (x) => [x.label, C.fmtInt(x.n), C.fmtInt(x.k), pct(x.value),
          num(m.tiers.find((t) => t.tier === x.label).times_average, 1)] }));

  chartCard(grid, "Is the 'chance' realistic? (calibration)", "Test bikes in 5 groups by predicted chance. On the dashed line, predicted = actual.", (b) => {
    const mx = Math.max(...m.calibration.map((x) => Math.max(x.predicted, x.actual))) * 1.15;
    C.line(b, [{ name: "actual recovery rate", color: C.css("--series-1"), markers: true, x: m.calibration.map((x) => x.predicted), y: m.calibration.map((x) => x.actual) }],
      { xDomain: [0, mx], yDomain: [0, mx], xLabel: "predicted chance (%)", yLabel: "actual (%)", diagonal: "perfect calibration", legend: true,
        fmtX: (v) => v.toFixed(2), fmtY: (v) => v.toFixed(2),
        table: { cols: ["bikes", "predicted %", "actual %"], rows: m.calibration.map((x) => [C.fmtInt(x.n), x.predicted.toFixed(2), x.actual.toFixed(2)]) } });
  });

  chartCard(grid, "Cross-validated ROC-AUC (training bikes, 5 folds × 3 repeats)", "Bars show ± one standard error. Logistic Regression is within one SE of the best, so the simpler model wins.",
    (b) => C.bar(b, m.cv, { horizontal: true, labelWidth: 150, format: (v) => num(v), valueName: "CV ROC-AUC", highlight: (x) => x.label === m.chosen }));
  chartCard(grid, "What drives the prediction", "Drop in test ROC-AUC when a feature is shuffled (permutation importance).",
    (b) => C.bar(b, m.importance, { horizontal: true, labelWidth: 150, format: (v) => num(v), valueName: "ROC-AUC drop" }));

  if (m.learning_curve) chartCard(grid, "Would more data help? (learning curve)", "Training bikes only. Still rising slowly: all bikes would add about 0.01.", (b) =>
    C.line(b, [{ name: m.chosen, color: C.css("--series-1"), markers: true, x: m.learning_curve.map((x) => x.train_bikes), y: m.learning_curve.map((x) => x.roc_auc) }],
      { xDomain: [0, Math.ceil(Math.max(...m.learning_curve.map((x) => x.train_bikes)) / 5000) * 5000], yDomain: [0.55, 0.7], xLabel: "training bikes",
        yLabel: "ROC-AUC", legend: true, fmtX: (v) => C.fmtInt(v), fmtY: (v) => v.toFixed(3),
        table: { cols: ["share", "bikes", "recovered", "ROC-AUC"], rows: m.learning_curve.map((x) => [`${x.fraction * 100}%`, C.fmtInt(x.train_bikes), C.fmtInt(x.train_recovered), num(x.roc_auc)]) } }));

  const { c: ic, body: ib } = card("How the class imbalance was handled (training bikes, cross-validated)",
    "Only 0.7% of bikes are recovered. With no handling the models flag nobody at the usual 0.5 cut-off.", { wide: true });
  ib.append(h("table", {}, h("thead", {}, h("tr", {}, ["strategy", "model", "ROC-AUC", "avg precision", "recall at 0.5", "flagged at 0.5"].map((x, i) => h("th", { class: i > 1 ? "num" : "" }, x)))),
    h("tbody", {}, m.imbalance_table.map((r) => h("tr", { class: r.strategy === m.imbalance ? "best" : "" },
      h("td", {}, r.strategy + (r.strategy === m.imbalance ? " ★" : "")), h("td", {}, r.model), h("td", { class: "num" }, num(r.roc_auc)),
      h("td", { class: "num" }, num(r.avg_precision, 4)), h("td", { class: "num" }, pct(r["recall_at_0.5"] * 100, 0)), h("td", { class: "num" }, pct(r["flagged_at_0.5_%"], 1)))))));
  grid.append(ic);
}

// ------------------------------------------------------------------ Team & leakage
// a plain table: cols = [{name, num?}], rows = arrays; boldRow(row) marks a row
function simpleTable(cols, rows, boldRow) {
  return h("table", {}, h("thead", {}, h("tr", {}, cols.map((c) => h("th", { class: c.num ? "num" : "" }, c.name)))),
    h("tbody", {}, rows.map((r, i) => h("tr", { class: boldRow && boldRow(r, i) ? "best" : "" },
      r.map((v, j) => h("td", { class: cols[j].num ? "num" : "" }, v == null ? "–" : v))))));
}

async function teamTab() {
  const t = await get("/api/dashboard/team");
  const [team, clean] = t.pipelines;
  const lt = Object.fromEntries(t.our_leak_test.map((r) => [r.model, r]));
  const rf = lt["Random Forest"], lr = lt["Logistic Regression"];
  const name = (r) => `${r.person} · ${r.model}`;

  view.replaceChildren(
    h("p", { class: "callout" }, "Leakage means the model gets a clue it would never have in real life. The police file has some records "
      + "made after the bike was already found (found property, arrests). Those are 'recovered' far more often, so a model trained "
      + "and tested on them looks better than it really is. A real victim's report never has that clue."),
    h("div", { class: "tiles" },
      tile("Real theft reports", pct(clean["rate_%"]), "recovered: the honest base rate"),
      tile("Found-property rows", pct(team.found_recovered / team.found_rows * 100, 1), `recovered (${team.found_rows} rows the team pipeline keeps)`),
      tile("Police-initiated rows", pct(team.police_recovered / team.police_rows * 100, 1), `recovered (${team.police_rows} rows the team pipeline keeps)`),
      tile("Our leak test (Random Forest)", `${num(rf.clean)} → ${num(rf.with_leak)}`, "adding the leaky rows to our clean data")));

  const grid = h("div", { class: "grid" });
  view.append(grid);

  const honest = t.benchmark.filter((r) => r.honest != null).slice().sort((a, b) => b.honest - a.honest);
  chartCard(grid, "Honest score per model (theft reports only)",
    "Shared benchmark: every model run through the same pipeline with the leaky rows removed, 5 seeds. Mahlia's models highlighted.",
    (b) => C.bar(b, honest.map((r) => ({ ...r, label: name(r), value: r.honest })),
      { horizontal: true, labelWidth: 220, maxLabel: 34, format: (v) => num(v), valueName: "honest ROC-AUC",
        ref: { value: 0.5, label: "0.500 = random guessing" }, highlight: (x) => x.person === "Mahlia",
        tableCols: ["model", "honest ROC-AUC", "all rows (leaky)"], tableRow: (x) => [x.label, num(x.honest), num(x.all_rows)] }));

  const proof = [
    { label: "Random Forest · clean data", value: rf.clean }, { label: "Random Forest · + leaky rows", value: rf.with_leak },
    { label: "Random Forest · + leaky, real thefts", value: rf.with_leak_real_thefts },
    { label: "Logistic Reg. · clean data", value: lr.clean }, { label: "Logistic Reg. · + leaky rows", value: lr.with_leak },
    { label: "Logistic Reg. · + leaky, real thefts", value: lr.with_leak_real_thefts }];
  chartCard(grid, "Proof: our own model with and without the leaky rows",
    "Cross-validated ROC-AUC on our training bikes (5 folds × 3). Adding the found and police rows lifts our Random Forest "
    + "to the team's 0.73. Scored on real thefts only, most of the gain disappears.",
    (b) => C.bar(b, proof, { horizontal: true, labelWidth: 230, maxLabel: 36, format: (v) => num(v), valueName: "CV ROC-AUC",
      ref: { value: 0.5, label: "0.500 = random guessing" }, highlight: (x) => x.label.includes("+ leaky rows") }));

  const { c: bc, body: bb } = card("Reported score vs honest score",
    "'Own folder' is what each person reported from their own code. If it is well above the honest score, the leak was in their data. "
    + "The AUC drop shows how much a model gains WHEN given leaky rows (flexible models gain most), not whose code leaks.", { wide: true });
  bb.append(simpleTable(
    [{ name: "person" }, { name: "model" }, { name: "own folder", num: true }, { name: "all rows (leaky)", num: true },
      { name: "honest", num: true }, { name: "own − honest", num: true }, { name: "AUC drop", num: true }],
    t.benchmark.map((r) => [r.person, r.model, num(r.own), r.all_rows == null ? null : num(r.all_rows), r.honest == null ? null : num(r.honest),
      r.honest == null ? null : (r.own - r.honest >= 0 ? "+" : "−") + num(Math.abs(r.own - r.honest)), num(r.drop)]),
    (r) => r[0] === "Mahlia"));
  grid.append(bc);

  const { c: kc, body: kb } = card("Types of leakage in each person's current code", t.sources.leak_types, { wide: true });
  kb.append(simpleTable([{ name: "check" }, ...t.leak_types.people.map((p) => ({ name: p }))],
    [...t.leak_types.rows.map((r) => [r.type, ...r.values]), ["Leakage left", ...t.leak_types.left]],
    (r) => r[0] === "Leakage left"));
  grid.append(kc);

  const { c: pc, body: pb } = card("Why the column fix is not enough: rows each pipeline keeps",
    "The team code drops the PRIMARY_OFFENCE column, so the model cannot read the code, but the found and police ROWS stay in. "
    + "Counted on the raw police file (outcome known).", { wide: true });
  pb.append(simpleTable(
    [{ name: "pipeline" }, { name: "rows", num: true }, { name: "recovered", num: true }, { name: "recovered %", num: true },
      { name: "found rows (recovered)", num: true }, { name: "police rows (recovered)", num: true }],
    t.pipelines.map((p) => [p.pipeline, C.fmtInt(p.rows), C.fmtInt(p.recovered), pct(p["rate_%"]),
      `${C.fmtInt(p.found_rows)} (${p.found_recovered})`, `${C.fmtInt(p.police_rows)} (${p.police_recovered})`])));
  pb.append(h("p", { class: "note" }, "Fix: keep only offences starting with THEFT, B&E or ROBBERY before training. Then every model scores about 0.60–0.64."));
  grid.append(pc);

  const { c: cc, body: cb } = card("Who brought what", "Each part of the honest result came from someone on the team.", { wide: true });
  cb.append(simpleTable([{ name: "person" }, { name: "contribution" }], t.credits.map((r) => [r.person, r.idea])));
  cb.append(h("p", { class: "note" }, `Sources: ${t.sources.benchmark} ${t.sources.drop}`));
  grid.append(cc);
}

// ------------------------------------------------------------------ Predict
// police colour codes -> readable names for the dropdown (the code is still what is sent to the API)
const COLOUR_CODES = { BLK: "Black", GRY: "Grey", BLU: "Blue", WHI: "White", RED: "Red", SIL: "Silver", ONG: "Orange",
  GRN: "Green", PLE: "Purple", DBL: "Dark blue", YEL: "Yellow", LBL: "Light blue", DGR: "Dark grey", LGR: "Light grey",
  OTH: "Other", TRQ: "Turquoise", BRN: "Brown", MRN: "Maroon", PNK: "Pink", BGE: "Beige", GLD: "Gold" };
function colourName(code) {
  const parts = (code.match(/.{3}/g) || [code]).map((p) => COLOUR_CODES[p]);
  return parts.every(Boolean) ? `${parts.join(" / ")} (${code})` : code;
}

async function predictTab() {
  const o = await get("/api/options");
  const LABELS = { BIKE_TYPE: "Bike type", BIKE_MAKE: "Brand", BIKE_COLOUR: "Colour code", BIKE_COST: "Cost ($)",
    BIKE_SPEED: "Gears (or km/h for e-bikes)", OCC_YEAR: "Year", OCC_MONTH: "Month", OCC_DOW: "Day of week", OCC_HOUR: "Hour (0–23)",
    REPORT_DELAY_DAYS: "Days until reported", PREMISES_TYPE: "Type of premises", LOCATION_TYPE: "Location type",
    DIVISION: "Police division", NEIGHBOURHOOD_158: "Neighbourhood" };
  const SHOW = ["BIKE_TYPE", "BIKE_MAKE", "BIKE_COLOUR", "BIKE_COST", "BIKE_SPEED", "OCC_YEAR", "OCC_MONTH", "OCC_DOW", "OCC_HOUR",
    "REPORT_DELAY_DAYS", "PREMISES_TYPE", "LOCATION_TYPE", "NEIGHBOURHOOD_158"];
  const form = h("form", { class: "predict" });
  SHOW.forEach((f) => {
    let input;
    if (o.numbers[f]) input = h("input", { name: f, type: "number", step: "any", min: o.numbers[f][0], max: o.numbers[f][1] });
    else if (f === "BIKE_MAKE") input = h("input", { name: f, list: "makes", placeholder: "e.g. GIANT" });
    else input = h("select", { name: f }, h("option", { value: "" }, "Unknown"),
      (o.choices[f] || []).map((v) => h("option", { value: v }, f === "BIKE_COLOUR" ? colourName(v) : v)));
    form.append(h("label", {}, LABELS[f] || f, input));
  });
  form.append(h("datalist", { id: "makes" }, (o.choices.BIKE_MAKE || []).map((v) => h("option", { value: v }))));
  const out = h("div", {}, h("p", { class: "note" }, "Fill in what you know (every field is optional) and press Predict."));
  const fill = () => { form.BIKE_TYPE.value = "RG"; form.BIKE_MAKE.value = "GIANT"; form.BIKE_COST.value = 800; form.OCC_YEAR.value = 2026;
    form.OCC_MONTH.value = "June"; form.OCC_DOW.value = "Monday"; form.OCC_HOUR.value = 18; form.REPORT_DELAY_DAYS.value = 0; form.PREMISES_TYPE.value = "Outside"; };
  form.append(h("div", { class: "actions" }, h("button", { class: "primary", type: "submit" }, "Predict"),
    h("button", { class: "ghost", type: "button", onclick: fill }, "Fill an example"),
    h("button", { class: "ghost", type: "reset", onclick: () => out.replaceChildren() }, "Clear")));
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const report = {};
    for (const [k, v] of new FormData(form)) if (v !== "") report[k] = v;
    out.replaceChildren(h("p", { class: "note" }, "Asking the model…"));
    try {
      const r = await fetch("/api/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(report) });
      const d = await r.json();
      if (!r.ok) { out.replaceChildren(h("p", { class: "error" }, (d.details || [d.error]).join("; "))); return; }
      const m = await get("/api/dashboard/models");
      out.replaceChildren(
        h("div", { class: "k note" }, "Priority tier"),
        h("div", { class: "result-tier" + (d.priority_tier === "High" ? " high" : "") }, d.priority_tier),
        h("p", {}, `Chance of recovery: ${pct(d["chance_of_recovery_%"])} (the average stolen bike: ${pct(d["average_stolen_bike_%"])}), `,
          h("b", {}, `${d.times_the_average_bike}× the average`), "."),
        h("p", { class: "note" }, d.tier_track_record + "."),
        h("div", { class: "chart", id: "tierchart" }),
        h("p", { class: "note" }, "Recovery is rare for every bike: use the tier to compare cases, not as a promise. Reporting the same day helps most."),
        h("p", { class: "note" }, `Fields used: ${d.fields_used.join(", ") || "none"}.`));
      C.bar(document.getElementById("tierchart"), m.tiers.map((t) => ({ label: t.tier, value: t["rate_%"], low: t["low_%"], high: t["high_%"], n: t.bikes, k: t.recovered })),
        { horizontal: true, labelWidth: 80, format: (v) => pct(v), valueName: "recovered (test bikes)", highlight: (x) => x.label === d.priority_tier });
    } catch (err) { out.replaceChildren(h("p", { class: "error" }, "Could not reach the API.")); }
  });
  const left = card("Describe the stolen bike", "The model only uses facts known when the theft is reported.");
  left.body.append(form);
  const right = card("Prediction", null);
  right.body.append(out);
  view.replaceChildren(h("div", { class: "grid" }, left.c, right.c));
}

// ------------------------------------------------------------------ Hotspots
async function hotspots() {
  const d = await get("/api/dashboard/hotspots"), w = await get("/api/dashboard/when");
  const t = d.test;
  view.replaceChildren(
    h("p", { class: "callout" }, `Model B forecasts how many bikes will be stolen in each neighbourhood next month (${d.model}). `
      + "It learns from every theft (not only the 290 recoveries) and uses only earlier months, so it is far more predictable than recovery."),
    h("div", { class: "tiles" },
      tile("Thefts caught by the top 10%", pct(t["hotspot capture"] * 100, 0), `of each month's thefts (random 10%, best possible ${pct(t["best possible capture"] * 100, 0)})`),
      tile("Average error", num(t.MAE, 2), "thefts per neighbourhood per month"),
      tile("Forecast month", d.month, "the month after the data ends"),
      tile("Tested on", "2023 – Aug 2026", "44 sealed months, opened once")));
  const grid = h("div", { class: "grid" });
  view.append(grid);
  const top = d.forecast.slice(0, 15).map((r) => ({ label: r.NEIGHBOURHOOD.replace(/ \(\d+\)$/, ""), value: r.forecast,
    note: `last 12 months: ${r.avg_last_12_months.toFixed(1)}/month · ${r.risk_level}` }));
  chartCard(grid, `Top 15 forecast hotspots, ${d.month}`, "Forecast number of reported thefts. More bikes parked means more thefts, so this is not risk per bike.",
    (b) => C.bar(b, top, { horizontal: true, labelWidth: 230, format: (v) => v.toFixed(1), valueName: "forecast thefts" }));
  chartCard(grid, "When to be most careful", "Thefts by hour and weekday, all years. Darker = more.",
    (b) => C.heatmap(b, { rows: w.hour_day.days.map((x) => x.slice(0, 3)), cols: w.hour_day.hours, values: w.hour_day.values },
      { fmtCol: (x) => String(x).padStart(2, "0") + ":00" }));
  const { c, body } = card("Forecast for every neighbourhood", null, { wide: true });
  const q = h("input", { type: "search", placeholder: "Search neighbourhood…", style: "padding:6px 9px;border:1px solid #cfcfcf;border-radius:6px;font:inherit;margin-bottom:8px" });
  const tbody = h("tbody");
  const render = () => tbody.replaceChildren(...d.forecast.filter((r) => r.NEIGHBOURHOOD.toLowerCase().includes(q.value.toLowerCase()))
    .map((r) => h("tr", {}, h("td", { class: "num" }, r.rank), h("td", {}, r.NEIGHBOURHOOD), h("td", { class: "num" }, r.forecast.toFixed(1)),
      h("td", { class: "num" }, r.avg_last_12_months.toFixed(1)), h("td", { class: "num" }, r.same_month_last_year ?? "–"), h("td", {}, r.risk_level))));
  q.addEventListener("input", render);
  render();
  body.append(q, h("div", { style: "max-height:420px;overflow:auto" }, h("table", {},
    h("thead", {}, h("tr", {}, ["rank", "neighbourhood", "forecast", "avg / month (last 12)", "same month last year", "level"]
      .map((x, i) => h("th", { class: [0, 2, 3, 4].includes(i) ? "num" : "" }, x)))), tbody)),
    h("p", { class: "note" }, h("a", { href: "/maps/hotspots", target: "_blank", rel: "noopener" }, "Open the hotspot map")));
  grid.append(c);
}
