// Small SVG chart helpers for the dashboard (no libraries).
// Every chart: thin marks, recessive grid, hover tooltip, and a "Show as table" view underneath.
const Charts = (() => {
  const NS = "http://www.w3.org/2000/svg";
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const fmtInt = (v) => Math.round(v).toLocaleString("en-CA");

  // ---------- tooltip (one for the whole page)
  const tip = document.createElement("div");
  tip.className = "tip";
  tip.hidden = true;
  document.body.appendChild(tip);
  function showTip(evt, lines) {
    tip.replaceChildren(...lines.map((l, i) => {
      const d = document.createElement("div");
      d.textContent = l;
      if (i === 0) d.className = "tip-title";
      return d;
    }));
    tip.hidden = false;
    const pad = 14, w = tip.offsetWidth, h = tip.offsetHeight;
    let x = evt.clientX + pad, y = evt.clientY + pad;
    if (x + w > window.innerWidth - 8) x = evt.clientX - w - pad;
    if (y + h > window.innerHeight - 8) y = evt.clientY - h - pad;
    tip.style.left = x + "px";
    tip.style.top = y + "px";
  }
  const hideTip = () => { tip.hidden = true; };

  function el(tag, attrs = {}, parent) {
    const n = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    if (parent) parent.appendChild(n);
    return n;
  }
  function text(parent, x, y, s, attrs = {}) {
    const t = el("text", { x, y, ...attrs }, parent);
    t.textContent = s;
    return t;
  }
  function niceMax(v) {
    if (v <= 0) return 1;
    const p = Math.pow(10, Math.floor(Math.log10(v)));
    for (const m of [1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]) if (m * p >= v) return m * p;
    return 10 * p;
  }
  function ticks(max, n = 4) { return Array.from({ length: n + 1 }, (_, i) => (max * i) / n); }

  // ---------- table view under a chart
  function tableView(host, columns, rows) {
    const det = document.createElement("details");
    det.className = "table-view";
    const sum = document.createElement("summary");
    sum.textContent = "Show as table";
    const table = document.createElement("table");
    const head = table.createTHead().insertRow();
    columns.forEach((c) => { const th = document.createElement("th"); th.textContent = c; head.appendChild(th); });
    const body = table.createTBody();
    rows.forEach((r) => { const tr = body.insertRow(); r.forEach((v) => { tr.insertCell().textContent = v; }); });
    det.append(sum, table);
    host.appendChild(det);
  }

  function frame(host, height) {
    host.replaceChildren();
    const width = Math.max(host.clientWidth, 280);
    const svg = el("svg", { viewBox: `0 0 ${width} ${height}`, width: "100%", height, role: "img" }, host);
    return { svg, width };
  }

  // ---------- bar chart (vertical or horizontal), optional 95% interval whiskers + reference line
  // data: [{label, value, low?, high?, note?}], opts: {horizontal, color, format, ref:{value,label}, height,
  //        valueName, highlight(label)->bool, tableCols, tableRow(d)}
  function bar(host, data, opts = {}) {
    const fmt = opts.format || fmtInt;
    const color = opts.color || css("--series-1");
    const hasCI = data.some((d) => d.high != null);
    const maxV = niceMax(Math.max(...data.map((d) => (hasCI ? d.high ?? d.value : d.value)), opts.ref ? opts.ref.value : 0));
    const ink2 = css("--text-secondary"), grid = css("--grid"), axis = css("--axis");

    if (opts.horizontal) {
      const rowH = 26, labelW = opts.labelWidth || 170, top = 8, bottom = 26;
      const height = top + bottom + rowH * data.length;
      const { svg, width } = frame(host, height);
      const x0 = labelW, x1 = width - 56, sx = (v) => x0 + ((x1 - x0) * v) / maxV;
      ticks(maxV).forEach((t) => {
        el("line", { x1: sx(t), x2: sx(t), y1: top, y2: height - bottom, stroke: grid }, svg);
        text(svg, sx(t), height - 8, fmt(t), { "text-anchor": "middle", class: "tick" });
      });
      data.forEach((d, i) => {
        const y = top + i * rowH, cy = y + rowH / 2, hl = opts.highlight && opts.highlight(d);
        text(svg, x0 - 8, cy + 4, d.label.length > (opts.maxLabel || 26) ? d.label.slice(0, (opts.maxLabel || 26) - 1) + "…" : d.label,
             { "text-anchor": "end", class: "cat" + (hl ? " cat-hl" : "") });
        const w = Math.max(sx(d.value) - x0, 1.5);
        el("rect", { x: x0, y: cy - 8, width: w, height: 16, rx: 3, fill: hl ? css("--series-2") : color }, svg);
        if (d.high != null) {
          el("line", { x1: sx(d.low), x2: sx(d.high), y1: cy, y2: cy, stroke: css("--text-primary"), "stroke-width": 1.5 }, svg);
          [d.low, d.high].forEach((v) => el("line", { x1: sx(v), x2: sx(v), y1: cy - 4, y2: cy + 4, stroke: css("--text-primary"), "stroke-width": 1.5 }, svg));
        }
        text(svg, (d.high != null ? sx(d.high) : sx(d.value)) + 6, cy + 4, fmt(d.value), { class: "val" });
        const hit = el("rect", { x: 0, y, width, height: rowH, fill: "transparent" }, svg);
        hit.addEventListener("mousemove", (e) => showTip(e, tipLines(d, fmt, opts)));
        hit.addEventListener("mouseleave", hideTip);
      });
      el("line", { x1: x0, x2: x0, y1: top, y2: height - bottom, stroke: axis }, svg);
      if (opts.ref) {
        el("line", { x1: sx(opts.ref.value), x2: sx(opts.ref.value), y1: top, y2: height - bottom, stroke: ink2,
                     "stroke-dasharray": "4 3", "stroke-width": 1.5 }, svg);
      }
    } else {
      const height = opts.height || 260, left = 52, right = 10, top = 14, bottom = 44;
      const { svg, width } = frame(host, height);
      const y0 = height - bottom, sy = (v) => y0 - ((y0 - top) * v) / maxV;
      const band = (width - left - right) / data.length, bw = Math.min(band * 0.72, 46);
      ticks(maxV).forEach((t) => {
        el("line", { x1: left, x2: width - right, y1: sy(t), y2: sy(t), stroke: grid }, svg);
        text(svg, left - 6, sy(t) + 4, fmt(t), { "text-anchor": "end", class: "tick" });
      });
      const every = Math.ceil(data.length / Math.max(1, Math.floor((width - left) / 46)));
      data.forEach((d, i) => {
        const cx = left + band * i + band / 2, hl = opts.highlight && opts.highlight(d);
        const h = Math.max(y0 - sy(d.value), 1.5);
        el("rect", { x: cx - bw / 2, y: y0 - h, width: bw, height: h, rx: 3,
                     fill: hl ? css("--series-2") : color, "fill-opacity": d.partial ? 0.45 : 1 }, svg);
        if (d.high != null) {
          el("line", { x1: cx, x2: cx, y1: sy(d.low), y2: sy(d.high), stroke: css("--text-primary"), "stroke-width": 1.5 }, svg);
          [d.low, d.high].forEach((v) => el("line", { x1: cx - 4, x2: cx + 4, y1: sy(v), y2: sy(v), stroke: css("--text-primary"), "stroke-width": 1.5 }, svg));
        }
        if (i % every === 0) text(svg, cx, y0 + 16, d.label, { "text-anchor": "middle", class: "cat" + (hl ? " cat-hl" : "") });
        const hit = el("rect", { x: cx - band / 2, y: top, width: band, height: y0 - top, fill: "transparent" }, svg);
        hit.addEventListener("mousemove", (e) => showTip(e, tipLines(d, fmt, opts)));
        hit.addEventListener("mouseleave", hideTip);
      });
      el("line", { x1: left, x2: width - right, y1: y0, y2: y0, stroke: axis }, svg);
      if (opts.ref) {
        el("line", { x1: left, x2: width - right, y1: sy(opts.ref.value), y2: sy(opts.ref.value), stroke: ink2,
                     "stroke-dasharray": "4 3", "stroke-width": 1.5 }, svg);
        text(svg, width - right, sy(opts.ref.value) - 5, opts.ref.label, { "text-anchor": "end", class: "tick" });
      }
      if (opts.xLabel) text(svg, (left + width - right) / 2, height - 6, opts.xLabel, { "text-anchor": "middle", class: "tick" });
    }
    if (opts.ref && opts.horizontal) {
      const p = document.createElement("p");
      p.className = "ref-note";
      p.textContent = `Dashed line: ${opts.ref.label}`;
      host.appendChild(p);
    }
    tableView(host, opts.tableCols || ["", opts.valueName || "value"],
              data.map((d) => (opts.tableRow ? opts.tableRow(d) : [d.label, fmt(d.value)])));
  }

  function tipLines(d, fmt, opts) {
    const lines = [d.label, `${opts.valueName || "value"}: ${fmt(d.value)}`];
    if (d.high != null) lines.push(`95% range: ${fmt(d.low)} – ${fmt(d.high)}`);
    if (d.n != null) lines.push(`${fmtInt(d.k)} recovered of ${fmtInt(d.n)} bikes`);
    if (d.note) lines.push(d.note);
    return lines;
  }

  // ---------- line chart: series [{name, color, x:[], y:[]}], opts {xDomain, yDomain, xLabel, yLabel, diagonal, fmtX, fmtY, height}
  function line(host, series, opts = {}) {
    const height = opts.height || 300, left = 52, right = 28, top = 14, bottom = 44;
    const { svg, width } = frame(host, height);
    const [xa, xb] = opts.xDomain, [ya, yb] = opts.yDomain;
    const sx = (v) => left + ((width - left - right) * (v - xa)) / (xb - xa);
    const sy = (v) => height - bottom - ((height - bottom - top) * (v - ya)) / (yb - ya);
    const fx = opts.fmtX || ((v) => v.toFixed(1)), fy = opts.fmtY || ((v) => v.toFixed(1));
    const grid = css("--grid"), ink2 = css("--text-secondary");
    ticks(yb - ya).forEach((t) => {
      const v = ya + t;
      el("line", { x1: left, x2: width - right, y1: sy(v), y2: sy(v), stroke: grid }, svg);
      text(svg, left - 6, sy(v) + 4, fy(v), { "text-anchor": "end", class: "tick" });
    });
    ticks(xb - xa).forEach((t) => text(svg, sx(xa + t), height - bottom + 16, fx(xa + t), { "text-anchor": "middle", class: "tick" }));
    el("line", { x1: left, x2: width - right, y1: height - bottom, y2: height - bottom, stroke: css("--axis") }, svg);
    if (opts.diagonal) {
      el("line", { x1: sx(xa), y1: sy(ya), x2: sx(xb), y2: sy(yb), stroke: ink2, "stroke-dasharray": "4 3", "stroke-width": 1.5 }, svg);
    }
    series.forEach((s) => {
      const d = s.x.map((x, i) => `${i ? "L" : "M"}${sx(x).toFixed(1)},${sy(s.y[i]).toFixed(1)}`).join("");
      el("path", { d, fill: "none", stroke: s.color, "stroke-width": 2, "stroke-linejoin": "round" }, svg);
      if (s.markers) s.x.forEach((x, i) => el("circle", { cx: sx(x), cy: sy(s.y[i]), r: 4.5, fill: s.color,
                                                         stroke: css("--surface-1"), "stroke-width": 2 }, svg));
    });
    if (opts.xLabel) text(svg, (left + width - right) / 2, height - 8, opts.xLabel, { "text-anchor": "middle", class: "tick" });
    if (opts.yLabel) text(svg, 12, (top + height - bottom) / 2, opts.yLabel,
                          { "text-anchor": "middle", class: "tick", transform: `rotate(-90 12 ${(top + height - bottom) / 2})` });
    // crosshair + tooltip: nearest point of every series at the pointer's x
    const cross = el("line", { y1: top, y2: height - bottom, stroke: ink2, "stroke-width": 1, visibility: "hidden" }, svg);
    const hit = el("rect", { x: left, y: top, width: width - left - right, height: height - bottom - top, fill: "transparent" }, svg);
    hit.addEventListener("mousemove", (e) => {
      const r = svg.getBoundingClientRect();
      const xv = xa + ((e.clientX - r.left) * (width / r.width) - left) / (width - left - right) * (xb - xa);
      cross.setAttribute("x1", sx(xv)); cross.setAttribute("x2", sx(xv)); cross.setAttribute("visibility", "visible");
      const lines = [`${opts.xLabel || "x"}: ${fx(xv)}`];
      series.forEach((s) => {
        let best = 0;
        s.x.forEach((x, i) => { if (Math.abs(x - xv) < Math.abs(s.x[best] - xv)) best = i; });
        lines.push(`${s.name}: ${fy(s.y[best])}`);
      });
      showTip(e, lines);
    });
    hit.addEventListener("mouseleave", () => { hideTip(); cross.setAttribute("visibility", "hidden"); });
    if (series.length > 1 || opts.legend) legend(host, series.map((s) => [s.name, s.color]).concat(opts.diagonal ? [[opts.diagonal, null]] : []));
    if (opts.table) tableView(host, opts.table.cols, opts.table.rows);
  }

  function legend(host, items) {
    const box = document.createElement("div");
    box.className = "legend";
    items.forEach(([name, color]) => {
      const s = document.createElement("span");
      const sw = document.createElement("i");
      if (color) sw.style.background = color; else sw.className = "dash";
      s.append(sw, document.createTextNode(name));
      box.appendChild(s);
    });
    host.appendChild(box);
  }

  // ---------- heatmap: rows x cols with a single-hue sequential ramp
  function heatmap(host, { rows, cols, values }, opts = {}) {
    const left = 92, top = 8, bottom = 30, cellH = 24;
    const height = top + bottom + cellH * rows.length;
    const { svg, width } = frame(host, height);
    const cellW = (width - left - 8) / cols.length;
    const ramp = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"];
    const flat = values.flat(), lo = Math.min(...flat), hi = Math.max(...flat);
    const total = flat.reduce((a, b) => a + b, 0), avg = total / flat.length;
    rows.forEach((r, i) => {
      text(svg, left - 8, top + i * cellH + cellH / 2 + 4, r, { "text-anchor": "end", class: "cat" });
      cols.forEach((cname, j) => {
        const v = values[i][j], k = Math.min(Math.floor(((v - lo) / (hi - lo || 1)) * ramp.length), ramp.length - 1);
        const cell = el("rect", { x: left + j * cellW + 1, y: top + i * cellH + 1, width: cellW - 2, height: cellH - 2,
                                  rx: 2, fill: ramp[k] }, svg);
        cell.addEventListener("mousemove", (e) => showTip(e, [`${r} ${opts.fmtCol ? opts.fmtCol(cname) : cname}`,
          `${fmtInt(v)} thefts`, `${(v / avg).toFixed(1)}× the average hour`]));
        cell.addEventListener("mouseleave", hideTip);
      });
    });
    cols.forEach((cname, j) => { if (j % 3 === 0) text(svg, left + j * cellW + cellW / 2, height - 10, opts.fmtCol ? opts.fmtCol(cname) : cname, { "text-anchor": "middle", class: "tick" }); });
    const lg = document.createElement("div");
    lg.className = "ramp-legend";
    lg.append(document.createTextNode(`fewer (${fmtInt(lo)})`));
    ramp.forEach((c) => { const i = document.createElement("i"); i.style.background = c; lg.appendChild(i); });
    lg.append(document.createTextNode(`more (${fmtInt(hi)})`));
    host.appendChild(lg);
    tableView(host, ["day", ...cols.map((x) => (opts.fmtCol ? opts.fmtCol(x) : x))], rows.map((r, i) => [r, ...values[i].map(fmtInt)]));
  }

  return { bar, line, heatmap, legend, tableView, fmtInt, css, showTip, hideTip };
})();
