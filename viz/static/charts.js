// SVG chart helpers: a multi-series line chart with a crosshair tooltip, horizontal bars, and the
// training-history chart. Colors are CSS custom properties (e.g. "var(--s1)") and follow the theme.

const SVGNS = "http://www.w3.org/2000/svg";

function svgEl(tag, attrs = {}, parent) {
  const el = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  if (parent) parent.appendChild(el);
  return el;
}

function niceTicks(min, max, count = 5, minStep = 0) {
  if (min === max) { max = min + 1; }
  const span = max - min;
  const step0 = span / count;
  const mag = Math.pow(10, Math.floor(Math.log10(step0)));
  const step = Math.max(minStep, [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => span / s <= count) || 10 * mag);
  const ticks = [];
  for (let v = Math.ceil(min / step) * step; v <= max + step * 1e-9; v += step) ticks.push(+v.toFixed(10));
  return ticks;
}

const fmt = {
  compact: v => Math.abs(v) >= 1e6 ? (v / 1e6).toFixed(v % 1e6 ? 1 : 0) + "M" : Math.abs(v) >= 1e3 ? (v / 1e3).toFixed(0) + "k" : String(+v.toFixed(2)),
  pct: v => (v * 100).toFixed(0) + "%",
  pct1: v => (v * 100).toFixed(1) + "%",
  num: v => (+v.toFixed(3)).toString(),
};

const tooltip = {
  el: null,
  show(html, x, y) {
    this.el ??= document.getElementById("tooltip");
    this.el.innerHTML = html;
    this.el.hidden = false;
    const r = this.el.getBoundingClientRect();
    const left = x + 14 + r.width > innerWidth ? x - r.width - 14 : x + 14;
    const top = Math.min(y + 14, innerHeight - r.height - 8);
    this.el.style.left = left + "px";
    this.el.style.top = top + "px";
  },
  hide() { if (this.el) this.el.hidden = true; },
};

/**
 * series: [{name, color, x: [], y: []}]
 * opts: {xLabel, yLabel, yMin, yMax, xFmt, yFmt, height, empty}
 */
function lineChart(container, series, opts = {}) {
  container.innerHTML = "";
  series = series.filter(s => s.x && s.y && s.x.length);
  if (!series.length) {
    container.innerHTML = `<div class="empty">${opts.empty || "No data yet."}</div>`;
    return;
  }
  const xFmt = opts.xFmt || fmt.compact, yFmt = opts.yFmt || fmt.num;

  if (series.length > 1) {
    const legend = document.createElement("div");
    legend.className = "legend";
    legend.innerHTML = series.map(s => `<span><i class="swatch" style="background:${s.color}"></i>${s.name}</span>`).join("");
    container.appendChild(legend);
  }

  const W = Math.max(container.clientWidth, 280), H = opts.height || 240;
  const m = { l: 44, r: series.length > 1 && series.length <= 4 ? 70 : 14, t: 8, b: 34 };
  const svg = svgEl("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img",
    "aria-label": `${opts.yLabel || "value"} by ${opts.xLabel || "x"}` }, container);

  const xs = series.flatMap(s => s.x), ys = series.flatMap(s => s.y.filter(v => v != null));
  const xMin = Math.min(...xs), xMax = Math.max(...xs);
  let yMin = opts.yMin ?? Math.min(...ys), yMax = opts.yMax ?? Math.max(...ys);
  if (yMin === yMax) { yMin -= 0.5; yMax += 0.5; }
  const xT = niceTicks(xMin, xMax, Math.max(2, Math.floor((W - m.l - m.r) / 90)), opts.integerX ? 1 : 0);
  const yT = niceTicks(yMin, yMax, 5);
  if (opts.yMin == null) yMin = Math.min(yMin, yT[0]);
  if (opts.yMax == null) yMax = Math.max(yMax, yT[yT.length - 1]);
  const px = x => m.l + (x - xMin) / ((xMax - xMin) || 1) * (W - m.l - m.r);
  const py = y => H - m.b - (y - yMin) / (yMax - yMin) * (H - m.t - m.b);

  const axis = svgEl("g", { class: "axis" }, svg);
  for (const t of yT) {
    if (t < yMin - 1e-9 || t > yMax + 1e-9) continue;
    svgEl("line", { x1: m.l, x2: W - m.r, y1: py(t), y2: py(t), class: "gridline" }, axis);
    svgEl("text", { x: m.l - 6, y: py(t) + 4, "text-anchor": "end" }, axis).textContent = yFmt(t);
  }
  for (const t of xT) {
    if (t < xMin || t > xMax) continue;
    svgEl("text", { x: px(t), y: H - m.b + 16, "text-anchor": "middle" }, axis).textContent = xFmt(t);
  }
  svgEl("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b }, axis);
  if (opts.xLabel) svgEl("text", { x: (m.l + W - m.r) / 2, y: H - 2, "text-anchor": "middle" }, axis).textContent = opts.xLabel;

  // Reference lines: opts.refs = [{ y, label }], dashed and labelled on the left.
  for (const ref of opts.refs || []) {
    if (ref.y == null || ref.y < yMin || ref.y > yMax) continue;
    svgEl("line", { x1: m.l, x2: W - m.r, y1: py(ref.y), y2: py(ref.y),
      style: "stroke:var(--text-3);stroke-width:1.5;stroke-dasharray:5 4" }, axis);
    svgEl("text", { x: m.l + 6, y: py(ref.y) - 5, style: "fill:var(--text-2);font-size:11.5px" }, axis).textContent = ref.label;
  }

  const lines = svgEl("g", {}, svg);
  const ends = [];
  for (const s of series) {
    let d = "", pen = false;
    s.x.forEach((x, i) => {
      const y = s.y[i];
      if (y == null) { pen = false; return; }
      d += `${pen ? "L" : "M"}${px(x).toFixed(1)},${py(y).toFixed(1)}`;
      pen = true;
    });
    svgEl("path", { d, fill: "none", "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round", style: `stroke:${s.color}` }, lines);
    if (s.x.length <= 30) {
      s.x.forEach((x, i) => s.y[i] != null && svgEl("circle", { cx: px(x), cy: py(s.y[i]), r: 3, style: `fill:${s.color};stroke:var(--surface);stroke-width:1.5` }, lines));
    }
    const li = s.y.map((v, i) => v != null ? i : -1).filter(i => i >= 0).pop();
    if (li != null) ends.push({ s, y: py(s.y[li]), x: px(s.x[li]) });
  }

  // Labels at line ends (up to 4 series), offset so that they do not overlap.
  if (series.length > 1 && series.length <= 4) {
    ends.sort((a, b) => a.y - b.y);
    for (let i = 1; i < ends.length; i++) ends[i].y = Math.max(ends[i].y, ends[i - 1].y + 13);
    for (const e of ends) {
      svgEl("text", { x: e.x + 6, y: e.y + 4, style: "fill:var(--text-2);font-size:11.5px" }, svg).textContent = e.s.name;
    }
  }

  // Crosshair and tooltip.
  const cross = svgEl("line", { y1: m.t, y2: H - m.b, style: "stroke:var(--text-3);stroke-dasharray:3 3", visibility: "hidden" }, svg);
  const dots = series.map(s => svgEl("circle", { r: 4.5, style: `fill:${s.color};stroke:var(--surface);stroke-width:2`, visibility: "hidden" }, svg));
  const hit = svgEl("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "transparent" }, svg);
  hit.addEventListener("mousemove", ev => {
    const r = svg.getBoundingClientRect();
    const mx = ev.clientX - r.left;
    const xv = xMin + (mx - m.l) / (W - m.l - m.r) * (xMax - xMin);
    cross.setAttribute("x1", mx); cross.setAttribute("x2", mx); cross.setAttribute("visibility", "visible");
    const rows = series.map((s, k) => {
      let best = 0;
      s.x.forEach((x, i) => { if (Math.abs(x - xv) < Math.abs(s.x[best] - xv)) best = i; });
      const y = s.y[best];
      if (y == null) { dots[k].setAttribute("visibility", "hidden"); return ""; }
      dots[k].setAttribute("cx", px(s.x[best])); dots[k].setAttribute("cy", py(y)); dots[k].setAttribute("visibility", "visible");
      return `<div class="t-row"><span><i class="swatch" style="background:${s.color}"></i>${s.name}</span><span>${yFmt(y)}</span></div>`;
    });
    tooltip.show(`<div class="t-head">${opts.xLabel || "x"}: ${xFmt(xv)}</div>${rows.join("")}`, ev.clientX, ev.clientY);
  });
  hit.addEventListener("mouseleave", () => {
    cross.setAttribute("visibility", "hidden"); dots.forEach(d => d.setAttribute("visibility", "hidden")); tooltip.hide();
  });
}

/** Horizontal bars: items [{label, value, note}], one color. */
function hbars(container, items, { color = "var(--s1)", valueFmt = fmt.pct1 } = {}) {
  const max = Math.max(...items.map(i => i.value), 1e-9);
  container.innerHTML = `<div class="bars">${items.map(i => `
    <div class="bar-row" data-tip="${i.note || ""}">
      <span>${i.label}</span>
      <div class="bar-track"><div class="bar-fill" style="width:${(i.value / max * 100).toFixed(1)}%;background:${color}"></div></div>
      <span class="bar-val">${valueFmt(i.value)}</span>
    </div>`).join("")}</div>`;
  container.querySelectorAll(".bar-row").forEach(row => {
    row.addEventListener("mousemove", ev => row.dataset.tip && tooltip.show(row.dataset.tip, ev.clientX, ev.clientY));
    row.addEventListener("mouseleave", () => tooltip.hide());
  });
}

/** 95% Wilson score interval of a proportion p observed over n trials, as [low, high]. */
function wilson(p, n, z = 1.96) {
  const d = 1 + z * z / n, mid = (p + z * z / (2 * n)) / d;
  const half = z / d * Math.sqrt(p * (1 - p) / n + z * z / (4 * n * n));
  return [Math.max(0, mid - half), Math.min(1, mid + half)];
}

/**
 * Win-rate bars with 95% Wilson intervals over episodes.
 * groups: [{label, sub, color, bars: [{name, p, n, light}]}]  (p null: not evaluated; light: tinted fill)
 * opts: {yLabel, height, empty, keys: [{name, light}]}
 */
function winRateBars(container, groups, opts = {}) {
  container.innerHTML = "";
  if (!groups.length) {
    container.innerHTML = `<div class="empty">${opts.empty || "No evaluations yet."}</div>`;
    return;
  }
  const fill = (color, light) => `fill:${color};fill-opacity:${light ? 0.3 : 1};stroke:${color};stroke-width:${light ? 1.5 : 0}`;
  const keys = opts.keys || [];
  container.insertAdjacentHTML("beforeend", `<div class="legend">${keys.map(k =>
    `<span><svg width="12" height="12" style="display:inline-block;vertical-align:-1px;margin-right:5px"><rect x="1" y="1" width="10" height="10" rx="2" style="${fill("var(--text-2)", k.light)}"/></svg>${k.name}</span>`).join("")}
    <span>I-bar: 95% CI over episodes</span></div>`);
  const scroll = document.createElement("div");
  scroll.style.overflowX = "auto";
  container.appendChild(scroll);

  const m = { l: 44, r: 14, t: 22, b: 40 }, H = opts.height || 280;
  const perGroup = Math.max(...groups.map(g => g.bars.length));
  const W = Math.max(container.clientWidth, m.l + m.r + groups.length * Math.max(120, perGroup * 62));
  const svg = svgEl("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": opts.yLabel || "evaluation win rate" }, scroll);
  const py = v => H - m.b - v * (H - m.t - m.b);
  const axis = svgEl("g", { class: "axis" }, svg);
  for (const t of [0, 0.25, 0.5, 0.75, 1]) {
    svgEl("line", { x1: m.l, x2: W - m.r, y1: py(t), y2: py(t), class: t ? "gridline" : "" }, axis);
    svgEl("text", { x: m.l - 6, y: py(t) + 4, "text-anchor": "end" }, axis).textContent = fmt.pct(t);
  }

  const gw = (W - m.l - m.r) / groups.length, gap = 14, bw = Math.min(46, (gw - 24) / perGroup - gap);
  const text = (x, y, s, style) => { svgEl("text", { x, y, "text-anchor": "middle", style }, svg).textContent = s; };
  groups.forEach((g, i) => {
    const cx = m.l + gw * (i + 0.5), x0 = cx - (g.bars.length * (bw + gap) - gap) / 2;
    text(cx, H - m.b + 16, g.label, "fill:var(--text);font-size:12px;font-weight:600");
    text(cx, H - m.b + 31, g.sub, "fill:var(--text-2);font-size:11px");
    g.bars.forEach((b, k) => {
      const x = x0 + k * (bw + gap), mid = x + bw / 2;
      if (b.p == null || !b.n) {
        text(mid, py(0) - 18, "not", "fill:var(--text-3);font-size:11px");
        text(mid, py(0) - 6, "evaluated", "fill:var(--text-3);font-size:11px");
        return;
      }
      const [lo, hi] = wilson(b.p, b.n);
      svgEl("rect", { x, y: py(b.p), width: bw, height: py(0) - py(b.p), style: fill(g.color, b.light) }, svg);
      svgEl("path", { d: `M${mid},${py(lo)}V${py(hi)}M${mid - 6},${py(lo)}h12M${mid - 6},${py(hi)}h12`, fill: "none",
        style: "stroke:var(--text);stroke-width:1.5" }, svg);
      text(mid, py(hi) - 6, fmt.pct1(b.p), "fill:var(--text);font-size:11.5px");
      const hit = svgEl("rect", { x: x - gap / 2, y: m.t, width: bw + gap, height: H - m.t - m.b, fill: "transparent" }, svg);
      hit.addEventListener("mousemove", ev => tooltip.show(`<div class="t-head">${g.label} · ${g.sub}</div>
        <div class="t-row"><span>${b.name}</span><span>${fmt.pct1(b.p)}</span></div>
        <div class="t-row"><span>95% CI</span><span>${fmt.pct1(lo)} – ${fmt.pct1(hi)}</span></div>
        <div class="t-row"><span>wins</span><span>${Math.round(b.p * b.n)} / ${b.n} episodes</span></div>`, ev.clientX, ev.clientY));
      hit.addEventListener("mouseleave", () => tooltip.hide());
    });
  });
}

/**
 * Training-history chart: one x timeline split into shaded phases, with two y-axes.
 * phases: [{label, x0, x1}]
 * series: [{name, color, axis: "pct" | "loss", x: [], y: []}]  (pct: left axis, 0-100%; loss: right axis)
 * opts: {logLoss, height, xLabel, empty}
 */
function historyChart(container, phases, series, opts = {}) {
  container.innerHTML = "";
  series = series.filter(s => s.x.length);
  if (!series.length) {
    container.innerHTML = `<div class="empty">${opts.empty || "Nothing selected."}</div>`;
    return;
  }
  const W = Math.max(container.clientWidth, 320), H = opts.height || 340;
  const hasPct = series.some(s => s.axis === "pct"), hasLoss = series.some(s => s.axis === "loss");
  const m = { l: hasPct ? 46 : 14, r: hasLoss ? 56 : 14, t: 22, b: 34 };
  const svg = svgEl("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "training history" }, container);

  const xMin = Math.min(...phases.map(p => p.x0)), xMax = Math.max(...phases.map(p => p.x1), xMin + 1);
  const px = x => m.l + (x - xMin) / (xMax - xMin) * (W - m.l - m.r);
  const plotB = H - m.b, plotT = m.t;

  // Loss axis: linear or logarithmic over the visible loss values.
  const lossVals = series.filter(s => s.axis === "loss").flatMap(s => s.y).filter(v => v != null && (!opts.logLoss || v > 0));
  const log = opts.logLoss && lossVals.length;
  const tf = v => log ? Math.log10(v) : v;
  let lMin = lossVals.length ? Math.min(...lossVals.map(tf)) : 0, lMax = lossVals.length ? Math.max(...lossVals.map(tf)) : 1;
  if (!log) lMin = Math.min(0, lMin);
  if (lMin === lMax) { lMin -= 0.5; lMax += 0.5; }
  const lTicks = log ? niceTicks(Math.floor(lMin), Math.ceil(lMax), 5, 1) : niceTicks(lMin, lMax, 5);
  if (!log) { lMin = Math.min(lMin, lTicks[0]); lMax = Math.max(lMax, lTicks[lTicks.length - 1]); }
  else { lMin = Math.floor(lMin); lMax = Math.ceil(lMax); if (lMin === lMax) lMax += 1; }
  const pyPct = v => plotB - v * (plotB - plotT);
  const pyLoss = v => plotB - (tf(v) - lMin) / (lMax - lMin) * (plotB - plotT);
  const py = (s, v) => s.axis === "pct" ? pyPct(v) : pyLoss(v);
  const lossFmt = v => log ? (Math.abs(v) < 0.01 ? v.toExponential(0) : String(+v.toPrecision(2))) : fmt.num(v);

  // Phase bands in alternating shades, labelled at the top.
  const bands = svgEl("g", {}, svg);
  phases.forEach((p, i) => {
    svgEl("rect", { x: px(p.x0), y: plotT, width: Math.max(px(p.x1) - px(p.x0), 1), height: plotB - plotT,
      style: `fill:var(--text);opacity:${i % 2 ? 0.035 : 0.075}` }, bands);
    const t = svgEl("text", { x: (px(p.x0) + px(p.x1)) / 2, y: plotT - 7, "text-anchor": "middle",
      style: "fill:var(--text-2);font-size:11px" }, bands);
    t.textContent = px(p.x1) - px(p.x0) > p.label.length * 6 ? p.label : "";
  });

  const axis = svgEl("g", { class: "axis" }, svg);
  if (hasPct) for (const t of [0, 0.25, 0.5, 0.75, 1]) {
    svgEl("line", { x1: m.l, x2: W - m.r, y1: pyPct(t), y2: pyPct(t), class: "gridline" }, axis);
    svgEl("text", { x: m.l - 6, y: pyPct(t) + 4, "text-anchor": "end" }, axis).textContent = fmt.pct(t);
  }
  if (hasLoss) for (const t of lTicks) {
    if (t < lMin - 1e-9 || t > lMax + 1e-9) continue;
    const v = log ? 10 ** t : t;
    if (!hasPct) svgEl("line", { x1: m.l, x2: W - m.r, y1: pyLoss(v), y2: pyLoss(v), class: "gridline" }, axis);
    svgEl("text", { x: W - m.r + 6, y: pyLoss(v) + 4, "text-anchor": "start" }, axis).textContent = lossFmt(v);
  }
  if (hasPct) svgEl("text", { x: 4, y: plotT - 7, style: "font-size:10.5px" }, axis).textContent = "% ←";
  if (hasLoss) svgEl("text", { x: W - 4, y: plotT - 7, "text-anchor": "end", style: "font-size:10.5px" }, axis)
    .textContent = log ? "→ loss (log)" : "→ loss";
  for (const t of niceTicks(xMin, xMax, Math.max(2, Math.floor((W - m.l - m.r) / 90)), 1)) {
    if (t < xMin || t > xMax) continue;
    svgEl("text", { x: px(t), y: plotB + 16, "text-anchor": "middle" }, axis).textContent = String(Math.round(t));
  }
  svgEl("line", { x1: m.l, x2: W - m.r, y1: plotB, y2: plotB }, axis);
  svgEl("text", { x: (m.l + W - m.r) / 2, y: H - 2, "text-anchor": "middle" }, axis).textContent = opts.xLabel || "epoch (all phases, in order)";

  const lines = svgEl("g", {}, svg);
  for (const s of series) {
    let d = "", pen = false;
    s.x.forEach((x, i) => {
      const y = s.y[i];
      if (y == null || (s.axis === "loss" && log && y <= 0)) { pen = false; return; }
      d += `${pen ? "L" : "M"}${px(x).toFixed(1)},${py(s, y).toFixed(1)}`;
      pen = true;
    });
    svgEl("path", { d, fill: "none", "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round",
      style: `stroke:${s.color}${s.axis === "loss" ? ";stroke-dasharray:5 3" : ""}` }, lines);
    if (s.x.length <= 40) s.x.forEach((x, i) => s.y[i] != null && svgEl("circle",
      { cx: px(x), cy: py(s, s.y[i]), r: 3, style: `fill:${s.color};stroke:var(--surface);stroke-width:1.5` }, lines));
  }

  // Crosshair and tooltip: the nearest point of each series and the phase under the cursor.
  const cross = svgEl("line", { y1: plotT, y2: plotB, style: "stroke:var(--text-3);stroke-dasharray:3 3", visibility: "hidden" }, svg);
  const dots = series.map(s => svgEl("circle", { r: 4.5, style: `fill:${s.color};stroke:var(--surface);stroke-width:2`, visibility: "hidden" }, svg));
  const hit = svgEl("rect", { x: m.l, y: plotT, width: W - m.l - m.r, height: plotB - plotT, fill: "transparent" }, svg);
  hit.addEventListener("mousemove", ev => {
    const r = svg.getBoundingClientRect();
    const mx = ev.clientX - r.left;
    const xv = xMin + (mx - m.l) / (W - m.l - m.r) * (xMax - xMin);
    cross.setAttribute("x1", mx); cross.setAttribute("x2", mx); cross.setAttribute("visibility", "visible");
    const phase = phases.find(p => xv >= p.x0 && xv <= p.x1);
    const span = (xMax - xMin) / 40;  // show only points near the cursor
    const rows = series.map((s, k) => {
      let best = -1;
      s.x.forEach((x, i) => { if (s.y[i] != null && (best < 0 || Math.abs(x - xv) < Math.abs(s.x[best] - xv))) best = i; });
      if (best < 0 || Math.abs(s.x[best] - xv) > span) { dots[k].setAttribute("visibility", "hidden"); return ""; }
      dots[k].setAttribute("cx", px(s.x[best])); dots[k].setAttribute("cy", py(s, s.y[best])); dots[k].setAttribute("visibility", "visible");
      const v = s.y[best];
      return `<div class="t-row"><span><i class="swatch" style="background:${s.color}"></i>${s.name}</span><span>${s.axis === "pct" ? fmt.pct1(v) : fmt.num(v)}</span></div>`;
    }).join("");
    const local = phase?.local ? phase.local(xv) : "";
    tooltip.show(`<div class="t-head">${phase ? phase.label : ""}${local ? " · " + local : ""}</div>${rows || '<div class="t-row">no points here</div>'}`, ev.clientX, ev.clientY);
  });
  hit.addEventListener("mouseleave", () => {
    cross.setAttribute("visibility", "hidden"); dots.forEach(d => d.setAttribute("visibility", "hidden")); tooltip.hide();
  });
}
