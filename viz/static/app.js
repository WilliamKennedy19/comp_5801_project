// SMAX Pipeline Viewer: tabs for the blue teacher, distillation, the interpretable policy (QBN FSM
// or decision tree), the red team and episode replays. All data is served by server.py's /api routes.

const $ = (sel, root = document) => root.querySelector(sel);
const api = path => fetch(path).then(r => r.ok ? r.json() : Promise.reject(new Error(`${path}: ${r.status}`)));

// Fixed color assignment: each entity keeps its color regardless of what else is shown.
const METHOD_COLOR = { bc: "var(--s1)", dagger: "var(--s2)", tree: "var(--s3)", qbn: "var(--s7)" };
const actCategory = name => name.startsWith("attack") ? "attack" : name === "stop" ? "stop" : "move";
const ACT_COLOR = { move: "var(--s1)", attack: "var(--s2)", stop: "var(--s3)" };
const actColor = name => ACT_COLOR[actCategory(name)];
const actPill = name => `<span class="act" style="background:${actColor(name)}">${name}</span>`;
const pct = v => v == null ? "—" : (v * 100).toFixed(1) + "%";
const ALG_LABEL = a => a.toUpperCase().replace("_", "-");

const state = {
  experts: [], students: [], replays: [],
  blueMap: null,
  plotted: new Set(),  // expert ids shown in the training charts
  policy: { expert: null, student: null, highlight: null },  // expertKey, student id, state/leaf from a replay
  distillMap: null,  // map chosen at the top of the Distillation tab
  distillOpen: new Set(),  // "<map>|<alg>" rows expanded in the Students table
  distillKids: new Set(),  // student ids whose continued students are shown
  distillKinds: new Set(),  // "<map>|<alg>|<teacher run>|<kind>" size groups expanded in the Students table
  distillTeacher: {},  // "<map>|<alg>" -> the teacher run whose sub-tab is selected in that row
  red: [], redMap: null,
  redPlotted: new Set(),  // red run ids shown in the red team's charts
  blueOpen: new Set(),  // "<map>|<alg>" rows expanded in the blue runs table
  redOpen: new Set(),   // "<map>|<alg>" rows expanded in the red runs table
  redOpponent: {},      // "<map>|<alg>" -> the FSM opponent whose sub-tab is selected in that row
};
// Each teacher run on a map keeps one color, determined by its position in that map's run list.
const mapRuns = map => state.experts.filter(e => e.map === map);
const runColor = e => `var(--s${mapRuns(e.map).indexOf(e) % 8 + 1})`;

// ---------------------------------------------------------------------------
// Tabs
// ---------------------------------------------------------------------------

function showTab(name) {
  document.querySelectorAll(".tabs button").forEach(b => b.classList.toggle("active", b.dataset.tab === name));
  document.querySelectorAll(".tab").forEach(s => s.classList.toggle("active", s.id === `tab-${name}`));
  location.hash = name;
  // Charts measure their container, so they are drawn once visible.
  if (name === "blue") renderBlueCharts();
  if (name === "distill") renderDistillCharts();
  if (name === "policy") renderPolicy();
  if (name === "red") renderRedCharts();
}
document.querySelectorAll(".tabs button").forEach(b => b.addEventListener("click", () => showTab(b.dataset.tab)));

function table(cols, rows) {
  return `<div class="table-wrap"><table><thead><tr>${cols.map(c => `<th class="${c.num ? "num" : ""}">${c.label}</th>`).join("")}</tr></thead>
    <tbody>${rows.map(r => `<tr>${cols.map(c => `<td class="${c.num ? "num" : ""}">${c.get(r) ?? "—"}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
}

// ---------------------------------------------------------------------------
// Stage 1: blue team
// ---------------------------------------------------------------------------

function defaultPlotted(entries = state.experts) {
  // Newest run of each algorithm on each map.
  const newest = {};
  for (const e of entries) if (e.metrics) newest[`${e.map}|${e.alg}`] = e.id;
  return new Set(Object.values(newest));
}

// Algorithm row order (blue, distillation and red tables): IQL, VDN, QMIX, then others alphabetically.
const ALG_ORDER = ["iql", "vdn", "qmix"];
const algRank = a => ALG_ORDER.includes(a) ? ALG_ORDER.indexOf(a) : ALG_ORDER.length;

/** Collapsible rows, one per algorithm with entries (IQL, VDN, QMIX, then others).
 *  summary(alg, list) returns the summary cells and body(alg, list, key) the contents. Rows are
 *  initially closed; openSet records the rows that have been opened. */
function algRows(rows, map, openSet, summary, body) {
  const algs = [...new Set(rows.map(e => e.alg))].sort((a, b) => algRank(a) - algRank(b) || a.localeCompare(b));
  return algs.map(alg => {
    const key = `${map}|${alg}`, list = rows.filter(e => e.alg === alg);
    return `<details class="expert-row" data-key="${key}" ${openSet.has(key) ? "open" : ""}>
      <summary>${summary(alg, list)}</summary>${body(alg, list, key)}</details>`;
  }).join("");
}
function wireAlgRows(box, openSet) {
  box.querySelectorAll("details.expert-row").forEach(d => d.addEventListener("toggle", () => {
    d.open ? openSet.add(d.dataset.key) : openSet.delete(d.dataset.key);
  }));
}
const bestOf = list => {
  const w = list.map(e => e.eval_win_rate ?? e.final_win_rate).filter(x => x != null);
  return w.length ? `best ${pct(Math.max(...w))}` : "";
};

async function renderBlue() {
  const maps = [...new Set(state.experts.map(e => e.map))];
  state.blueMap ??= maps.includes("5m_vs_6m") ? "5m_vs_6m" : maps[0];
  const seg = $("#blue-maps");
  seg.innerHTML = maps.length ? `<label>Map</label><div class="seg">${maps.map(m =>
    `<button data-map="${m}" class="${m === state.blueMap ? "active" : ""}">${m}</button>`).join("")}</div>` : "";
  seg.querySelectorAll("button").forEach(b => b.addEventListener("click", () => { state.blueMap = b.dataset.map; renderBlue(); renderBlueCharts(); }));

  const rows = mapRuns(state.blueMap);
  const blueCols = [
    { label: "Plot", get: e => e.metrics ? `<input type="checkbox" data-plot="${e.id}" ${state.plotted.has(e.id) ? "checked" : ""} aria-label="plot ${e.alg} ${e.run_id}">` : "" },
    { label: "Run", get: e => `<i class="swatch" style="background:${runColor(e)}"></i>${prettyTime(e.run_id)}${e.label === "legacy" ? ' <span class="tag">legacy folder</span>' : e.status && e.status !== "trained" ? ` <span class="tag">${e.status}</span>` : ""}` },
    { label: "Final win rate", num: true, get: e => pct(e.final_win_rate) },
    { label: "Best", num: true, get: e => pct(e.best_win_rate) },
    { label: "Evaluated", num: true, get: e => e.eval_win_rate == null ? "—" : `${pct(e.eval_win_rate)} <span class="n">/${e.eval_episodes} ep</span>` },
    { label: "Env steps", num: true, get: e => e.env_steps ? fmt.compact(e.env_steps) : "—" },
    { label: "Training win rate is", get: e => e.win_rate_kind },
    { label: "Demos", get: e => e.demos ? `<span class="ok">saved</span>` : `<span class="tag">none</span>` },
  ];
  // One row per algorithm, newest run first.
  $("#experts-table").innerHTML = rows.length ? algRows(rows, state.blueMap, state.blueOpen,
    (alg, list) => {
      const plotted = list.filter(e => state.plotted.has(e.id)).length;
      return `<span class="expert-name">${ALG_LABEL(alg)}</span>
        <span class="expert-run">newest ${prettyTime(list.map(e => e.run_id).sort().at(-1))}</span>
        <span class="expert-methods">${plotted ? `<span class="tag">${plotted} plotted</span>` : ""}</span>
        <span class="expert-count">${list.length} run${list.length > 1 ? "s" : ""}</span>
        <span class="expert-best">${bestOf(list)}</span>`;
    },
    (alg, list) => table(blueCols, list.slice().sort((a, b) => (b.run_id ?? "").localeCompare(a.run_id ?? ""))))
    : `<div class="empty">No trained experts yet. Train one with <code>simulation.py</code>; it saves to <code>src/output/&lt;map&gt;/blue/&lt;alg&gt;/&lt;run&gt;/train</code>.</div>`;
  wireAlgRows($("#experts-table"), state.blueOpen);
  $("#experts-table").querySelectorAll("[data-plot]").forEach(cb => cb.addEventListener("change", () => {
    cb.checked ? state.plotted.add(cb.dataset.plot) : state.plotted.delete(cb.dataset.plot);
    renderBlue(); renderBlueCharts();
  }));

  // Demonstrations of the plotted runs.
  const withDemos = rows.filter(e => e.demos && state.plotted.has(e.id));
  const demos = await Promise.all(withDemos.map(e => api(`/api/demos?path=${encodeURIComponent(e.demos)}`)
    .then(d => ({ ...d, e, file: e.demos })).catch(() => null)));
  renderDemos(demos.filter(Boolean), rows.some(e => e.demos));
}

function renderDemos(demos, anyDemos) {
  $("#demos").innerHTML = demos.length ? demos.map((d, i) => `
    <div class="demo-block" style="margin-top:${i ? 18 : 0}px">
      <h3><i class="swatch" style="background:${runColor(d.e)}"></i>${ALG_LABEL(d.e.alg)} · ${d.e.run_id} <span class="tag">${d.file}</span></h3>
      <div class="stats">
        ${stat(d.rows.toLocaleString(), "rows (unit-steps)")}
        ${stat(d.episodes, "episodes")}
        ${stat(d.win_rate == null ? "—" : pct(d.win_rate), "expert win rate")}
        ${stat((d.episode_lengths.reduce((a, b) => a + b, 0) / d.episode_lengths.length).toFixed(1), "mean episode length")}
        ${stat(d.obs_dim, "observation size")}
      </div>
      ${d.has_hidden ? "" : `<p class="warn">⚠ No GRU hidden states in this file, so <code>METHOD=qbn</code> can't use it. Re-save with <code>simulation.py</code> (<code>TRAIN=False</code>).</p>`}
      ${d.episodes < 100 ? `<p class="warn">⚠ Only ${d.episodes} episodes. Use ~200 (<code>EPISODES</code> in <code>.sim_env</code>) for stable students.</p>` : ""}
      <h3 style="margin-top:12px">Which actions the expert chose</h3>
      <div id="demo-bars-${i}"></div>
    </div>`).join("") : `<div class="empty">${anyDemos ? "Tick <b>Plot</b> on a run with demos to see them." :
      `No demonstrations for ${state.blueMap ?? "this map"}. Save them with <code>simulation.py</code> (<code>SAVE_DEMOS=True</code>).`}</div>`;
  demos.forEach((d, i) => {
    const total = d.action_counts.reduce((a, b) => a + b, 0) || 1;
    hbars($(`#demo-bars-${i}`), d.action_names.map((n, a) => ({
      label: n, value: d.action_counts[a] / total,
      note: `<b>${n}</b>: ${d.action_counts[a].toLocaleString()} rows · available in ${pct(d.legal_rate[a])} of rows`,
    })), { color: "var(--s1)" });
  });
}

const stat = (v, l) => `<div class="stat"><div class="v">${v}</div><div class="l">${l}</div></div>`;

const metricsCache = {};
/** Trailing moving average over about 2.5% of the points (per-update returns are noisy). */
function smooth(ys) {
  if (!ys) return ys;
  const w = Math.max(1, Math.round(ys.length / 40));
  return ys.map((_, i) => {
    const win = ys.slice(Math.max(0, i - w + 1), i + 1).filter(v => v != null);
    return win.length ? win.reduce((a, b) => a + b, 0) / win.length : null;
  });
}
// Evaluation win-rate bars: runs by algorithm, then time; "2026-12-02_181322" -> "2 Dec 2026, 18:13".
const evalOrder = list => list.slice().sort((a, b) => algRank(a.alg) - algRank(b.alg) || a.alg.localeCompare(b.alg)
  || (a.run_id ?? "").localeCompare(b.run_id ?? ""));
const shortTime = t => (prettyTime(t) ?? "").replace(/(\d\d:\d\d):\d\d/, "$1");
const TEACHER_OPP = /^blue-(iql|vdn|qmix)$/;
/** A red run's evaluation against a blue teacher network, as {win_rate, episodes}:
 *  - trained against an FSM: against the teacher the FSM was distilled from;
 *  - oracle (trained against the teacher): its own evaluation;
 *  - naive (trained against the scripted blue): its newest evaluation against a teacher. */
function teacherEval(e) {
  // Only evaluations with the default time limit (100 steps); EVAL_MAX_STEPS ones are listed apart.
  const others = (e.other_evals || []).filter(o => (o.max_steps ?? 100) === 100);
  if (e.opponent_fsm?.run_id) return others.find(o => o.opponent_run && o.opponent === `blue-${e.opponent_fsm.alg}`
    && o.opponent_run.replace(/\/+$/, "").endsWith(`/${e.opponent_fsm.run_id}`));
  if (TEACHER_OPP.test(e.opponent)) return e.eval_win_rate == null ? null : { win_rate: e.eval_win_rate, episodes: e.eval_episodes };
  return others.filter(o => TEACHER_OPP.test(o.opponent)).at(-1);
}
/** What a red run trained against: "FSM", "oracle" (the teacher) or "naive" (the scripted blue). */
const redBaseline = e => e.opponent === "blue-heuristic" ? "naive" : TEACHER_OPP.test(e.opponent) ? "oracle" : "FSM";

async function renderBlueCharts() {
  if (!state.blueMap || !$("#tab-blue").classList.contains("active")) return;
  const shown = mapRuns(state.blueMap).filter(e => e.metrics && state.plotted.has(e.id));
  winRateBars($("#chart-blue-eval"), evalOrder(shown).filter(e => e.eval_win_rate != null).map(e => ({
    label: ALG_LABEL(e.alg), sub: shortTime(e.run_id), color: runColor(e),
    bars: [{ name: "vs heuristic red", p: e.eval_win_rate, n: e.eval_episodes }],
  })), { yLabel: "blue evaluation win rate", empty: shown.length ? "None of the plotted runs has been evaluated yet." : "Tick <b>Plot</b> on a run above." });
  const curves = await Promise.all(shown.map(e => metricsCache[e.metrics] ??= api(`/api/metrics?path=${encodeURIComponent(e.metrics)}`)));
  const algs = new Set(shown.map(e => e.alg));
  const name = e => shown.filter(x => x.alg === e.alg).length > 1 || algs.size < shown.length ? `${ALG_LABEL(e.alg)} · ${e.run_id}` : ALG_LABEL(e.alg);
  const series = (key, smoothed) => shown.map((e, i) => ({ name: name(e), color: runColor(e), x: curves[i].env_step,
    y: smoothed ? smooth(curves[i][key]) : curves[i][key] }));
  const empty = mapRuns(state.blueMap).some(e => e.metrics) ? "Tick <b>Plot</b> on a run above." : "No training metrics for this map.";
  lineChart($("#chart-winrate"), series("win_rate"), { xLabel: "env steps", yMin: 0, yMax: 1, yFmt: fmt.pct, empty });
  lineChart($("#chart-returns"), series("returns", true), { xLabel: "env steps", yFmt: fmt.num, empty });
}

// ---------------------------------------------------------------------------
// Stage 4: red team trained against a blue FSM, the teacher (oracle) or the scripted blue (naive)
// ---------------------------------------------------------------------------

/** Format an opponent name: "blue-qmix-fsm-h5o4" -> "blue QMIX FSM (h5o4)", "blue-qmix" ->
 *  "blue QMIX network", "red-vdn" -> "VDN trained as red". Older names are also accepted. */
function opponentLabel(o) {
  if (!o || o === "heuristic") return "heuristic";
  if (o === "blue-heuristic") return "scripted blue (naive)";
  if (o === "fsm") return "the blue FSM";
  const m = /^(blue|red)[-_](.+?)(?:-fsm-(.+))?$/.exec(o);
  if (!m) return o;
  const [, team, alg, fsm] = m;
  if (fsm) return `${team} ${ALG_LABEL(alg)} FSM (${fsm})`;
  return team === "red" ? `${ALG_LABEL(alg)} trained as red` : `${team} ${ALG_LABEL(alg)} teacher`;
}
const redRuns = map => state.red.filter(e => e.map === map);
const redColor = e => `var(--s${redRuns(e.map).indexOf(e) % 8 + 1})`;
// Student entry (from /api/students) of the FSM a red run played against.
const fsmStudent = e => e.opponent_fsm?.id ? state.students.find(s => s.id === e.opponent_fsm.id) : null;
/** Format an FSM reference, e.g. "FSM qbn-h5o4 · 20 Nov 2026, 20:18:53 · from VDN on 3m". */
const fsmLabel = f => !f ? "—" : !f.id ? f.path
  : `FSM ${f.kind ? f.kind + " · " : ""}${f.student_id ? prettyTime(f.student_id) : "older, unversioned"} · from ${ALG_LABEL(f.alg)} on ${f.map}`;

function renderRed() {
  const maps = [...new Set(state.red.map(e => e.map))];
  if (!maps.includes(state.redMap)) state.redMap = maps[0] ?? null;
  const seg = $("#red-maps");
  seg.innerHTML = maps.length > 1 ? `<label>Map</label><div class="seg">${maps.map(m =>
    `<button data-map="${m}" class="${m === state.redMap ? "active" : ""}">${m}</button>`).join("")}</div>` : "";
  seg.querySelectorAll("button").forEach(b => b.addEventListener("click", () => { state.redMap = b.dataset.map; renderRed(); renderRedCharts(); }));

  const rows = redRuns(state.redMap);
  if (!rows.length) {
    $("#red-table").innerHTML = `<div class="empty">No red team runs yet. In <code>.sim_env</code> set <code>TRAIN_TEAM=red_team</code>;
      in <code>.blue_env</code> set <code>ALG=fsm</code> and <code>FSM_PATH</code> to a qbn student folder; in <code>.red_env</code> set
      <code>ALG=vdn</code> (or iql / qmix); then run <code>simulation.py</code>. Runs appear here once training has saved its weights.</div>`;
    $("#red-opponents").innerHTML = `<div class="empty">The FSM each red run trained against is shown here.</div>`;
    return;
  }
  const redCols = [
    { label: "Plot", get: e => e.metrics ? `<input type="checkbox" data-redplot="${e.id}" ${state.redPlotted.has(e.id) ? "checked" : ""} aria-label="plot ${e.alg} ${e.run_id}">` : "" },
    { label: "Run", get: e => `<i class="swatch" style="background:${redColor(e)}"></i>${prettyTime(e.run_id)}${e.status && e.status !== "trained" ? ` <span class="tag">${e.status}</span>` : ""}` },
    { label: "Against", get: e => e.opponent_fsm ? fsmLabel(e.opponent_fsm)
        : redBaseline(e) === "oracle" ? `teacher (oracle)${e.opponent_run ? ` · ${prettyTime(e.opponent_run.split("/").filter(Boolean).at(-1))}` : ""}`
        : redBaseline(e) === "naive" ? "scripted blue (naive)" : opponentLabel(e.opponent) },
    { label: "Final win rate", num: true, get: e => pct(e.final_win_rate) },
    { label: "Best", num: true, get: e => pct(e.best_win_rate) },
    { label: "Evaluated", num: true, get: e => e.eval_win_rate == null ? "—" : `${pct(e.eval_win_rate)} <span class="n">/${e.eval_episodes} ep</span>` },
    { label: "Mean length", num: true, get: e => e.eval_mean_length == null ? "—" : e.eval_mean_length.toFixed(1) },
    { label: "Vs other opponents", get: e => (e.other_evals || []).map(o =>
        `<span style="white-space:normal"><b>${pct(o.win_rate)}</b> vs ${opponentLabel(o.opponent)}${o.max_steps && o.max_steps !== 100 ? ` <span class="tag">${o.max_steps} steps</span>` : ""}</span>`).join("<br>") || "—" },
    { label: "Env steps", num: true, get: e => e.env_steps ? fmt.compact(e.env_steps) : "—" },
  ];
  // One row per red algorithm, with a sub-tab per FSM opponent (its vs-<opponent> folder).
  $("#red-table").innerHTML = algRows(rows, state.redMap, state.redOpen,
    (alg, list) => {
      const opps = new Set(list.map(e => e.opponent)).size;
      return `<span class="expert-name">${ALG_LABEL(alg)}</span>
        <span class="expert-run">${opps} opponent${opps > 1 ? "s" : ""}</span>
        <span class="expert-methods">${list.some(e => state.redPlotted.has(e.id)) ? `<span class="tag">${list.filter(e => state.redPlotted.has(e.id)).length} plotted</span>` : ""}</span>
        <span class="expert-count">${list.length} run${list.length > 1 ? "s" : ""}</span>
        <span class="expert-best">${bestOf(list)}</span>`;
    },
    (alg, list, key) => {
      const opps = [...new Set(list.map(e => e.opponent))].sort();
      if (!opps.includes(state.redOpponent[key])) state.redOpponent[key] = opps[0];
      const picked = state.redOpponent[key];
      const tabs = opps.map(o => {
        const n = list.filter(e => e.opponent === o).length;
        return `<button data-row="${key}" data-opp="${o}" class="${o === picked ? "active" : ""}">vs ${opponentLabel(o)}
          <span class="n">· ${n} run${n > 1 ? "s" : ""}</span></button>`;
      }).join("");
      return `<div class="teacher-tabs"><label>Opponent</label><div class="seg">${tabs}</div></div>`
        + table(redCols, list.filter(e => e.opponent === picked).sort((a, b) => (b.run_id ?? "").localeCompare(a.run_id ?? "")));
    });
  wireAlgRows($("#red-table"), state.redOpen);
  $("#red-table").querySelectorAll(".teacher-tabs button").forEach(b => b.addEventListener("click", () => {
    state.redOpponent[b.dataset.row] = b.dataset.opp; renderRed();
  }));
  $("#red-table").querySelectorAll("[data-redplot]").forEach(cb => cb.addEventListener("change", () => {
    cb.checked ? state.redPlotted.add(cb.dataset.redplot) : state.redPlotted.delete(cb.dataset.redplot);
    renderRed(); renderRedCharts();
  }));

  // One block per distinct FSM opponent on this map.
  const fsms = {};
  for (const e of rows) if (e.opponent_fsm) (fsms[e.opponent_fsm.id ?? e.opponent_fsm.path] ??= { f: e.opponent_fsm, runs: [] }).runs.push(e);
  $("#red-opponents").innerHTML = Object.values(fsms).map(({ f, runs }) => {
    const s = fsmStudent(runs[0]), fin = s?.final || {};
    return `<div class="demo-block">
      <h3>${fsmLabel(f)} <span class="tag">${runs.length} red run${runs.length > 1 ? "s" : ""}</span></h3>
      ${s ? `<div class="stats">
          ${stat(fin.states ?? "—", "states")}
          ${stat(fin.obs_symbols ?? "—", "observation symbols")}
          ${stat(pct(fin.closed_loop_accuracy), "agreement with its expert")}
          ${stat(pct(fin.win_rate), "win rate vs heuristic red")}
        </div>
        <p class="note">Distilled from the ${ALG_LABEL(f.alg)} teacher in run ${prettyTime(f.run_id)}.
          <button class="btn" data-openfsm="${s.id}">Open in FSM view</button></p>`
        : `<p class="warn">⚠ This FSM is no longer in its students folder (${f.path}).</p>`}
    </div>`;
  }).join("") || `<div class="empty">These runs don't record which FSM they played (run.json has no <code>blue_fsm</code>).</div>`;
  $("#red-opponents").querySelectorAll("[data-openfsm]").forEach(b =>
    b.addEventListener("click", () => openPolicy(b.dataset.openfsm, "fsm", null)));
}

async function renderRedCharts() {
  if (!state.redMap || !$("#tab-red").classList.contains("active")) return;
  const all = redRuns(state.redMap), shown = all.filter(e => e.metrics && state.redPlotted.has(e.id));
  winRateBars($("#chart-red-eval"), evalOrder(shown).filter(e => e.eval_win_rate != null || teacherEval(e)).map(e => {
    const t = teacherEval(e);
    const against = e.opponent_fsm ? `${ALG_LABEL(e.opponent_fsm.alg)} ${e.opponent_fsm.kind ?? ""}`.trim() : redBaseline(e);
    return { label: `${ALG_LABEL(e.alg)} vs ${against}`,
      sub: shortTime(e.run_id), color: redColor(e),
      bars: [{ name: "vs training opponent", p: e.eval_win_rate, n: e.eval_episodes },
        { name: "vs teacher", p: t?.win_rate, n: t?.episodes, light: true }] };
  }), { yLabel: "red evaluation win rate", keys: [{ name: "vs training opponent" }, { name: "vs teacher", light: true }],
    empty: shown.length ? "None of the plotted runs has been evaluated yet." : "Tick <b>Plot</b> on a run above." });
  const curves = await Promise.all(shown.map(e => metricsCache[e.metrics] ??= api(`/api/metrics?path=${encodeURIComponent(e.metrics)}`)));
  const name = e => shown.length > 1 ? `${ALG_LABEL(e.alg)} · ${prettyTime(e.run_id)}` : ALG_LABEL(e.alg);
  const series = (key, smoothed) => shown.map((e, i) => ({ name: name(e), color: redColor(e), x: curves[i].env_step,
    y: smoothed ? smooth(curves[i][key]) : curves[i][key] }));
  // How often the heuristic red team beats each plotted FSM, for comparison.
  const refs = [], seen = new Set();
  for (const e of shown) {
    const s = fsmStudent(e);
    if (!s || seen.has(s.id) || s.final?.win_rate == null) continue;
    seen.add(s.id);
    refs.push({ y: 1 - s.final.win_rate, label: `heuristic red vs ${seen.size > 1 || shown.length > 1 ? fsmLabel(e.opponent_fsm) : "this FSM"} ≈ ${pct(1 - s.final.win_rate)}` });
  }
  const empty = all.some(e => e.metrics) ? "Tick <b>Plot</b> on a run above." : "No training metrics for this map yet.";
  lineChart($("#chart-red-winrate"), series("win_rate"), { xLabel: "env steps", yMin: 0, yMax: 1, yFmt: fmt.pct, empty, refs });
  lineChart($("#chart-red-returns"), series("returns", true), { xLabel: "env steps", yFmt: fmt.num, empty });
}

// ---------------------------------------------------------------------------
// Stage 2: distillation
// ---------------------------------------------------------------------------

const treeCache = {}, fsmCache = {};
const q = g => `dir=${encodeURIComponent(g.dir)}&stem=${encodeURIComponent(g.stem)}`;
const getTree = g => treeCache[g.id] ??= api(`/api/tree?${q(g)}`);
const getFsm = g => fsmCache[g.id] ??= api(`/api/fsm?${q(g)}`);
const studentWhere = g => g.run_id ?? '<span class="tag">legacy folder</span>';
// The student's folder name, <time>[_label] (students/<kind>/<student>); students saved before
// per-student folders have none.
const studentTime = g => g.student_id ?? null;
/** "2026-11-20_093653_lowlr" (or the older "20261120-093653_lowlr") -> "20 Nov 2026, 09:36:53 · lowlr"
 *  (anything else is returned unchanged) */
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
function prettyTime(t) {
  const m = /^(\d{4})-?(\d\d)-?(\d\d)[-_](\d\d)(\d\d)(\d\d)(?:_(.+))?$/.exec(t ?? "");
  if (!m) return t;
  const [, y, mo, d, h, mi, sec, label] = m;
  return `${+d} ${MONTHS[+mo - 1]} ${y}, ${h}:${mi}:${sec}${label ? " · " + label : ""}`;
}
const studentPretty = g => prettyTime(studentTime(g));
const studentName = g => studentTime(g) ? `${g.kind ? g.kind + " · " : ""}${studentPretty(g)}` : "older, unversioned";

// A QBN student extracted from another student's fine-tuned MMN (<stem>_finetuned.pt) without
// DAgger: the pre-DAgger FSM of that student.
const isPreDagger = g => g.method === "qbn" && !(g.settings?.QBN_DAGGER_ROUNDS > 0)
  && !!g.init_from && !g.init_from.rounds_done;
/** The MMN a QBN student's FSM was extracted from: { kind: "ft" | "dagger" | "raw", text, title },
 *  or null for other methods. With QBN_DAGGER_KEEP_BEST the FSM comes from the best round, which
 *  may be round 0 (the fine-tuned MMN, but extracted from the demonstrations and DAgger games). */
function qbnStage(g) {
  if (g.method !== "qbn") return null;
  const s = g.settings ?? {}, f = g.final ?? {};
  if (s.QBN_DAGGER_ROUNDS > 0) {
    const last = Math.max(0, ...(g.qbn_dagger ?? []).map(r => r.round));
    const best = f.qbn_dagger_best_round ?? last;
    return best === 0
      ? { kind: "dagger", text: `DAgger · best round 0 of ${last}`, title: "No DAgger round beat the fine-tuned MMN alone, so the FSM is the fine-tuned MMN's, extracted from the demonstrations and the DAgger games." }
      : { kind: "dagger", text: `DAgger · round ${best} of ${last}`, title: "FSM extracted from the MMN after this QBN DAgger round, from the demonstrations and the DAgger games." };
  }
  if (g.init_from?.rounds_done)
    return { kind: "dagger", text: `DAgger · round ${g.init_from.rounds_done} (copied)`, title: "FSM re-extracted from a DAgger-trained MMN without further rounds." };
  if (s.QBN_FINETUNE_EPOCHS > 0 || g.init_from)
    return { kind: "ft", text: "Fine-tuned · pre-DAgger", title: "FSM extracted from the fine-tuned MMN, from the demonstrations only (no DAgger)." };
  return { kind: "raw", text: "QBNs only", title: "FSM extracted from the MMN without fine-tuning or DAgger." };
}

// The teacher a student was distilled from: its run (or the legacy folder), algorithm and map.
const expertKey = g => `${g.run_id ?? "legacy"}|${g.alg}|${g.map}`;
const expertLabel = g => `${ALG_LABEL(g.alg)} on ${g.map} · ${g.run_id ?? "legacy folder"}`;
function expertOptions() {
  const opts = {};
  for (const g of state.students) (opts[expertKey(g)] ??= { label: expertLabel(g), students: [] }).students.push(g);
  // Newest run first.
  return Object.fromEntries(Object.entries(opts).sort((a, b) => b[0].localeCompare(a[0])));
}
const studentSummary = g => {
  const f = g.final || {}, bits = [];
  if (g.method === "qbn" && f.states) bits.push(`${f.states} states`);
  const agree = g.method === "qbn" ? f.closed_loop_accuracy : f.masked_accuracy;
  if (agree != null) bits.push(`agree ${pct(agree)}`);
  if (f.win_rate != null) bits.push(`win ${pct(f.win_rate)}`);
  return bits.join(" · ");
};

// Maps with students, in the blue tab's order, followed by any others.
function distillMaps() {
  const withStudents = new Set(state.students.map(g => g.map));
  const blueOrder = [...new Set(state.experts.map(e => e.map))];
  return [...blueOrder.filter(m => withStudents.has(m)), ...[...withStudents].filter(m => !blueOrder.includes(m)).sort()];
}

async function renderDistill() {
  const all = state.students;
  if (!all.length) {
    $("#distill-maps").innerHTML = "";
    $("#students-table").innerHTML = `<div class="empty">No students yet. Run <code>fsm_distillation.py</code>; each run saves to
      <code>&lt;run&gt;/students/&lt;kind&gt;/&lt;time&gt;[_&lt;label&gt;]/</code>.</div>`;
    return;
  }
  // Map buttons, as on the blue tab.
  const maps = distillMaps();
  if (!maps.includes(state.distillMap)) state.distillMap = maps.includes(state.blueMap) ? state.blueMap : maps[0];
  const seg = $("#distill-maps");
  seg.innerHTML = `<label>Map</label><div class="seg">${maps.map(m =>
    `<button data-map="${m}" class="${m === state.distillMap ? "active" : ""}">${m}</button>`).join("")}</div>`;
  seg.querySelectorAll("button").forEach(b => b.addEventListener("click", () => {
    state.distillMap = b.dataset.map; renderDistill(); renderDistillCharts();
  }));
  const s = distillShown();
  const sizes = {};
  await Promise.all(s.filter(g => g.has_tree).map(async g => {
    const t = await getTree(g).catch(() => null);
    if (t) sizes[g.id] = `depth ${t.depth} · ${t.leaves} leaves`;
  }));
  s.filter(g => g.method === "qbn" && g.final?.states).forEach(g => {
    sizes[g.id] = `${g.final.states} states · ${g.final.obs_symbols} symbols`
      + (g.final.transitions != null ? ` · ${g.final.transitions} transitions` : "");
  });
  s.filter(g => g.method === "bc" || g.method === "dagger").forEach(g => {
    const h = g.settings?.BC_HIDDEN_SIZES; if (h) sizes[g.id] = `MLP ${h.join("×")}`;
  });

  // One collapsible row per algorithm (initially closed), with a sub-tab per teacher run showing
  // that teacher's students.
  const studentCols = [
    { label: "Student", get: g => studentTime(g)
        ? `<span title="${g.dir}">${studentPretty(g)}</span>`
          + (g.init_from ? ` <span class="tag" title="Loaded ${g.init_from.source}/${g.init_from.file}">${isPreDagger(g) ? "fine-tuned MMN of" : "continued from"} ${prettyTime(g.init_from.source.split("/").pop())}${g.init_from.rounds_done ? `, after round ${g.init_from.rounds_done}` : ""}</span>` : "")
        : `<span class="tag" title="Saved before each distillation got its own folder">unversioned</span>` },
    // QBN students: the MMN the FSM was extracted from (qbnStage).
    { label: "Stage", get: g => {
        const st = qbnStage(g);
        return st ? `<span class="tag stage-${st.kind}" title="${st.title}">${st.text}</span>` : "";
      } },
    { label: "Agreement", num: true, get: g => g.method === "qbn"
        ? (g.final?.closed_loop_accuracy != null ? `${pct(g.final.closed_loop_accuracy)} <span class="tag">closed-loop</span>` : "—")
        : pct(g.final?.masked_accuracy) },
    { label: "Illegal rate", num: true, get: g => pct(g.final?.illegal_rate) },
    // QBN students: the MMN's solo win rate before DAgger (round 0 of RESULTS["qbn_dagger"]), over
    // QBN_DAGGER_EVAL_EPISODES games.
    { label: "Alone before DAgger", num: true, get: g => {
        if (g.method !== "qbn") return "";
        const w = g.qbn_dagger?.[0]?.alone_win_rate;
        return w == null ? `<span class="tag">—</span>`
          : `${pct(w)} <span class="n">/${g.settings?.QBN_DAGGER_EVAL_EPISODES ?? "?"} ep</span>`;
      } },
    { label: "Win rate alone", num: true, get: g => g.final?.win_rate == null ? `<span class="tag">not played</span>` :
        `${pct(g.final.win_rate)} <span class="n">/${g.final.eval_episodes ?? g.settings?.FSM_EVAL_EPISODES ?? "?"} ep</span>` },
    { label: "Size", get: g => sizes[g.id] },
    // QBN_QUANTISER; students saved before the setting existed use tanh.
    { label: "Quantiser", get: g => g.method === "qbn" ? (g.settings?.QBN_QUANTISER ?? "tanh") : "" },
    // QBN_OBS_INPUT; students saved before the setting existed use raw.
    { label: "Obs. input", get: g => g.method === "qbn" ? (g.settings?.QBN_OBS_INPUT ?? "raw") : "" },
    // QBN loss settings: QBN_Q_TEMPERATURE (0 = the teacher's action only) and QBN_ACTION_WEIGHT.
    { label: "Q temp.", num: true, get: g => g.method === "qbn" ? (g.settings?.QBN_Q_TEMPERATURE ?? "—") : "" },
    { label: "Action weight", num: true, get: g => g.method === "qbn" ? (g.settings?.QBN_ACTION_WEIGHT ?? "—") : "" },
    { label: "DAgger rounds", num: true, get: g => g.method === "qbn" ? (g.settings?.QBN_DAGGER_ROUNDS ?? "—") : "" },
    { label: "", get: g => (g.has_fsm || g.has_tree)
        ? `<button class="btn" data-open="${g.id}" data-kind="${g.has_fsm ? "fsm" : "tree"}">View ${g.has_fsm ? "FSM" : "tree"}</button>`
        : (g.final && Object.keys(g.final).length ? "" : `<span class="tag" title="Saved before metrics were recorded">no metrics file</span>`) },
  ];
  // Students grouped by QBN size (kind, e.g. qbn-h5o5: QBN_HIDDEN_LATENT and QBN_OBS_LATENT), one
  // collapsible header row per size, newest first. Within a size, students continued from an earlier
  // student (QBN_MMN_INIT, metrics "init_from") are listed in a collapsible group under the original
  // student, not as rows of their own. Chains (continued from a continued student) are grouped under
  // the first student of the chain. A student whose source is not shown is listed normally.
  // groupKey identifies the table (map, algorithm and teacher run), so open groups are remembered.
  const studentTable = (list, groupKey) => {
    const byDir = new Map(list.map(g => [g.dir, g]));
    const root = g => {
      const seen = new Set([g]);
      while (g.init_from && byDir.has(g.init_from.source) && !seen.has(byDir.get(g.init_from.source))) {
        g = byDir.get(g.init_from.source);
        seen.add(g);
      }
      return g;
    };
    const kids = new Map();
    for (const g of list) {
      const r = root(g);
      if (r !== g) (kids.get(r.id) ?? kids.set(r.id, []).get(r.id)).push(g);
    }
    const cols = [{ label: "", get: g => {
      const k = kids.get(g.id) ?? [];
      if (!k.length) return "";
      const pre = k.filter(isPreDagger).length, more = k.length - pre;
      const text = [pre && `${pre} pre-DAgger`, more && `${more} DAgger`].filter(Boolean).join(" · ");
      return `<button class="kid-toggle" data-kids="${g.id}" aria-expanded="${state.distillKids.has(g.id)}"
        title="Students started from this one with QBN_MMN_INIT">${state.distillKids.has(g.id) ? "▾" : "▸"} ${text}</button>`;
    } }, ...studentCols];
    const cells = g => cols.map(c => `<td class="${c.num ? "num" : ""}">${c.get(g) ?? "—"}</td>`).join("");
    const byTime = (a, b) => (studentTime(a) ?? "").localeCompare(studentTime(b) ?? "");

    const kinds = new Map();
    for (const g of list) (kinds.get(g.kind) ?? kinds.set(g.kind, []).get(g.kind)).push(g);
    const newest = g => g.map(studentTime).sort().pop() ?? "";
    const groups = [...kinds.entries()].sort((a, b) => newest(b[1]).localeCompare(newest(a[1])));
    const rows = groups.map(([kind, members]) => {
      const gk = `${groupKey}|${kind}`, open = state.distillKinds.has(gk);
      const wins = members.map(g => g.final?.win_rate).filter(w => w != null);
      const header = `<tr class="kind-row"><td colspan="${cols.length}"><button class="kind-toggle" data-kind-group="${gk}"
        aria-expanded="${open}">${open ? "▾" : "▸"} <b>${kind ?? "unversioned"}</b></button>
        <span class="n">${members.length} student${members.length > 1 ? "s" : ""}</span>
        ${wins.length ? `<span class="n">· best win ${pct(Math.max(...wins))}</span>` : ""}</td></tr>`;
      const fsmRows = members.filter(g => root(g) === g).sort(byTime).reverse().map(g =>
        `<tr data-group="${gk}" ${open ? "" : "hidden"}>${cells(g)}</tr>` + (kids.get(g.id) ?? []).sort(byTime).map(k =>
          `<tr class="kid-row" data-group="${gk}" data-parent="${g.id}" ${open && state.distillKids.has(g.id) ? "" : "hidden"}>${cells(k)}</tr>`).join(""));
      return header + fsmRows.join("");
    });
    return `<div class="table-wrap"><table><thead><tr>${cols.map(c => `<th class="${c.num ? "num" : ""}">${c.label}</th>`).join("")}</tr></thead>
      <tbody>${rows.join("")}</tbody></table></div>`;
  };
  // Algorithms with students on this map (others are hidden).
  const algs = [...new Set(s.map(g => g.alg))].sort((a, b) => algRank(a) - algRank(b) || a.localeCompare(b));
  const algRow = alg => {
    const key = `${state.distillMap}|${alg}`, list = s.filter(g => g.alg === alg);
    const teachers = new Set(list.map(g => g.run_id ?? "legacy")).size;
    const methods = ["bc", "dagger", "tree", "qbn"].filter(m => list.some(g => g.method === m))
      .map(m => `<span class="pill m-${m}">${m} ×${list.filter(g => g.method === m).length}</span>`).join(" ");
    const wins = list.map(g => g.final?.win_rate).filter(w => w != null);
    // Teacher sub-tabs, newest first; the selected teacher's students below, newest first.
    const teacherOf = g => g.run_id ?? "legacy";
    const runs = [...new Set(list.map(teacherOf))].sort((a, b) => b.localeCompare(a));
    if (!runs.includes(state.distillTeacher[key])) state.distillTeacher[key] = runs[0];
    const picked = state.distillTeacher[key];
    const tabs = runs.map(run => {
      const n = list.filter(g => teacherOf(g) === run).length;
      const best = list.filter(g => teacherOf(g) === run).map(g => g.final?.win_rate).filter(w => w != null);
      return `<button data-row="${key}" data-teacher="${run}" class="${run === picked ? "active" : ""}"
        title="${best.length ? `best win ${pct(Math.max(...best))}` : ""}">${run === "legacy" ? "legacy folder" : prettyTime(run)}
        <span class="n">· ${n} student${n > 1 ? "s" : ""}</span></button>`;
    }).join("");
    // The selected teacher's stats, shown once above its students: evaluation (eval/summary.json),
    // training (greedy test win rate in train/metrics.csv) and run information (run.json).
    const t = state.experts.find(e => e.map === state.distillMap && e.alg === alg && e.run_id === picked);
    const num = (v, d = 2) => v == null ? "—" : (+v).toFixed(d);
    const item = (label, value) => `<span class="ti"><span class="tl">${label}</span> ${value}</span>`;
    const teacherLine = !t ? `<div class="teacher-stats"><span class="tag">teacher run not found</span></div>`
      : `<div class="teacher-stats">
        <span class="tg">Evaluation</span>
        ${t.eval_win_rate == null ? `<span class="tag">not evaluated</span>`
          : item("win", `<b>${pct(t.eval_win_rate)}</b> <span class="n">/${t.eval_episodes ?? "?"} ep</span>`)
            + item("return", num(t.eval_mean_return)) + item("length", num(t.eval_mean_length, 1))}
        <span class="tg">Training</span>
        ${item(`final ${t.win_rate_kind ?? "win"}`, pct(t.final_win_rate))}${item("best", pct(t.best_win_rate))}
        ${item("env steps", t.env_steps == null ? "—" : (+t.env_steps).toLocaleString())}
        <span class="tg">Run</span>
        ${t.label ? item("label", t.label) : ""}${item("status", t.status ?? "—")}
        ${item("finished", t.finished ? prettyTime(t.finished.replace(/[-:]/g, "").replace("T", "_")) : "—")}
        ${item("demos", t.demos ? "yes" : "none")}
      </div>`;
    const sorted = list.filter(g => teacherOf(g) === picked)
      .sort((a, b) => (studentTime(b) ?? "").localeCompare(studentTime(a) ?? ""));
    return `<details class="expert-row" data-key="${key}" ${state.distillOpen.has(key) ? "open" : ""}>
      <summary>
        <span class="expert-name">${ALG_LABEL(alg)}</span>
        <span class="expert-run">${teachers} teacher run${teachers > 1 ? "s" : ""}</span>
        <span class="expert-methods">${methods}</span>
        <span class="expert-count">${list.length} student${list.length > 1 ? "s" : ""}</span>
        <span class="expert-best">${wins.length ? `best win ${pct(Math.max(...wins))}` : ""}</span>
      </summary>
      <div class="teacher-tabs"><label>Teacher run</label><div class="seg">${tabs}</div></div>
      ${teacherLine}
      ${studentTable(sorted, `${key}|${picked}`)}
    </details>`;
  };
  const box = $("#students-table");
  box.innerHTML = algs.map(algRow).join("");
  box.querySelectorAll("details.expert-row").forEach(d => d.addEventListener("toggle", () => {
    d.open ? state.distillOpen.add(d.dataset.key) : state.distillOpen.delete(d.dataset.key);
  }));
  box.querySelectorAll(".teacher-tabs button").forEach(b => b.addEventListener("click", () => {
    state.distillTeacher[b.dataset.row] = b.dataset.teacher; renderDistill();
  }));
  box.querySelectorAll("[data-open]").forEach(b =>
    b.addEventListener("click", () => openPolicy(b.dataset.open, b.dataset.kind, null)));
  // Show or hide a size group, or the continued students under a student. Choices are kept across
  // re-renders; a continued student is shown only when both its size group and its source are open.
  const flip = (set, id, b) => {
    const open = !set.has(id);
    open ? set.add(id) : set.delete(id);
    b.setAttribute("aria-expanded", open);
    b.firstChild.textContent = b.firstChild.textContent.replace(/^[▸▾]/, open ? "▾" : "▸");
  };
  box.querySelectorAll("[data-kind-group]").forEach(b => b.addEventListener("click", () => {
    const gk = b.dataset.kindGroup;
    flip(state.distillKinds, gk, b);
    b.closest("tbody").querySelectorAll("tr[data-group]").forEach(r => {
      if (r.dataset.group !== gk) return;
      r.hidden = !state.distillKinds.has(gk) || (r.dataset.parent != null && !state.distillKids.has(r.dataset.parent));
    });
  }));
  box.querySelectorAll("[data-kids]").forEach(b => b.addEventListener("click", () => {
    const id = b.dataset.kids;
    flip(state.distillKids, id, b);
    b.closest("tbody").querySelectorAll("tr.kid-row").forEach(r => {
      if (r.dataset.parent === id) r.hidden = !state.distillKids.has(id) || !state.distillKinds.has(r.dataset.group);
    });
  }));
}

// ---- Training history: every saved epoch and round of one student on a single timeline ----

// Phases in execution order. rows(g) -> saved rows; x(r) -> position within the phase;
// metrics: field -> [series name, axis ("pct" left, "loss" right), shown by default]. Fields mapped
// to the same series name in consecutive phases (MMN fine-tuning, then QBN DAgger) form one line.
const hist = phase => g => (g.history || []).filter(r => r.phase === phase);
const HIST_PHASES = [
  { key: "bc", label: "BC epochs", rows: g => g.bc || [], x: r => r.epoch, metrics: {
      masked_accuracy: ["Student agreement (masked)", "pct", true], accuracy: ["Student agreement", "pct", false],
      illegal_rate: ["Student illegal rate", "pct", false] } },
  { key: "dagger", label: "DAgger rounds", rows: g => g.dagger || [], x: r => r.round, metrics: {
      masked_accuracy: ["Student agreement (masked)", "pct", true], rollout_win_rate: ["DAgger rollout win rate", "pct", true],
      illegal_rate: ["Student illegal rate", "pct", false] } },
  { key: "hidden_qbn", label: "Hidden QBN", rows: hist("hidden_qbn"), x: r => r.epoch, metrics: {
      val_mse: ["Hidden QBN val MSE", "loss", true], train_mse: ["Hidden QBN train MSE", "loss", false],
      train_ce: ["Hidden QBN action CE", "loss", false], val_action_acc: ["Hidden code → action acc", "pct", true],
      val_q_regret: ["Hidden code → action Q regret", "loss", false] } },
  { key: "obs_qbn", label: "Obs QBN", rows: hist("obs_qbn"), x: r => r.epoch, metrics: {
      val_mse: ["Obs QBN val MSE", "loss", true], train_mse: ["Obs QBN train MSE", "loss", false] } },
  { key: "finetune", label: "MMN fine-tune", rows: hist("finetune"), x: r => r.epoch, metrics: {
      val_mmn_accuracy: ["MMN val accuracy", "pct", true], train_ce: ["MMN train CE", "loss", true],
      val_q_regret: ["MMN val Q regret", "loss", true] } },
  { key: "qbn_dagger", label: "QBN DAgger", qbnDagger: true, metrics: {
      val_mmn_accuracy: ["MMN val accuracy", "pct", true], train_ce: ["MMN train CE", "loss", true],
      val_q_regret: ["MMN val Q regret", "loss", true],
      alone_win_rate: ["QBN DAgger alone win rate", "pct", true], on_policy_accuracy: ["QBN DAgger on-policy accuracy", "pct", true],
      on_policy_q_regret: ["QBN DAgger on-policy Q regret", "loss", false],
      rollout_win_rate: ["QBN DAgger rollout win rate", "pct", false] } },
];
const EPOCH_FIELDS = ["val_mmn_accuracy", "train_ce", "val_q_regret"];  // per fine-tuning epoch
const ROUND_FIELDS = ["alone_win_rate", "on_policy_accuracy", "on_policy_q_regret", "rollout_win_rate"];  // per round

/** The student's timeline: phases [{label, x0, x1, local}] and series {name: {axis, def, x, y}}. */
function buildHistory(g) {
  const phases = [], series = {};
  const add = (spec, x, v) => {
    if (v == null) return;
    const [name, axis, def] = spec;
    const s = series[name] ??= { name, axis, def, x: [], y: [] };
    s.x.push(x); s.y.push(v);
  };
  let offset = 0;
  for (const p of HIST_PHASES) {
    if (p.qbnDagger) {
      // Each round spans QBN_DAGGER_EPOCHS_PER_ROUND epochs: per-epoch fine-tuning rows within it and
      // per-round metrics at its end (round 0, before DAgger, at the start).
      const rounds = g.qbn_dagger || [], epochs = hist("qbn_dagger_finetune")(g);
      if (!rounds.length && !epochs.length) continue;
      const per = Math.max(1, g.settings?.QBN_DAGGER_EPOCHS_PER_ROUND || 1);
      const n = Math.max(1, ...rounds.map(r => r.round), Math.ceil(Math.max(0, ...epochs.map(r => r.epoch)) / per));
      for (const r of epochs) for (const f of EPOCH_FIELDS) add(p.metrics[f], offset + r.epoch, r[f]);
      for (const r of rounds) for (const f of ROUND_FIELDS) add(p.metrics[f], offset + r.round * per, r[f]);
      const x0 = offset;
      phases.push({ label: p.label, x0, x1: offset + n * per, local: x => `round ${Math.max(0, Math.ceil((x - x0) / per))}` });
      offset += n * per;
      continue;
    }
    const rows = p.rows(g);
    if (!rows.length) continue;
    const len = Math.max(1, ...rows.map(p.x));
    for (const r of rows) for (const [f, spec] of Object.entries(p.metrics)) add(spec, offset + p.x(r), r[f]);
    const x0 = offset;
    phases.push({ label: p.label, x0, x1: offset + len,
      local: x => `${p.key === "dagger" ? "round" : "epoch"} ${Math.round(x - x0)}` });
    offset += len;
  }
  return { phases, series };
}

const HIST_PREF = "viz.history.shown";
function histShown() {
  try { return JSON.parse(localStorage.getItem(HIST_PREF)) || {}; } catch { return {}; }
}
function setHistShown(name, on) {
  const s = histShown(); s[name] = on;
  try { localStorage.setItem(HIST_PREF, JSON.stringify(s)); } catch { /* storage unavailable: settings last for this visit */ }
}

function renderHistory() {
  const sel = $("#hist-student");
  const candidates = distillShown().filter(g => g.bc?.length || g.dagger?.length || g.history?.length || g.qbn_dagger?.length);
  if (!candidates.length) {
    sel.innerHTML = "";
    $("#hist-chips").innerHTML = "";
    $("#hist-status").hidden = true;
    historyChart($("#chart-history"), [], [], { empty: "No saved training history yet: run <code>fsm_distillation.py</code>." });
    return;
  }
  // Newest student first.
  const sorted = [...candidates].sort((a, b) => (b.student_id || "").localeCompare(a.student_id || "") || (b.run_id || "").localeCompare(a.run_id || ""));
  if (!sorted.some(g => g.id === state.histStudent)) state.histStudent = sorted[0].id;
  sel.innerHTML = sorted.map(g => `<option value="${g.id}" ${g.id === state.histStudent ? "selected" : ""}>${g.method} · ${ALG_LABEL(g.alg)} on ${g.map} · ${g.run_id ?? "legacy"}${g.student_id ? " · " + studentName(g) : ""}</option>`).join("");
  sel.onchange = () => { state.histStudent = sel.value; renderHistory(); };
  $("#hist-log").onchange = renderHistory;
  $("#hist-refresh").onclick = async () => {
    state.students = await api("/api/students").then(qbnOnly).catch(() => state.students);
    renderDistill(); renderDistillCharts();
  };

  const g = sorted.find(s => s.id === state.histStudent);
  $("#hist-status").hidden = g.final?.status !== "running";
  $("#hist-status").textContent = "still running, or stopped before finishing";

  const { phases, series } = buildHistory(g);
  const prefs = histShown();
  const all = Object.values(series);
  all.forEach((s, i) => s.color = `var(--s${i % 8 + 1})`);
  const isOn = s => prefs[s.name] ?? s.def;
  $("#hist-chips").innerHTML = ["pct", "loss"].map(axis => {
    const group = all.filter(s => s.axis === axis);
    if (!group.length) return "";
    return `<span class="chip-group">${axis === "pct" ? "Accuracy / win rate:" : "Losses (dashed):"}</span>` + group.map(s =>
      `<button class="chip ${isOn(s) ? "on" : ""}" data-name="${s.name}" aria-pressed="${isOn(s)}"><i class="swatch" style="background:${s.color}"></i>${s.name}</button>`).join("");
  }).join("");
  $("#hist-chips").querySelectorAll(".chip").forEach(b => b.addEventListener("click", () => {
    setHistShown(b.dataset.name, b.getAttribute("aria-pressed") !== "true");
    renderHistory();
  }));
  historyChart($("#chart-history"), phases, all.filter(isOn), {
    logLoss: $("#hist-log").checked, empty: "All metrics are hidden: click one above to show it." });
}

// Metrics recorded per QBN DAgger round (fsm_distillation.run_qbn_dagger).
const QD_METRICS = {
  alone_win_rate: { label: "Alone win rate", pct: true,
    note: "The network playing fully alone after each round, on the <em>same</em> QBN_DAGGER_EVAL_EPISODES games every round, so rounds are directly comparable. Round 0 is before DAgger. The headline curve: it should rise." },
  on_policy_accuracy: { label: "On-policy accuracy", pct: true,
    note: "Agreement with the expert's labels on the games collected <em>this</em> round, measured before training on them: how well the network acts in the situations it now reaches itself. The core DAgger signal." },
  val_mmn_accuracy: { label: "Accuracy on expert demos", pct: true,
    note: "Agreement on the held-out expert episodes after each round's fine-tuning. It should hold steady; a drop means the network is forgetting how the expert plays." },
  on_policy_q_regret: { label: "On-policy Q regret", pct: false,
    note: "With QBN_Q_TEMPERATURE &gt; 0: on the games collected this round, before training on them, the expert Q-value the network's choices give up, in typical Q gaps (0 = always an action the expert rates as highly as its own). Lower is better; unlike accuracy it ignores harmless near-ties." },
  val_q_regret: { label: "Q regret on expert demos", pct: false,
    note: "With QBN_Q_TEMPERATURE &gt; 0: the expert Q-value given up on the held-out expert episodes after each round, in typical Q gaps. Should hold steady or fall." },
  rollout_win_rate: { label: "Mixed rollout win rate", pct: true,
    note: "Win rate of the games collected each round, where each unit follows the expert with probability β. Early rounds are mostly expert play, so this falls towards the alone win rate as β → 0." },
  states_visited: { label: "States visited", pct: false,
    note: "Distinct state codes reached in each round's games (before minimisation). Shows whether the machine is growing as the network adapts." },
  symbols_visited: { label: "Symbols visited", pct: false,
    note: "Distinct observation symbols seen in each round's games." },
  train_ce: { label: "Training loss", pct: false,
    note: "Cross-entropy on all data so far at the end of each round's fine-tuning." },
  rows: { label: "Training rows", pct: false,
    note: "Labelled (unit, step) rows in the training set: the expert demos plus every DAgger game so far." },
};

// Students of the map selected at the top of the tab (used by the table and all charts below).
// Only QBN (FSM) students are shown; bc, dagger and tree students are left out of the viewer.
const qbnOnly = list => list.filter(g => g.method === "qbn");
const distillShown = () => state.students.filter(g => g.map === state.distillMap);

function renderDistillCharts() {
  if (!$("#tab-distill").classList.contains("active")) return;
  // Name the algorithm and teacher only when this map has more than one teacher.
  const one = new Set(distillShown().map(expertKey)).size <= 1;
  const label = g => `${g.method}${one ? "" : " · " + ALG_LABEL(g.alg) + (g.run_id ? " · " + g.run_id : "")}${studentTime(g) ? " · " + studentPretty(g) : ""}`;
  renderHistory();

  // QBN DAgger: one line per qbn student with QBN_DAGGER_ROUNDS > 0; metric selected in the card.
  const withQd = distillShown().filter(g => g.qbn_dagger?.length);
  const sel = $("#qd-metric");
  if (!sel.options.length) {
    sel.innerHTML = Object.entries(QD_METRICS).map(([k, d]) => `<option value="${k}">${d.label}</option>`).join("");
    sel.onchange = renderDistillCharts;
  }
  const metric = QD_METRICS[sel.value];
  $("#qd-note").innerHTML = metric.note;
  lineChart($("#chart-qbn-dagger"), withQd.map(g => {
    const rows = g.qbn_dagger.filter(r => r[sel.value] != null);
    return { name: label(g), color: `var(--s${withQd.indexOf(g) % 8 + 1})`,
             x: rows.map(r => r.round), y: rows.map(r => r[sel.value]) };
  }), { xLabel: "QBN DAgger round (0 = before)", yMin: metric.pct ? 0 : undefined, yMax: metric.pct ? 1 : undefined,
    yFmt: metric.pct ? fmt.pct : fmt.compact, xFmt: v => String(Math.round(v)), integerX: true,
    empty: "No QBN DAgger rounds yet: set <code>QBN_DAGGER_ROUNDS</code> above 0 in <code>.fsm_env</code> and run <code>METHOD=qbn</code>." });

  // Discovery curves: one line per qbn student that recorded one.
  const withDisc = distillShown().filter(g => g.discovery?.length);
  $("#discovery-card").hidden = false;
  for (const key of ["states", "symbols", "transitions"]) {
    lineChart($(`#chart-disc-${key}`), withDisc.map(g => ({
      name: label(g), color: `var(--s${withDisc.indexOf(g) % 8 + 1})`,
      x: g.discovery.map(r => r.episodes), y: g.discovery.map(r => r[key]),
    })), { xLabel: "training episodes", yMin: 0, yFmt: fmt.compact, xFmt: v => String(Math.round(v)), integerX: true,
      height: 220, empty: "No discovery curve yet: re-run <code>fsm_distillation.py</code> with <code>METHOD=qbn</code>." });
  }
}

// ---------------------------------------------------------------------------
// Stage 3: interpretable policy (FSM / tree)
// ---------------------------------------------------------------------------

const viewable = g => g.has_fsm || g.has_tree;

function openPolicy(id, kind, highlight) {
  const g = state.students.find(s => s.id === id);
  if (g) { state.policy.expert = expertKey(g); state.policy.student = g.id; }
  state.policy.highlight = highlight;
  showTab("policy");
}

async function renderPolicy() {
  // Teachers with at least one FSM or tree student.
  const experts = Object.fromEntries(Object.entries(expertOptions()).filter(([, o]) => o.students.some(viewable)));
  const keys = Object.keys(experts);
  const body = $("#policy-body");
  if (!keys.length) {
    $("#policy-expert").innerHTML = "";
    $("#policy-student").innerHTML = "";
    body.innerHTML = `<div class="empty">No interpretable model yet. Set <code>METHOD=tree</code> or <code>METHOD=qbn</code> in
      <code>config/fsm_distill/.fsm_env</code> and run <code>fsm_distillation.py</code>.<br>
      <code>qbn</code> needs demos with hidden states: re-save them with <code>simulation.py</code> first.</div>`;
    return;
  }
  if (!experts[state.policy.expert]) state.policy.expert = keys[0];
  const students = experts[state.policy.expert].students;
  const shown = students.filter(viewable);
  // Default: the newest FSM or tree student of this teacher.
  if (!shown.some(g => g.id === state.policy.student)) {
    state.policy.student = shown.reduce((a, b) => (studentTime(b) ?? "") >= (studentTime(a) ?? "") ? b : a).id;
  }
  const g = shown.find(s => s.id === state.policy.student);

  const esel = $("#policy-expert");
  esel.innerHTML = keys.map(k => `<option value="${k}" ${k === state.policy.expert ? "selected" : ""}>${experts[k].label}</option>`).join("");
  esel.onchange = () => { state.policy.expert = esel.value; state.policy.student = null; state.policy.highlight = null; renderPolicy(); };

  // All students of this teacher, grouped by kind; networks are listed but have no rule view.
  const opt = s => `<option value="${s.id}" ${s.id === g.id ? "selected" : ""} ${viewable(s) ? "" : "disabled"}>${s.method} · ${studentName(s)}${studentSummary(s) ? " · " + studentSummary(s) : ""}</option>`;
  const group = (label, list) => list.length ? `<optgroup label="${label}">${list.slice().reverse().map(opt).join("")}</optgroup>` : "";
  const ssel = $("#policy-student");
  ssel.innerHTML = group("FSM (QBN)", students.filter(s => s.has_fsm)) + group("Decision tree", students.filter(s => s.has_tree))
    + group("Networks (bc / dagger): no FSM or tree to show", students.filter(s => !viewable(s)));
  ssel.onchange = () => { state.policy.student = ssel.value; state.policy.highlight = null; renderPolicy(); };

  body.innerHTML = `<div class="empty">Loading…</div>`;
  try {
    if (g.has_fsm) renderFsm(body, g, await getFsm(g));
    else renderTree(body, g, await getTree(g));
    body.insertAdjacentHTML("afterbegin", studentHeader(g));
  } catch (err) {
    body.innerHTML = `<div class="empty">Couldn't load ${g.stem}: ${err.message}</div>`;
  }
}

/** Location of the student and the settings that produced it. */
function studentHeader(g) {
  const s = g.settings || {};
  const keys = g.method === "qbn"
    ? ["QBN_HIDDEN_LATENT", "QBN_OBS_LATENT", "QBN_QUANTISER", "QBN_OBS_INPUT", "QBN_MMN", "QBN_Q_TEMPERATURE", "QBN_ACTION_WEIGHT", "QBN_DAGGER_ROUNDS", "QBN_FINETUNE_EPOCHS", "QBN_MINIMISE"]
    : ["TREE_MAX_DEPTH", "TREE_MIN_SAMPLES_LEAF", "DAGGER_ROUNDS", "DAGGER_EPISODES_PER_ROUND"];
  const set = keys.filter(k => k in s).map(k => `<code>${k}=${s[k]}</code>`).join(" ");
  return `<p class="note" style="margin:0 0 12px"><span class="pill m-${g.method}">${g.method}</span>
    <code>${g.dir}</code>${set ? " · " + set : ""}</p>`;
}

// ---- FSM ----

function renderFsm(body, g, fsm) {
  const m = fsm.metrics || {};
  const names = fsm.action_names;
  const states = fsm.states.filter(s => s.visits > 0 || s.id === fsm.start_state);
  states.sort((a, b) => b.visits - a.visits);
  const byId = Object.fromEntries(fsm.states.map(s => [s.id, s]));
  const total = states.reduce((a, s) => a + s.visits, 0) || 1;

  // Collapse (from, symbol) -> to transitions into (from, to) edges; self-loops are shown as "stays".
  const edges = {}, selfLoops = {}, outTotal = {};
  for (const t of fsm.transitions) {
    outTotal[t.from] = (outTotal[t.from] || 0) + t.count;
    if (t.from === t.to) { selfLoops[t.from] = (selfLoops[t.from] || 0) + t.count; continue; }
    const k = `${t.from}>${t.to}`;
    (edges[k] ??= { from: t.from, to: t.to, count: 0, symbols: 0 }).count += t.count;
    edges[k].symbols++;
  }
  const topAction = s => {
    const e = Object.entries(s.action_counts).sort((a, b) => b[1] - a[1])[0];
    return e ? e[0] : "start";
  };

  const mse = v => v == null ? "—" : v.toPrecision(3);
  // Students saved before QBN_OBS_INPUT existed use raw.
  const obsInput = g.settings?.QBN_OBS_INPUT ?? "raw";

  body.innerHTML = `
    <div class="card">
      <div class="stats">
        ${stat(`${m.raw_states ?? "?"} → ${m.states ?? states.length}`, "states (before → after minimising)")}
        ${stat(m.obs_symbols ?? fsm.obs_symbols.length, "observation symbols")}
        ${stat(m.transitions ?? fsm.transitions.length, "transitions")}
        ${stat(pct(m.determinism), "determinism")}
        ${stat(pct(m.teacher_forced_accuracy), "teacher-forced accuracy")}
        ${stat(pct(m.closed_loop_accuracy), "closed-loop accuracy")}
        ${stat(pct(m.fallback_rate), "fallback rate")}
        ${stat(m.win_rate == null ? "—" : pct(m.win_rate), "win rate alone")}
        ${stat(mse(m.hidden_val_mse), "hidden QBN reconstruction error (val MSE)")}
        ${stat(mse(m.obs_val_mse), "observation QBN reconstruction error (val MSE)")}
      </div>
      <p class="note">Each circle is an FSM <b>state</b>: a cluster of the expert's GRU memory. A unit in that state takes the state's most common
        <b>legal</b> action (circle color = move / attack / stop; size = how often it was visited). Arrows are transitions, triggered by the
        quantised observation (<b>symbol</b>) the unit sees next; staying put isn't drawn. Click a state for details.
        <b>Closed-loop accuracy</b> is the FSM tracking its own state from observations alone; <b>fallback</b> is how often it met a
        (state, symbol) pair it never saw in training.</p>
    </div>
    <div class="card"><h3>QBN reconstruction error</h3>
      <div class="grid2">
        <div><h4 class="chart-title">Hidden QBN: GRU state h<sub>t</sub></h4><div id="chart-fsm-hidden-mse" class="chart"></div></div>
        <div><h4 class="chart-title">Observation QBN: ${obsInput === "features" ? "features f<sub>t</sub>" : "raw observation o<sub>t</sub>"}</h4><div id="chart-fsm-obs-mse" class="chart"></div></div>
      </div>
      <p class="note">Mean squared error between each QBN's input and its reconstruction from the ternary code, per epoch of QBN training.
        <b>Validation</b> uses held-out expert episodes; its last value is the number shown above. Both are measured <b>before</b> MMN
        fine-tuning and DAgger, which change the QBNs without a reconstruction loss. The two QBNs reconstruct different quantities, so
        their errors are not comparable with each other, nor is the observation error between <code>raw</code> and <code>features</code> students.</p>
    </div>
    <div class="policy-layout">
      <div class="card">
        <div class="row-controls">
          <label>States shown <input type="range" id="fsm-n" min="2" max="${states.length}" value="${Math.min(30, states.length)}"><span id="fsm-n-v"></span></label>
          <label>Hide transitions seen fewer than <input type="range" id="fsm-min" min="1" max="20" value="1"><span id="fsm-min-v"></span> times</label>
        </div>
        <svg class="fsm-svg" id="fsm-svg"></svg>
        <div class="keys">${["move", "attack", "stop"].map(c => `<span><i style="background:${ACT_COLOR[c]}"></i>${c}</span>`).join("")}
          <span><i style="background:none;border:3px solid var(--text)"></i>start state</span>
          ${state.policy.highlight != null ? `<span><i style="background:none;border:3px solid var(--warning)"></i>state from replay</span>` : ""}</div>
      </div>
      <div class="card side" id="fsm-side"></div>
    </div>`;

  // Reconstruction error per epoch, from the history in the student's metrics file.
  for (const [id, phase] of [["hidden", "hidden_qbn"], ["obs", "obs_qbn"]]) {
    const rows = hist(phase)(g);
    const line = (name, key, color) => ({ name, color, x: rows.map(r => r.epoch), y: rows.map(r => r[key]) });
    lineChart($(`#chart-fsm-${id}-mse`), [line("validation", "val_mse", "var(--s1)"), line("train", "train_mse", "var(--s2)")],
      { xLabel: "epoch", yLabel: "MSE", yMin: 0, yFmt: mse, integerX: true, empty: "No per-epoch history was saved for this student." });
  }

  let selected = state.policy.highlight ?? fsm.start_state;

  const side = () => {
    const s = byId[selected];
    if (!s) { $("#fsm-side").innerHTML = ""; return; }
    const out = fsm.transitions.filter(t => t.from === s.id).sort((a, b) => b.count - a.count);
    const inc = fsm.transitions.filter(t => t.to === s.id && t.from !== s.id).reduce((a, t) => a + t.count, 0);
    const counts = Object.entries(s.action_counts).sort((a, b) => b[1] - a[1]);
    $("#fsm-side").innerHTML = `
      <h4>State ${s.id} ${s.id === fsm.start_state ? '<span class="tag">start</span>' : ""} ${s.id === state.policy.highlight ? '<span class="tag">from replay</span>' : ""}</h4>
      <div class="stats">${stat(s.visits.toLocaleString(), "visits")}${stat(pct(s.visits / total), "of all unit-steps")}
        ${stat(outTotal[s.id] ? pct((selfLoops[s.id] || 0) / outTotal[s.id]) : "—", "stays in state")}</div>
      <h4>Actions the expert took here</h4>
      <div id="fsm-acts">${counts.length ? "" : '<p class="note">The start state never acts; units leave it on their first step.</p>'}</div>
      <h4>Transitions out (${out.length})</h4>
      <div class="list">${out.slice(0, 60).map(t => `<div><span>symbol <code>${fsm.obs_symbols[t.obs] ?? t.obs}</code> → ${t.to === s.id ? "stay" : `<span class="linkish" data-goto="${t.to}">state ${t.to}</span>`}</span><span>${t.count}×</span></div>`).join("") || "<div>none</div>"}</div>
      <p class="note">${inc.toLocaleString()} transitions lead into this state from other states.
        Symbols are the observation QBN's ternary codes (+ / 0 / −).</p>`;
    if (counts.length) {
      const n = counts.reduce((a, c) => a + c[1], 0);
      const top = counts.slice(0, 8).map(([a, c]) => ({ label: a, value: c / n, note: `${a}: ${c} of ${n} steps` }));
      $("#fsm-acts").innerHTML = "";
      top.forEach(t => {
        const row = document.createElement("div");
        hbars(row, [t], { color: actColor(t.label) });
        $("#fsm-acts").appendChild(row);
      });
    }
    $("#fsm-side").querySelectorAll("[data-goto]").forEach(el => el.addEventListener("click", () => { selected = +el.dataset.goto; ensureShown(selected); draw(); }));
  };

  const ensureShown = id => {
    if (id === fsm.start_state) return;  // always drawn
    const idx = states.findIndex(s => s.id === id);
    const n = $("#fsm-n");
    if (idx >= +n.value) n.value = idx + 1;
  };

  const draw = () => {
    const n = +$("#fsm-n").value, minCount = +$("#fsm-min").value;
    $("#fsm-n-v").textContent = n; $("#fsm-min-v").textContent = minCount;
    const shown = states.slice(0, n);
    if (!shown.some(s => s.id === fsm.start_state) && byId[fsm.start_state]) shown.push(byId[fsm.start_state]);
    const ids = new Set(shown.map(s => s.id));
    const es = Object.values(edges).filter(e => ids.has(e.from) && ids.has(e.to) && e.count >= minCount);
    drawGraph($("#fsm-svg"), shown, es, {
      start: fsm.start_state, selected, active: state.policy.highlight, color: s => s.id === fsm.start_state && !s.visits ? "var(--text-3)" : actColor(topAction(s)),
      label: s => topAction(s), maxVisits: states[0]?.visits || 1,
      onClick: id => { selected = id; draw(); },
      tip: s => `<b>State ${s.id}</b><br>${s.visits} visits · usually <b>${topAction(s)}</b><br>stays ${outTotal[s.id] ? pct((selfLoops[s.id] || 0) / outTotal[s.id]) : "—"}`,
      edgeTip: e => `state ${e.from} → state ${e.to}<br>${e.count}× via ${e.symbols} symbol${e.symbols > 1 ? "s" : ""}`,
    });
    side();
  };
  if (selected != null) ensureShown(selected);
  $("#fsm-n").addEventListener("input", draw);
  $("#fsm-min").addEventListener("input", draw);
  draw();
}

const layoutCache = {};
function drawGraph(svg, nodes, edges, o) {
  const W = svg.clientWidth || 800, H = svg.clientHeight || 600;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.innerHTML = "";

  // Force-directed layout (deterministic initial placement), cached per node and edge set.
  const key = nodes.map(n => n.id).join(",") + "|" + edges.length + "|" + W;
  let pos = layoutCache[key];
  if (!pos) {
    // Fruchterman-Reingold: repulsion k²/d between all pairs, attraction d²/k along edges,
    // displacement limited by a cooling temperature and kept within the frame.
    pos = {};
    nodes.forEach((n, i) => {
      const a = i * 2.39996, r = Math.sqrt((i + 0.5) / nodes.length);  // deterministic sunflower initialisation
      pos[n.id] = { x: W / 2 + Math.cos(a) * r * W * 0.45, y: H / 2 + Math.sin(a) * r * H * 0.45 };
    });
    const k = Math.sqrt(W * H / Math.max(nodes.length, 1)) * 0.45;
    const iters = 300;
    for (let it = 0; it < iters; it++) {
      const t = (W / 8) * (1 - it / iters) + 1;
      const disp = Object.fromEntries(nodes.map(n => [n.id, { x: 0, y: 0 }]));
      for (let i = 0; i < nodes.length; i++) for (let j = i + 1; j < nodes.length; j++) {
        const a = nodes[i].id, b = nodes[j].id;
        const dx = pos[a].x - pos[b].x, dy = pos[a].y - pos[b].y, d = Math.max(Math.hypot(dx, dy), 1);
        const f = k * k / d;
        disp[a].x += dx / d * f; disp[a].y += dy / d * f; disp[b].x -= dx / d * f; disp[b].y -= dy / d * f;
      }
      for (const e of edges) {
        const dx = pos[e.to].x - pos[e.from].x, dy = pos[e.to].y - pos[e.from].y, d = Math.max(Math.hypot(dx, dy), 1);
        const f = d * d / k;
        disp[e.from].x += dx / d * f; disp[e.from].y += dy / d * f; disp[e.to].x -= dx / d * f; disp[e.to].y -= dy / d * f;
      }
      for (const n of nodes) {
        const p = pos[n.id], v = disp[n.id];
        v.x += (W / 2 - p.x) * 0.3; v.y += (H / 2 - p.y) * 0.3;  // gravity keeps disconnected components near the centre
        const len = Math.max(Math.hypot(v.x, v.y), 1e-9), step = Math.min(len, t);
        p.x = p.x + v.x / len * step;
        p.y = p.y + v.y / len * step;
      }
    }
    // Fit the layout to the box.
    const xs = nodes.map(n => pos[n.id].x), ys = nodes.map(n => pos[n.id].y);
    const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
    const pad = 40;
    for (const n of nodes) {
      pos[n.id].x = pad + (pos[n.id].x - x0) / ((x1 - x0) || 1) * (W - 2 * pad);
      pos[n.id].y = pad + (pos[n.id].y - y0) / ((y1 - y0) || 1) * (H - 2 * pad);
    }
    layoutCache[key] = pos;
  }

  const defs = svgEl("defs", {}, svg);
  for (const [id, color] of [["arrow", "var(--text-3)"], ["arrow-hl", "var(--text)"]]) {
    const mk = svgEl("marker", { id, viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 9, markerHeight: 9,
      markerUnits: "userSpaceOnUse", orient: "auto-start-reverse" }, defs);
    svgEl("path", { d: "M0,0 L10,5 L0,10 z", style: `fill:${color}` }, mk);
  }
  const radius = n => 9 + 15 * Math.sqrt((n.visits || 0) / o.maxVisits);
  const maxC = Math.max(...edges.map(e => e.count), 1);
  const gE = svgEl("g", {}, svg), gN = svgEl("g", {}, svg);
  const byId = Object.fromEntries(nodes.map(n => [n.id, n]));

  for (const e of edges) {
    const a = pos[e.from], b = pos[e.to];
    const dx = b.x - a.x, dy = b.y - a.y, d = Math.hypot(dx, dy) || 1;
    const ra = radius(byId[e.from]), rb = radius(byId[e.to]) + 3;
    // Curve edges so that A->B and B->A do not overlap.
    const nx = -dy / d, ny = dx / d, bend = Math.min(30, d * 0.15);
    const sx = a.x + dx / d * ra, sy = a.y + dy / d * ra, tx = b.x - dx / d * rb, ty = b.y - dy / d * rb;
    const cx = (sx + tx) / 2 + nx * bend, cy = (sy + ty) / 2 + ny * bend;
    const hl = e.from === o.selected || e.to === o.selected;
    const p = svgEl("path", {
      d: `M${sx},${sy} Q${cx},${cy} ${tx},${ty}`, class: `edge${hl ? " hl" : ""}`,
      "stroke-width": 1 + 3 * Math.log1p(e.count) / Math.log1p(maxC), "marker-end": `url(#${hl ? "arrow-hl" : "arrow"})`,
    }, gE);
    p.addEventListener("mousemove", ev => tooltip.show(o.edgeTip(e), ev.clientX, ev.clientY));
    p.addEventListener("mouseleave", () => tooltip.hide());
    p.style.pointerEvents = "stroke";
  }
  for (const n of nodes) {
    const p = pos[n.id];
    const cls = ["node", n.id === o.start ? "start" : "", n.id === o.selected ? "sel" : "", n.id === o.active ? "active" : ""].join(" ");
    const g = svgEl("g", { class: cls, transform: `translate(${p.x},${p.y})` }, gN);
    svgEl("circle", { r: radius(n), style: `fill:${o.color(n)}` }, g);
    svgEl("text", { y: 4, style: "fill:#fff;font-weight:600" }, g).textContent = n.id;
    // Label the action only on larger states (or when there are few states); otherwise it appears on hover.
    if (nodes.length <= 20 || radius(n) >= 15 || n.id === o.selected || n.id === o.active) {
      svgEl("text", { y: radius(n) + 12 }, g).textContent = o.label(n);
    }
    g.addEventListener("click", () => o.onClick(n.id));
    g.addEventListener("mousemove", ev => tooltip.show(o.tip(n), ev.clientX, ev.clientY));
    g.addEventListener("mouseleave", () => tooltip.hide());
  }
}

// ---- Decision tree ----

function renderTree(body, g, t) {
  const f = g.final || {};
  const nodes = t.nodes;
  const parent = {};
  nodes.forEach(n => { if (n.left != null) { parent[n.left] = n.id; parent[n.right] = n.id; } });
  const hl = state.policy.highlight;
  const path = new Set();
  for (let id = hl; id != null; id = parent[id]) path.add(id);

  body.innerHTML = `
    <div class="card">
      <div class="stats">
        ${stat(t.depth, "depth")}${stat(t.leaves, "leaves (rules)")}
        ${stat(pct(f.masked_accuracy), "masked agreement")}${stat(f.win_rate == null ? "—" : pct(f.win_rate), "win rate alone")}
      </div>
      <p class="note">Read from the top: at each test, a unit goes to <b>yes</b> if its observation satisfies the condition, else <b>no</b>,
        until it reaches a leaf. The leaf's bar shows how often the expert took each action there; the unit takes the most frequent <b>legal</b> one.
        Positions are relative to the unit, divided by its sight range. The tree has no memory: as an FSM it is a single state.</p>
    </div>
    <div class="policy-layout">
      <div class="card">
        <div class="row-controls"><button class="btn" id="t-expand">Expand all</button><button class="btn" id="t-collapse">Collapse to depth 2</button></div>
        <div class="tree" id="tree"></div>
      </div>
      <div class="card side" id="tree-side"><p class="note">Click a test or a leaf to see the full rule and its action mix.</p></div>
    </div>`;

  const mini = dist => `<span class="mini">${Object.entries(dist).sort((a, b) => b[1] - a[1]).map(([a, p]) =>
    `<span style="width:${p * 100}%;background:${actColor(a)}" title="${a} ${pct(p)}"></span>`).join("")}</span>`;

  const build = (id, depth, branch) => {
    const n = nodes[id];
    const li = document.createElement("li");
    const leaf = n.left == null;
    const open = path.has(id) || depth < 2;
    li.innerHTML = `<span class="tnode ${path.has(id) ? "hl" : ""}" data-id="${id}">
      <span class="toggle">${leaf ? "" : open ? "▾" : "▸"}</span>
      ${branch ? `<span class="branch">${branch}</span>` : ""}
      ${leaf ? `${actPill(n.action)} <span class="n">${pct(n.dist[n.action])}</span>`
             : `<span class="cond"><code>${n.feature} ≤ ${n.threshold}</code></span>`}
      ${mini(n.dist)} <span class="n">n=${n.samples.toLocaleString()}</span></span>`;
    if (!leaf) {
      const ul = document.createElement("ul");
      ul.hidden = !open;
      ul.append(build(n.left, depth + 1, "yes"), build(n.right, depth + 1, "no"));
      li.appendChild(ul);
    }
    return li;
  };
  const root = document.createElement("ul");
  root.appendChild(build(0, 0, ""));
  $("#tree").appendChild(root);

  const showSide = id => {
    const rules = [];
    for (let c = id, p = parent[c]; p != null; c = p, p = parent[c]) {
      const pn = nodes[p];
      rules.unshift(`<code>${pn.feature} ${pn.left === c ? "≤" : ">"} ${pn.threshold}</code>`);
    }
    const n = nodes[id];
    $("#tree-side").innerHTML = `<h4>${n.left == null ? "Leaf" : "Test"} ${id} ${id === hl ? '<span class="tag">from replay</span>' : ""}</h4>
      <div class="stats">${stat(n.samples.toLocaleString(), "training rows reach here")}</div>
      <h4>Rule</h4><div class="list">${rules.map(r => `<div>${r}</div>`).join("") || "<div>(root: every unit)</div>"}</div>
      <h4>Action mix</h4><div id="tree-acts"></div>`;
    const acts = $("#tree-acts");
    Object.entries(n.dist).sort((a, b) => b[1] - a[1]).forEach(([a, p]) => {
      const row = document.createElement("div"); hbars(row, [{ label: a, value: p }], { color: actColor(a) }); acts.appendChild(row);
    });
  };

  $("#tree").addEventListener("click", ev => {
    const el = ev.target.closest(".tnode");
    if (!el) return;
    const ul = el.parentElement.querySelector(":scope > ul");
    if (ul && ev.target.closest(".toggle, .cond, .branch")) {
      ul.hidden = !ul.hidden;
      el.querySelector(".toggle").textContent = ul.hidden ? "▸" : "▾";
    }
    document.querySelectorAll("#tree .tnode.sel").forEach(x => x.classList.remove("sel"));
    showSide(+el.dataset.id);
  });
  const setAll = maxDepth => document.querySelectorAll("#tree ul ul").forEach(ul => {
    let d = 0; for (let p = ul.parentElement; p && p.id !== "tree"; p = p.parentElement) if (p.tagName === "UL") d++;
    ul.hidden = d > maxDepth;
    ul.parentElement.querySelector(":scope > .tnode .toggle").textContent = ul.hidden ? "▸" : "▾";
  });
  $("#t-expand").onclick = () => setAll(99);
  $("#t-collapse").onclick = () => setAll(2);
  if (hl != null && nodes[hl]) {
    showSide(hl);
    $(`#tree .tnode[data-id="${hl}"]`)?.scrollIntoView({ block: "center" });
  }
}

// ---------------------------------------------------------------------------
// Replay
// ---------------------------------------------------------------------------

const player = { data: null, f: 0, playing: false, speed: 4, sel: null, last: 0, raf: null, lastInt: -1 };

const pick = { run: null, student: null };  // remembered between renders

/** Replays are grouped by run (map, algorithm, run ID), then by player (the teacher in an eval
 * folder, or a student by folder and method), then listed by episode. */
function renderReplayList() {
  const runSel = $("#replay-run"), stuSel = $("#replay-student"), epSel = $("#replay-select");
  if (!state.replays.length) {
    for (const el of [runSel, stuSel, epSel]) el.innerHTML = "";
    $("#replay-body").innerHTML = `<div class="empty">No replays yet. They are saved to <code>src/output/&lt;map&gt;/&lt;alg&gt;/&lt;time&gt;/</code> by
      <code>simulation.py</code> (first <code>REPLAY_EPISODES</code> episodes of the expert) and by <code>fsm_distillation.py</code>
      (the student's final solo episodes).</div>`;
    return;
  }
  // alg_dir is the run's location (blue/qmix, red/vdn/vs-blue-qmix-fsm-h5o4), which separates red
  // runs from teachers of the same algorithm.
  const runKey = r => `${r.map}|${r.alg_dir ?? r.alg}|${r.run}`;
  const isRed = r => r.team === "red_team";
  const runs = {};
  const against = r => isRed(r) && r.alg_dir?.includes("/vs-") ? ` vs ${opponentLabel(r.alg_dir.split("/vs-")[1])}` : "";
  for (const r of state.replays) (runs[runKey(r)] ??= { label: `${r.map} · ${isRed(r) ? "Red " : ""}${ALG_LABEL(r.alg)}${against(r)} · ${prettyTime(r.run)}`, replays: [] }).replays.push(r);
  if (!runs[pick.run]) pick.run = Object.keys(runs)[0];
  runSel.innerHTML = Object.entries(runs).map(([k, o]) => `<option value="${k}" ${k === pick.run ? "selected" : ""}>${o.label}</option>`).join("");

  // Players within this run.
  const players = {};
  const stuKey = r => r.folder === "eval" ? "expert" : `${r.folder}|${r.policy}`;
  for (const r of runs[pick.run].replays) {
    const [, kind, stu] = r.folder.split("/");  // students/<kind>/<student>, if in one
    const label = r.folder === "eval" ? (isRed(r) ? `None (red ${ALG_LABEL(r.alg)} vs the blue FSM)` : "None (expert plays)")
      // <run>/eval_vs_<opponent>: against an opponent other than the run's own.
      : r.folder.startsWith("eval_vs_") ? (isRed(r)
        ? `None (red ${ALG_LABEL(r.alg)} vs ${opponentLabel(r.folder.slice("eval_vs_".length))})`
        : `None (expert vs ${opponentLabel(r.folder.slice("eval_vs_".length))} as red)`)
      : `${r.policy} · ${stu ? `${kind} · ${prettyTime(stu)}` : "older, unversioned"}`;
    (players[stuKey(r)] ??= { label, replays: [] }).replays.push(r);
  }
  // Teacher first, then students, newest first.
  const keys = Object.keys(players).sort((a, b) => (a === "expert" ? -1 : b === "expert" ? 1 : b.localeCompare(a)));
  if (!players[pick.student]) pick.student = keys[0];
  stuSel.innerHTML = keys.map(k => `<option value="${k}" ${k === pick.student ? "selected" : ""}>${players[k].label}</option>`).join("");

  const eps = players[pick.student].replays.slice().sort((a, b) => a.episode - b.episode);
  const prev = epSel.value;
  epSel.innerHTML = eps.map(r => `<option value="${r.path}">Episode ${r.episode} · ${r.won ? "won" : "lost"} in ${r.steps - 1} steps</option>`).join("");

  runSel.onchange = () => { pick.run = runSel.value; pick.student = null; renderReplayList(); };
  stuSel.onchange = () => { pick.student = stuSel.value; renderReplayList(); };
  epSel.onchange = () => loadReplay(epSel.value);
  if (eps.some(r => r.path === prev)) epSel.value = prev;
  else loadReplay(epSel.value);
}

function alertMissing(model) {
  const note = document.createElement("p");
  note.className = "warn";
  note.textContent = `The model ${model} that played this replay is no longer in a students folder.`;
  $("#r-blue").before(note);
}

async function loadReplay(path) {
  const d = await api(`/api/replay?path=${encodeURIComponent(path)}`);
  // Zoom to the area the units occupy during the episode (square, with a margin).
  const xs = d.frames.flatMap(f => f.pos.map(p => p[0])), ys = d.frames.flatMap(f => f.pos.map(p => p[1]));
  const margin = 3, size = Math.min(Math.max(d.env.width, d.env.height),
    Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys)) + 2 * margin);
  const cx = (Math.max(...xs) + Math.min(...xs)) / 2, cy = (Math.max(...ys) + Math.min(...ys)) / 2;
  Object.assign(player, { data: d, f: 0, playing: false, sel: null, lastInt: -1,
    entry: state.replays.find(r => r.path === path), view: { x0: cx - size / 2, y0: cy - size / 2, size } });
  const kind = d.meta.student_kind;
  const disagree = d.frames.map((fr, i) => fr.act && fr.expert && fr.act.some((a, j) => a !== fr.expert[j] && fr.alive[j]) ? i : -1).filter(i => i >= 0);
  const isStudent = d.meta.policy !== "expert";
  // A red team trained against the blue FSM: "won" and "return" are red's, and actions are not recorded.
  const red = d.meta.team === "red_team";
  // Blue's identity: the FSM red trained against (blue-qmix-fsm-h5o4) or a trained network (blue-qmix).
  const blueName = !red ? "learned" : opponentLabel(d.meta.enemy || "fsm");
  const winner = red ? (d.meta.won ? "Red won" : "Red lost") : (d.meta.won ? "Blue won" : "Blue lost");
  $("#replay-body").innerHTML = `
    <div class="replay-layout">
      <div class="card">
        <div class="map-wrap"><canvas class="map" id="map"></canvas></div>
        <div class="controls">
          <button class="btn" id="r-start" title="Restart">|◀</button>
          <button class="btn" id="r-back" title="Step back (←)">◀</button>
          <button class="btn" id="r-play" title="Play / pause (space)">▶ Play</button>
          <button class="btn" id="r-fwd" title="Step forward (→)">▶|</button>
          <input type="range" id="r-slider" min="0" max="${d.frames.length - 1}" step="0.01" value="0">
          <span class="step-label" id="r-step"></span>
          <div class="seg" id="r-speed">${[1, 2, 4, 8].map(s => `<button data-s="${s}" class="${s === player.speed ? "active" : ""}">${s}×</button>`).join("")}</div>
          ${videoFormat() ? `<button class="btn" id="r-video" title="Record this episode at the selected speed and download it. Keep this tab visible while it records.">⬇ Download ${videoFormat().ext.toUpperCase()}</button>`
            : `<span class="note">This browser can't record video.</span>`}
        </div>
        ${isStudent && disagree.length ? `<div class="ticks" id="r-ticks">${disagree.map(i => `<span style="left:${i / Math.max(d.frames.length - 1, 1) * 100}%"></span>`).join("")}</div>
          <p class="note"><span class="mismatch">▍</span> steps where at least one unit's action differs from what the expert would have done.</p>` : ""}
        <div class="keys"><span><i style="background:var(--blue-team)"></i>blue (${blueName})</span><span><i style="background:var(--red-team)"></i>red (${red ? "learned" : opponentLabel(d.meta.enemy)})</span>
          <span>lines: attacks this step · click a unit to show its attack (solid) and sight (dashed) range</span></div>
      </div>
      <div class="card side">
        <div class="banner ${d.meta.won ? "won" : "lost"}">${winner} · ${d.meta.steps - 1} steps · ${red ? "red's " : ""}return ${d.meta.return}</div>
        <p class="note" style="margin-top:0">${red ? (!d.meta.enemy || d.meta.enemy === "fsm" || d.meta.enemy.includes("-fsm-")
            ? `Red ${ALG_LABEL(d.meta.alg)} (learned) playing against the ${blueName}. Actions aren't recorded for red runs; attacks are.`
            : `Red ${ALG_LABEL(d.meta.alg)} (learned) playing against the ${blueName}. Blue's actions are shown; red's attacks are.`) :
          d.meta.policy === "expert" ? `Expert (${ALG_LABEL(d.meta.alg)}) playing.` :
          `Student <span class="pill m-${d.meta.policy}">${d.meta.policy}</span> playing alone; “expert” is what ${ALG_LABEL(d.meta.alg)} would have done.`}
          ${kind ? ` Click a ${kind === "fsm" ? "state" : "leaf"} to open it in the ${kind === "fsm" ? "FSM" : "tree"} view (ids refer to the model saved with this run).` : ""}</p>
        <h4>Blue units</h4><div class="units" id="r-blue"></div>
        <h4>Red units</h4><div class="units" id="r-red"></div>
      </div>
    </div>`;

  $("#r-play").onclick = () => togglePlay();
  if ($("#r-video")) $("#r-video").onclick = () => recordVideo();
  $("#r-start").onclick = () => { player.f = 0; player.playing = false; drawFrame(); };
  $("#r-back").onclick = () => { player.playing = false; player.f = Math.max(0, Math.ceil(player.f) - 1); drawFrame(); };
  $("#r-fwd").onclick = () => { player.playing = false; player.f = Math.min(d.frames.length - 1, Math.floor(player.f) + 1); drawFrame(); };
  $("#r-slider").oninput = e => { player.playing = false; player.f = +e.target.value; drawFrame(); };
  $("#r-speed").querySelectorAll("button").forEach(b => b.onclick = () => {
    player.speed = +b.dataset.s; $("#r-speed").querySelectorAll("button").forEach(x => x.classList.toggle("active", x === b));
  });
  $("#map").addEventListener("click", ev => {
    const c = ev.target, r = c.getBoundingClientRect();
    const { s, x0, y0 } = mapScale(c);
    const x = x0 + (ev.clientX - r.left) / s, y = y0 + (r.height - (ev.clientY - r.top)) / s;
    const fr = d.frames[Math.floor(player.f)];
    let best = null, bd = 1.2;
    fr.pos.forEach((p, i) => { const dd = Math.hypot(p[0] - x, p[1] - y); if (dd < bd) { bd = dd; best = i; } });
    player.sel = best === player.sel ? null : best; player.lastInt = -1; drawFrame();
  });
  new ResizeObserver(() => drawFrame()).observe($("#map"));
  drawFrame();
}

function togglePlay() {
  const p = player;
  if (!p.data) return;
  if (p.f >= p.data.frames.length - 1) p.f = 0;
  p.playing = !p.playing;
  p.last = performance.now();
  if (p.playing) requestAnimationFrame(tick);
  drawFrame();
}
function tick(now) {
  const p = player;
  if (!p.playing) return;
  p.f = Math.min(p.data.frames.length - 1, p.f + (now - p.last) / 1000 * p.speed);
  p.last = now;
  if (p.f >= p.data.frames.length - 1) p.playing = false;
  drawFrame();
  if (p.playing) requestAnimationFrame(tick);
}

function mapScale(canvas) {
  const v = player.view;
  return { s: canvas.clientWidth / v.size, x0: v.x0, y0: v.y0 };
}

const cssColor = () => {
  const css = getComputedStyle(document.documentElement);
  return n => css.getPropertyValue(n).trim();
};

function drawFrame() {
  const p = player, d = p.data;
  const canvas = $("#map");
  if (!d || !canvas) return;
  const dpr = devicePixelRatio || 1;
  const Wc = canvas.clientWidth, Hc = canvas.clientHeight;
  if (canvas.width !== Math.round(Wc * dpr)) { canvas.width = Math.round(Wc * dpr); canvas.height = Math.round(Hc * dpr); }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  paintMap(ctx, Wc, Hc, p.f, p.sel, cssColor());

  const i = Math.floor(p.f);
  $("#r-slider").value = p.f;
  $("#r-play").textContent = p.playing ? "❚❚ Pause" : "▶ Play";
  $("#r-step").textContent = `step ${i} / ${d.frames.length - 1}`;
  if (i !== p.lastInt) { p.lastInt = i; renderUnits(i); }
}

/** Draw the battlefield at fractional step f into a Wc × Hc area of ctx (origin at its top-left). */
function paintMap(ctx, Wc, Hc, f, sel, col) {
  const p = { f, sel }, d = player.data;
  ctx.fillStyle = col("--map-bg");
  ctx.fillRect(0, 0, Wc, Hc);
  const { x0, y0, size } = player.view;
  const sx = Wc / size;
  const X = x => (x - x0) * sx, Y = y => Hc - (y - y0) * sx;

  // Grid every 2 map units, and the map edge (units moving into it die when walls_cause_death is set).
  ctx.strokeStyle = col("--grid"); ctx.lineWidth = 1;
  for (let g = Math.ceil(x0 / 2) * 2; g < x0 + size; g += 2) { ctx.beginPath(); ctx.moveTo(X(g), 0); ctx.lineTo(X(g), Hc); ctx.stroke(); }
  for (let g = Math.ceil(y0 / 2) * 2; g < y0 + size; g += 2) { ctx.beginPath(); ctx.moveTo(0, Y(g)); ctx.lineTo(Wc, Y(g)); ctx.stroke(); }
  ctx.strokeStyle = col("--text-3"); ctx.lineWidth = 2;
  ctx.strokeRect(X(0), Y(d.env.height), d.env.width * sx, d.env.height * sx);
  ctx.fillStyle = col("--text-3"); ctx.font = "11px system-ui"; ctx.textAlign = "left"; ctx.textBaseline = "top";
  ctx.fillText(`${size.toFixed(0)} × ${size.toFixed(0)} map units shown (map is ${d.env.width} × ${d.env.height})`, 8, 8);

  const i = Math.floor(p.f), a = p.f - i;
  const A = d.frames[i], B = d.frames[Math.min(i + 1, d.frames.length - 1)];
  const nA = d.env.num_allies;
  const pos = A.pos.map((pa, k) => [pa[0] + (B.pos[k][0] - pa[0]) * a, pa[1] + (B.pos[k][1] - pa[1]) * a]);
  const hp = A.hp.map((h, k) => h + (B.hp[k] - h) * a);
  const teamCol = k => k < nA ? col("--blue-team") : col("--red-team");

  // Ranges of the selected unit.
  if (p.sel != null && A.alive[p.sel]) {
    const [ux, uy] = pos[p.sel];
    ctx.strokeStyle = teamCol(p.sel); ctx.globalAlpha = 0.6;
    ctx.setLineDash([]); ctx.beginPath(); ctx.arc(X(ux), Y(uy), d.env.attack_range[p.sel] * sx, 0, 2 * Math.PI); ctx.stroke();
    ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.arc(X(ux), Y(uy), d.env.sight_range[p.sel] * sx, 0, 2 * Math.PI); ctx.stroke();
    ctx.setLineDash([]); ctx.globalAlpha = 1;
  }

  // Attacks made during this step (recorded on the next frame).
  B.target.forEach((t, k) => {
    if (t < 0 || !A.alive[k] || i === d.frames.length - 1) return;
    ctx.strokeStyle = teamCol(k); ctx.lineWidth = 2; ctx.globalAlpha = 0.35 + 0.5 * (1 - a);
    ctx.beginPath(); ctx.moveTo(X(pos[k][0]), Y(pos[k][1])); ctx.lineTo(X(pos[t][0]), Y(pos[t][1])); ctx.stroke();
    ctx.globalAlpha = 1;
  });

  // units
  pos.forEach(([x, y], k) => {
    const alive = A.alive[k] && (a < 0.5 || B.alive[k]);
    const r = Math.max(7, d.env.radius[k] * sx);
    if (!alive) {
      ctx.strokeStyle = col("--text-3"); ctx.lineWidth = 2; ctx.globalAlpha = 0.5;
      const s = 4; ctx.beginPath(); ctx.moveTo(X(x) - s, Y(y) - s); ctx.lineTo(X(x) + s, Y(y) + s); ctx.moveTo(X(x) + s, Y(y) - s); ctx.lineTo(X(x) - s, Y(y) + s); ctx.stroke();
      ctx.globalAlpha = 1; return;
    }
    ctx.fillStyle = teamCol(k);
    ctx.beginPath(); ctx.arc(X(x), Y(y), r, 0, 2 * Math.PI); ctx.fill();
    ctx.lineWidth = 2; ctx.strokeStyle = k === p.sel ? col("--text") : col("--surface"); ctx.stroke();
    ctx.fillStyle = "#fff"; ctx.font = `600 ${Math.max(10, Math.min(14, r))}px system-ui`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText(k < nA ? k : k - nA, X(x), Y(y) + 0.5);
    // Health bar.
    const w = Math.max(20, r * 2), bx = X(x) - w / 2, by = Y(y) - r - 7;
    ctx.fillStyle = col("--surface-2"); ctx.fillRect(bx, by, w, 3.5);
    ctx.fillStyle = hp[k] > 0.5 ? col("--good") : hp[k] > 0.25 ? col("--warning") : col("--critical");
    ctx.fillRect(bx, by, w * Math.max(0, hp[k]), 3.5);
  });
}

// ---- Video export ----

/** Best recordable format in this browser: MP4 (Chrome 126+, Safari), otherwise WebM (Firefox). */
function videoFormat() {
  if (typeof MediaRecorder === "undefined") return null;
  const types = [["video/mp4;codecs=avc1.42E01E", "mp4"], ["video/mp4", "mp4"],
                 ["video/webm;codecs=vp9", "webm"], ["video/webm", "webm"]];
  const t = types.find(([m]) => MediaRecorder.isTypeSupported(m));
  return t ? { mime: t[0], ext: t[1] } : null;
}

/**
 * Replay the episode on an offscreen canvas (title bar and map), record it in real time at the
 * selected speed, and download it. Because recording is real-time, the tab must remain visible.
 */
async function recordVideo() {
  const d = player.data, fmtv = videoFormat(), btn = $("#r-video");
  if (!d || !fmtv || btn.disabled) return;
  player.playing = false;

  const W = 800, HEAD = 96, H = W + HEAD, FPS = 30, speed = player.speed, HOLD = 1.5;
  const canvas = document.createElement("canvas");
  canvas.width = W; canvas.height = H;
  const ctx = canvas.getContext("2d");
  const col = cssColor();
  const last = d.frames.length - 1, nA = d.env.num_allies;
  const who = d.meta.policy === "expert" ? `${ALG_LABEL(d.meta.alg)} expert` : `${d.meta.policy} student of ${ALG_LABEL(d.meta.alg)}`;
  const title = `${who} · ${d.meta.map} · episode ${d.meta.episode}`;

  const paint = f => {
    const i = Math.floor(f), fr = d.frames[i];
    ctx.fillStyle = col("--surface"); ctx.fillRect(0, 0, W, HEAD);
    ctx.fillStyle = col("--text"); ctx.font = "600 22px system-ui"; ctx.textAlign = "left"; ctx.textBaseline = "top";
    ctx.fillText(title, 20, 16);
    const blue = fr.alive.slice(0, nA).reduce((a, b) => a + b, 0), red = fr.alive.slice(nA).reduce((a, b) => a + b, 0);
    ctx.font = "16px system-ui"; ctx.fillStyle = col("--text-2");
    ctx.fillText(`step ${i} / ${last}`, 20, 52);
    ctx.fillStyle = col("--blue-team"); ctx.fillText(`● blue ${blue} alive`, 150, 52);
    ctx.fillStyle = col("--red-team"); ctx.fillText(`● red ${red} alive`, 290, 52);
    if (i === last) {
      ctx.textAlign = "right"; ctx.font = "700 20px system-ui";
      ctx.fillStyle = d.meta.won ? col("--good") : col("--critical");
      ctx.fillText(d.meta.won ? "BLUE WON" : "BLUE LOST", W - 20, 50);
    }
    ctx.save(); ctx.translate(0, HEAD);
    paintMap(ctx, W, W, f, null, col);
    ctx.restore();
  };

  const stream = canvas.captureStream(FPS);
  const rec = new MediaRecorder(stream, { mimeType: fmtv.mime, videoBitsPerSecond: 4_000_000 });
  const chunks = [];
  rec.ondataavailable = e => e.data.size && chunks.push(e.data);
  const done = new Promise(res => rec.onstop = res);

  btn.disabled = true;
  const label = btn.textContent;
  const duration = last / speed + HOLD;
  paint(0);
  rec.start(250);
  const t0 = performance.now();
  await new Promise(res => {
    const step = () => {
      const t = (performance.now() - t0) / 1000;
      paint(Math.min(last, t * speed));
      btn.textContent = `Recording ${Math.min(100, Math.round(t / duration * 100))}%`;
      if (t >= duration) return res();
      requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  });
  rec.stop();
  await done;
  stream.getTracks().forEach(t => t.stop());

  const blob = new Blob(chunks, { type: fmtv.mime.split(";")[0] });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `${d.meta.map}_${d.meta.alg}_${d.meta.policy}_ep${String(d.meta.episode).padStart(3, "0")}_${player.entry?.run ?? "run"}.${fmtv.ext}`;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 10_000);
  btn.textContent = label; btn.disabled = false;
}

function renderUnits(i) {
  const d = player.data, fr = d.frames[i], nA = d.env.num_allies, names = d.action_names;
  const kind = d.meta.student_kind;
  const row = (k, html) => `<div class="unit ${fr.alive[k] ? "" : "dead"} ${player.sel === k ? "sel" : ""}" data-k="${k}">
    <span><i class="swatch" style="background:${k < nA ? "var(--blue-team)" : "var(--red-team)"}"></i>${k < nA ? "B" : "R"}${k < nA ? k : k - nA}</span>
    <div class="hp"><span style="width:${fr.hp[k] * 100}%;background:${fr.hp[k] > .5 ? "var(--good)" : fr.hp[k] > .25 ? "var(--warning)" : "var(--critical)"}"></span></div>
    <span class="what">${html}</span></div>`;
  const tname = t => t < 0 ? "" : t < nA ? `B${t}` : `R${t - nA}`;

  const nxt = d.frames[Math.min(i + 1, d.frames.length - 1)];
  const attacks = k => nxt.target[k] >= 0 && i < d.frames.length - 1 ? ` · attacks <b>${tname(nxt.target[k])}</b>` : "";
  $("#r-blue").innerHTML = Array.from({ length: nA }, (_, k) => {
    if (!fr.alive[k]) return row(k, "dead");
    // No recorded actions: the final frame, or a red team's replay (attacks are shown instead).
    if (!fr.act) return row(k, i === d.frames.length - 1 ? `${d.env.unit_type[k]} · end of episode` : `${d.env.unit_type[k]}${attacks(k)}`);
    const act = names[fr.act[k]], exp = names[fr.expert?.[k]];
    const differs = fr.expert && fr.act[k] !== fr.expert[k];
    const st = fr.sstate ? ` · <span class="linkish" data-state="${fr.sstate[k]}">${kind === "fsm" ? "state" : "leaf"} ${fr.sstate[k]}</span>` : "";
    return row(k, `<b>${act}</b>${differs ? ` <span class="mismatch">expert: ${exp}</span>` : ""}${st}`);
  }).join("");
  $("#r-red").innerHTML = Array.from({ length: d.env.num_enemies }, (_, j) => {
    const k = nA + j;
    return row(k, fr.alive[k] ? `${d.env.unit_type[k]}${attacks(k)}` : "dead");
  }).join("");

  document.querySelectorAll("#r-blue .unit, #r-red .unit").forEach(el => el.addEventListener("click", ev => {
    if (ev.target.dataset.state != null) {
      // The model that played this replay: its own student folder; otherwise (older replays) the
      // same run's students folder; otherwise the newest match.
      const matches = state.students.filter(s => s.stem === d.meta.model);
      const sameRun = matches.filter(s => s.run_id === player.entry?.run);
      const g = (d.meta.student && sameRun.find(s => s.student_id === d.meta.student))
        ?? sameRun.find(s => !s.student_id) ?? sameRun.at(-1) ?? matches.find(s => s.run_id) ?? matches[0];
      if (g) openPolicy(g.id, kind, +ev.target.dataset.state);
      else alertMissing(d.meta.model);
      return;
    }
    const k = +el.dataset.k;
    player.sel = player.sel === k ? null : k; player.lastInt = -1; drawFrame();
  }));
}

document.addEventListener("keydown", ev => {
  if (!$("#tab-replay").classList.contains("active") || !player.data || ev.target.tagName === "SELECT") return;
  if (ev.key === " ") { ev.preventDefault(); togglePlay(); }
  if (ev.key === "ArrowRight") $("#r-fwd").click();
  if (ev.key === "ArrowLeft") $("#r-back").click();
});

// ---------------------------------------------------------------------------

async function init() {
  let runs;
  [runs, state.students, state.replays] = await Promise.all(
    ["/api/experts", "/api/students", "/api/replays"].map(p => api(p).catch(() => [])));
  state.students = qbnOnly(state.students);
  // Blue teachers (trained against the heuristic) and red runs (trained against a blue FSM).
  state.experts = runs.filter(e => e.team !== "red_team");
  state.red = runs.filter(e => e.team === "red_team");
  state.plotted = defaultPlotted();
  state.redPlotted = defaultPlotted(state.red);
  renderBlue();
  renderDistill();
  renderRed();
  renderReplayList();
  const tab = location.hash.slice(1);
  showTab(["blue", "distill", "policy", "red", "replay"].includes(tab) ? tab : "blue");
  let w = innerWidth;
  addEventListener("resize", () => { if (Math.abs(innerWidth - w) > 40) { w = innerWidth; renderBlueCharts(); renderDistillCharts(); renderRedCharts(); } });
}
init();
