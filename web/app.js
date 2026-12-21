/* MetricMD dashboard: vanilla JS, no build step. */
"use strict";

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

const state = {
  overview: null,
  metrics: null,
  route: null,
  injecting: false,
};

/* ------------------------------------------------------------------ utils */
const esc = (value) =>
  String(value ?? "").replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[ch]));

const compact = new Intl.NumberFormat("en", { notation: "compact", maximumFractionDigits: 1 });
const number = new Intl.NumberFormat("en", { maximumFractionDigits: 0 });

function money(value, digits = 0) {
  if (value == null || !isFinite(value)) return "–";
  const abs = Math.abs(value);
  if (abs >= 1e6) return `R$ ${(value / 1e6).toFixed(2)}M`;
  if (abs >= 1e3) return `R$ ${(value / 1e3).toFixed(1)}k`;
  return `R$ ${value.toFixed(digits)}`;
}

function pct(value, digits = 1) {
  if (value == null || !isFinite(value)) return "–";
  return `${(value * 100).toFixed(digits)}%`;
}

function signedPct(value, digits = 1) {
  if (value == null || !isFinite(value)) return "–";
  return `${value >= 0 ? "+" : ""}${(value * 100).toFixed(digits)}%`;
}

function fmtMetric(metric, value) {
  if (value == null || !isFinite(value)) return "–";
  switch (metric) {
    case "revenue": return money(value);
    case "orders": return number.format(value);
    case "aov": return money(value, 2);
    case "late_delivery_rate": return pct(value, 2);
    default: return compact.format(value);
  }
}

function fmtDelta(metric, value) {
  if (value == null || !isFinite(value)) return "–";
  if (metric === "late_delivery_rate") return `${(value * 100).toFixed(2)} pp`;
  const sign = value >= 0 ? "+" : "";
  if (metric === "orders") return `${sign}${number.format(value)}`;
  return `${sign}${money(value, 2)}`;
}

function fmtDate(value) {
  if (!value) return "–";
  const d = new Date(String(value).slice(0, 10) + "T00:00:00");
  return d.toLocaleDateString("en", { month: "short", day: "numeric", year: "numeric" });
}

function fmtShortDate(value) {
  if (!value) return "";
  const d = new Date(String(value).slice(0, 10) + "T00:00:00");
  return d.toLocaleDateString("en", { month: "short", day: "numeric" });
}

function verdictPill(verdict) {
  const label = {
    real_change: "real change",
    data_issue: "data issue",
    uncertain: "uncertain",
    no_anomaly: "no anomaly",
  }[verdict] || verdict || "unknown";
  return `<span class="pill ${esc(verdict || "neutral")}">${esc(label)}</span>`;
}

function confidenceColor(value) {
  if (value >= 0.7) return "var(--accent)";
  if (value >= 0.45) return "var(--warn)";
  return "var(--danger)";
}

function flagBad(flag) {
  return /weak|not_significant|correlation|pre_trend|insufficient|no_did|overshoot|direction|small_sample/.test(flag);
}

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!response.ok) {
    let detail = response.statusText;
    try { detail = (await response.json()).error || detail; } catch (_) { /* ignore */ }
    throw new Error(detail);
  }
  return response.json();
}

/* ----------------------------------------------------------------- charts */
function sparkline(series, markers = [], width = 260, height = 54) {
  const points = series.filter((p) => p.value != null);
  if (points.length < 2) return "";
  const values = points.map((p) => p.value);
  const min = Math.min(...values), max = Math.max(...values);
  const span = max - min || 1;
  const x = (i) => (i / (points.length - 1)) * width;
  const y = (v) => height - 5 - ((v - min) / span) * (height - 12);
  const line = points.map((p, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(p.value).toFixed(1)}`).join(" ");
  const area = `${line} L${width},${height} L0,${height} Z`;
  const dots = [];
  for (const marker of markers) {
    const idx = points.findIndex((p) => p.date >= marker.start);
    const i = idx < 0 ? points.length - 1 : idx;
    dots.push(`<circle cx="${x(i).toFixed(1)}" cy="${y(points[i].value).toFixed(1)}" r="2.8" fill="#fb7185" stroke="#0b1220" stroke-width="1.2"><title>${esc(marker.start)} · z=${(marker.z || 0).toFixed(1)}</title></circle>`);
  }
  return `<svg viewBox="0 0 ${width} ${height}" preserveAspectRatio="none" aria-hidden="true">
    <path d="${area}" fill="rgba(45,212,191,.07)"></path>
    <path d="${line}" fill="none" stroke="#2dd4bf" stroke-width="1.6"></path>
    ${dots.join("")}
  </svg>`;
}

function lineChart(series, events = [], anomaly = null, width = 780, height = 250) {
  const points = series.filter((p) => p.value != null);
  if (points.length < 2) return `<div class="empty">No series data</div>`;
  const m = { l: 48, r: 14, t: 16, b: 26 };
  const w = width - m.l - m.r, h = height - m.t - m.b;
  const values = points.map((p) => p.value);
  let min = Math.min(...values), max = Math.max(...values);
  const pad = (max - min) * 0.08 || Math.abs(max || 1) * 0.1;
  min -= pad; max += pad;
  const span = max - min || 1;
  const x = (i) => m.l + (i / (points.length - 1)) * w;
  const y = (v) => m.t + h - ((v - min) / span) * h;
  const line = points.map((p, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(p.value).toFixed(1)}`).join(" ");

  const dateIndex = (date) => {
    const i = points.findIndex((p) => p.date >= String(date).slice(0, 10));
    return i < 0 ? points.length - 1 : i;
  };

  const bands = [];
  if (anomaly && anomaly.start && anomaly.end) {
    const a = dateIndex(anomaly.start), b = dateIndex(anomaly.end);
    bands.push(`<rect class="anomaly-band" x="${x(a)}" y="${m.t}" width="${Math.max(2, x(b) - x(a))}" height="${h}"></rect>`);
  }
  for (const event of events) {
    const a = dateIndex(event.date), b = dateIndex(event.end_date || event.date);
    bands.push(`<rect class="event-band" x="${x(a)}" y="${m.t}" width="${Math.max(2, x(b) - x(a))}" height="${h}"><title>${esc(event.description || event.type)}</title></rect>`);
    bands.push(`<line class="event-line" x1="${x(a)}" y1="${m.t}" x2="${x(a)}" y2="${m.t + h}"></line>`);
  }

  const ticks = [];
  for (let k = 0; k <= 4; k++) {
    const value = min + (span * k) / 4;
    const yy = y(value);
    ticks.push(`<line class="gridline" x1="${m.l}" y1="${yy}" x2="${m.l + w}" y2="${yy}"></line>
      <text class="label" x="${m.l - 7}" y="${yy + 3}" text-anchor="end">${esc(compact.format(value))}</text>`);
  }
  const xLabels = [0, Math.floor(points.length / 2), points.length - 1].map((i) =>
    `<text class="label" x="${x(i)}" y="${height - 7}" text-anchor="${i === 0 ? "start" : i === points.length - 1 ? "end" : "middle"}">${esc(fmtShortDate(points[i].date))}</text>`);

  const anomalies = [];
  if (anomaly && Array.isArray(anomaly.series)) {
    for (const row of anomaly.series) {
      if (Math.abs(row.z || 0) < 3) continue;
      const i = points.findIndex((p) => p.date === row.date);
      if (i >= 0) anomalies.push(`<circle class="marker" cx="${x(i)}" cy="${y(points[i].value)}" r="2.4"><title>${esc(row.date)} z=${row.z.toFixed(1)}</title></circle>`);
    }
  }

  return `<svg class="chart" viewBox="0 0 ${width} ${height}" role="img">
    ${ticks.join("")}
    ${bands.join("")}
    <line class="axis" x1="${m.l}" y1="${m.t + h}" x2="${m.l + w}" y2="${m.t + h}"></line>
    <path class="line" d="${line}"></path>
    ${anomalies.join("")}
    ${xLabels.join("")}
  </svg>`;
}

function waterfall(segments, total, metric, width = 780, height = 300) {
  if (!segments || !segments.length) return `<div class="empty">No decomposition for this verdict</div>`;
  const entries = segments.slice(0, 8).map((s) => ({ label: s.segment, value: s.contribution }));
  const used = entries.reduce((acc, e) => acc + e.value, 0);
  const rest = total - used;
  if (Math.abs(rest) > Math.max(Math.abs(total) * 0.02, 1e-9)) entries.push({ label: "other", value: rest });
  entries.push({ label: "total", value: total, total: true });

  const m = { l: 54, r: 10, t: 18, b: 54 };
  const w = width - m.l - m.r, h = height - m.t - m.b;
  let cumulative = 0;
  const bars = entries.map((e) => {
    if (e.total) return { ...e, from: 0, to: total };
    const from = cumulative;
    cumulative += e.value;
    return { ...e, from, to: cumulative };
  });
  const values = bars.flatMap((b) => [b.from, b.to, 0]);
  let min = Math.min(...values), max = Math.max(...values);
  const pad = (max - min) * 0.1 || 1;
  min -= pad; max += pad;
  const span = max - min || 1;
  const y = (v) => m.t + h - ((v - min) / span) * h;
  const barW = Math.min(62, w / bars.length * 0.62);
  const step = w / bars.length;

  const grid = [];
  for (let k = 0; k <= 3; k++) {
    const value = min + (span * k) / 3;
    grid.push(`<line class="gridline" x1="${m.l}" y1="${y(value)}" x2="${m.l + w}" y2="${y(value)}"></line>
      <text class="label" x="${m.l - 7}" y="${y(value) + 3}" text-anchor="end">${esc(compact.format(value))}</text>`);
  }
  const zero = `<line class="axis" x1="${m.l}" y1="${y(0)}" x2="${m.l + w}" y2="${y(0)}"></line>`;

  const rects = bars.map((b, i) => {
    const cx = m.l + step * i + step / 2;
    const top = y(Math.max(b.from, b.to));
    const bottom = y(Math.min(b.from, b.to));
    const heightPx = Math.max(1.5, bottom - top);
    const color = b.total ? "#8ea2c0" : b.value >= 0 ? "#2dd4bf" : "#fb7185";
    const label = String(b.label).length > 12 ? String(b.label).slice(0, 11) + "…" : b.label;
    const valueLabel = metric === "late_delivery_rate"
      ? `${(b.value * 100).toFixed(1)}pp` : compact.format(b.value);
    return `<g>
      <rect x="${cx - barW / 2}" y="${top}" width="${barW}" height="${heightPx}" rx="3" fill="${color}" opacity="${b.total ? .55 : .9}">
        <title>${esc(b.label)}: ${esc(String(b.value))}</title>
      </rect>
      <text class="label" x="${cx}" y="${top - 5}" text-anchor="middle">${esc(valueLabel)}</text>
      <text class="label" x="${cx}" y="${height - 30}" text-anchor="middle">${esc(label)}</text>
    </g>`;
  });

  return `<div class="waterfall-wrap"><svg class="chart" viewBox="0 0 ${width} ${height}" role="img">
    ${grid.join("")}${zero}${rects.join("")}
  </svg></div>`;
}

/* ---------------------------------------------------------------- overview */
function renderKpi(kpi) {
  const isLate = kpi.metric === "late_delivery_rate";
  const good = isLate ? kpi.delta_pct <= 0 : kpi.delta_pct >= 0;
  const cls = Math.abs(kpi.delta_pct) < 0.005 ? "flat" : good ? "up" : "down";
  const markerCount = (kpi.markers || []).length;
  return `<div class="card kpi">
    <div class="row spread">
      <span class="kpi-label">${esc(kpi.label)}</span>
      ${markerCount ? `<span class="pill neutral">${markerCount} anomal${markerCount === 1 ? "y" : "ies"}</span>` : ""}
    </div>
    <div class="kpi-value">${esc(fmtMetric(kpi.metric, kpi.value))}</div>
    <div class="kpi-delta ${cls}">${esc(signedPct(kpi.delta_pct))} <span class="faint">vs prior 28d</span></div>
    ${sparkline(kpi.series || [], kpi.markers || [])}
  </div>`;
}

function renderOverviewRow(row) {
  const top = row.top_cause;
  const cause = top ? `${esc(top.cause_type)} · ${esc(top.segment)}` : "–";
  return `<tr data-nav="#/investigation/${esc(row.id)}">
    <td><strong>${esc(row.id)}</strong><div class="faint small">${esc(row.type)}</div></td>
    <td>${esc(row.metric)}</td>
    <td class="small">${esc(fmtShortDate(row.start))} → ${esc(fmtShortDate(row.end))}</td>
    <td>${verdictPill(row.verdict)}</td>
    <td>${cause}<div class="faint small">${top && top.confidence != null ? `confidence ${pct(top.confidence, 0)}` : ""}</div></td>
    <td class="small"><span class="badge-truth">truth</span> ${esc(row.truth?.cause_type || "–")} · ${esc(row.truth?.segment || "–")}</td>
    <td class="num">${row.elapsed_ms != null ? `${Math.round(row.elapsed_ms)} ms` : "–"}</td>
  </tr>`;
}

function renderOverviewPage(data) {
  const score = data.scorecard?.system || {};
  const rows = (data.investigations || []).slice(0, 12);
  const dataIssues = (data.investigations || []).filter((r) => r.verdict === "data_issue").length;
  const real = (data.investigations || []).filter((r) => r.verdict === "real_change").length;
  return `
    <div class="page-head">
      <div>
        <h1>Operations overview</h1>
        <p>Daily KPIs over Olist · ${esc(data.meta?.base_rows?.toLocaleString?.() || data.meta?.base_rows || "")} orders · ${esc(data.meta?.start?.slice(0, 10))} → ${esc(data.meta?.end?.slice(0, 10))}</p>
      </div>
      <div class="row small muted"><span class="pill neutral">${data.investigations?.length || 0} investigations</span></div>
    </div>
    <div class="grid kpis">${(data.kpis || []).map(renderKpi).join("")}</div>
    <div class="stat-strip">
      <div class="stat"><span>Top-1 accuracy</span><b>${score.top1_accuracy ? pct(score.top1_accuracy.value) : "–"}</b></div>
      <div class="stat"><span>Top-3 accuracy</span><b>${score.top3_accuracy ? pct(score.top3_accuracy.value) : "–"}</b></div>
      <div class="stat"><span>Real changes</span><b>${real}</b></div>
      <div class="stat"><span>Data issues</span><b>${dataIssues}</b></div>
    </div>
    <div class="card flush">
      <div class="card-head" style="padding:16px 18px 0">
        <h2>Recent investigations</h2>
        <a class="small muted" href="#/scorecard">scorecard →</a>
      </div>
      <table>
        <thead><tr><th>Incident</th><th>KPI</th><th>Window</th><th>Verdict</th><th>Leading cause</th><th>Ground truth</th><th class="num">Time</th></tr></thead>
        <tbody>${rows.map(renderOverviewRow).join("")}</tbody>
      </table>
      ${rows.length ? "" : `<div class="empty">No investigations yet. Run <code>make eval</code> or inject an incident.</div>`}
    </div>`;
}

/* ----------------------------------------------------------- investigation */
function dimensionForWaterfall(decomposition) {
  if (!decomposition?.dimensions) return null;
  const shapley = decomposition.shapley || {};
  const dims = Object.keys(decomposition.dimensions);
  dims.sort((a, b) => Math.abs(shapley[b] || 0) - Math.abs(shapley[a] || 0));
  return dims[0] || null;
}

function renderCause(cause) {
  const flags = (cause.flags || []).map((f) =>
    `<span class="flag ${flagBad(f) ? "bad" : ""}">${esc(f)}</span>`).join("");
  const evidence = (cause.evidence || []).slice(0, 4).map((e) =>
    `<span title="${esc(e.detail || "")}">${esc(e.label)}</span>`).join("");
  const pair = cause.from_segment ? `${esc(cause.from_segment)} → ${esc(cause.to_segment)}` : "";
  return `<div class="cause ${cause.rank === 1 ? "rank-1" : ""}">
    <div class="cause-head">
      <div>
        <div class="cause-title">${cause.rank}. ${esc(cause.cause_type.replaceAll("_", " "))} ${pair}</div>
        <div class="cause-sub">${esc(cause.dimension)} ${pair ? "" : `= ${esc(cause.segment)}`} · ${esc(cause.family)}</div>
      </div>
      <div class="cause-num">${esc(compact.format(cause.estimated_contribution))}
        <div class="faint small">${cause.contribution_pct >= 0 ? "+" : ""}${cause.contribution_pct.toFixed(0)}% of move</div>
      </div>
    </div>
    <div class="conf-bar"><div style="width:${Math.max(2, cause.confidence * 100).toFixed(0)}%;background:${confidenceColor(cause.confidence)}"></div></div>
    <div class="row spread small faint" style="margin-top:6px">
      <span>confidence ${pct(cause.confidence, 0)}</span>
      <span>${cause.p_adjusted != null ? `FDR p=${cause.p_adjusted.toExponential(1)}` : cause.p_value != null ? `p=${cause.p_value.toExponential(1)}` : ""}</span>
    </div>
    ${flags ? `<div class="flags">${flags}</div>` : ""}
    ${evidence ? `<div class="evidence">${evidence}</div>` : ""}
  </div>`;
}

function renderDq(dq) {
  if (!dq) return "";
  const checks = (dq.checks || []).filter((c) => c.status !== "ok").slice(0, 6);
  const allOk = checks.length === 0;
  return `<div class="card">
    <div class="card-head"><h2>Data-quality triage</h2>${verdictPill(dq.verdict)}</div>
    <p class="muted small">${esc(dq.summary || "")}</p>
    <div class="dq-list">
      ${allOk ? `<div class="dq-item"><span class="dq-dot ok"></span><span>All quality checks passed.</span></div>` : ""}
      ${checks.map((c) => `<div class="dq-item"><span class="dq-dot ${esc(c.status)}"></span><span><b>${esc(c.name)}</b> · ${esc(c.message)}</span></div>`).join("")}
    </div>
  </div>`;
}

function matchTruth(truth, top) {
  if (!truth || !top) return false;
  if (truth.family === "data" || truth.cause_type === "tracking_outage") {
    return top.family === "data" || top.cause_type === "tracking_outage";
  }
  if (truth.family !== top.family) return false;
  if (truth.family === "mix") {
    const a = new Set([truth.from_segment, truth.to_segment].filter(Boolean));
    const b = new Set([top.from_segment, top.to_segment].filter(Boolean));
    return a.size > 0 && a.size === b.size && [...a].every((v) => b.has(v));
  }
  return truth.dimension === top.dimension && String(truth.segment) === String(top.segment);
}

function renderTruth(artifact, top) {
  const truth = artifact.truth;
  if (!truth || !truth.primary) return "";
  const primary = truth.primary;
  const ok = matchTruth(primary, top);
  const pair = primary.from_segment ? `${primary.from_segment} → ${primary.to_segment}` : primary.segment;
  const effect = truth.true_effects?.total;
  return `<div class="card">
    <div class="card-head"><h2>Ground truth</h2><span class="badge-truth">benchmark</span></div>
    <div class="row spread">
      <div>
        <div><strong>${esc(primary.cause_type)}</strong> · ${esc(primary.dimension)} = ${esc(pair)}</div>
        <div class="muted small">${esc(artifact.incident?.type || "")} · seeded ${esc(artifact.incident?.seed ?? "")}</div>
      </div>
      <span class="pill ${ok ? "ok" : "critical"}">${ok ? "top-1 matches" : "top-1 misses"}</span>
    </div>
    ${effect != null ? `<div class="small muted" style="margin-top:8px">True effect on ${esc(artifact.metric)}: <span class="mono">${esc(fmtDelta(artifact.metric, effect))}</span></div>` : ""}
  </div>`;
}

function renderHypotheses(hypotheses) {
  if (!hypotheses?.length) return "";
  return `<div class="card flush">
    <div class="card-head" style="padding:16px 18px 0"><h2>Hypothesis ledger</h2><span class="small muted">${hypotheses.length} tested</span></div>
    <table>
      <thead><tr><th>#</th><th>Hypothesis</th><th>Segment</th><th class="num">Contribution</th><th class="num">Confidence</th><th class="num">p</th><th>Flags</th></tr></thead>
      <tbody>${hypotheses.slice(0, 14).map((h, i) => `<tr style="cursor:default">
        <td class="faint">${i + 1}</td>
        <td><strong>${esc(h.cause_type)}</strong><div class="faint small">${esc(h.source)}</div></td>
        <td class="small">${esc(h.dimension)} = ${esc(h.from_segment ? `${h.from_segment}→${h.to_segment}` : h.segment)}</td>
        <td class="num">${esc(compact.format(h.contribution))}</td>
        <td class="num">${pct(h.confidence, 0)}</td>
        <td class="num">${h.p_adjusted != null ? h.p_adjusted.toExponential(1) : h.p_value != null ? h.p_value.toExponential(1) : "–"}</td>
        <td class="small">${(h.flags || []).slice(0, 3).map((f) => `<span class="flag ${flagBad(f) ? "bad" : ""}">${esc(f)}</span>`).join(" ")}</td>
      </tr>`).join("")}</tbody>
    </table>
  </div>`;
}

async function renderInvestigationPage(id) {
  $("#app").innerHTML = `<div class="loading">Running through the investigation artifact…</div>`;
  let artifact;
  try {
    artifact = await api(`/api/investigations/${encodeURIComponent(id)}`);
  } catch (error) {
    $("#app").innerHTML = `<div class="empty">Could not load ${esc(id)}: ${esc(error.message)}</div>`;
    return;
  }
  const e = artifact.explanation || {};
  const top = (e.causes || [])[0];
  const decomposition = e.decomposition;
  const dim = dimensionForWaterfall(decomposition);
  const segments = dim ? decomposition.dimensions[dim].segments : [];
  const deltaClass = (e.total_delta || 0) < 0 ? "neg" : "pos";
  const metric = artifact.metric;
  $("#app").innerHTML = `
    <div class="crumbs"><a href="#/">Overview</a><span>/</span><span>${esc(id)}</span></div>
    <div class="page-head">
      <div>
        <h1>${esc(id)} <span class="pill neutral">${esc(artifact.incident?.type || "")}</span></h1>
        <p>${esc(metric)} · ${esc(fmtDate(artifact.window?.start))} → ${esc(fmtDate(artifact.window?.end))} · ${artifact.rows?.toLocaleString?.() || artifact.rows} rows</p>
      </div>
      <div class="row">
        ${verdictPill(e.verdict)}
        <span class="small muted">${artifact.elapsed_ms != null ? `${Math.round(artifact.elapsed_ms)} ms to explanation` : ""}</span>
      </div>
    </div>

    <div class="card" style="margin-bottom:16px">
      <div class="row spread wrap">
        <div>
          <h3>Observed movement · ${esc(metric)}</h3>
          <div class="hero-metric">
            <span class="hero-value">${esc(fmtDelta(metric, e.total_delta))}</span>
            <span class="hero-delta ${deltaClass}">${esc(signedPct(e.total_delta_pct, 1))}</span>
            <span class="small muted">vs symmetric baseline</span>
          </div>
        </div>
        <div class="row wrap small muted">
          ${decomposition ? `<span>rate ${esc(compact.format(decomposition.rate_effect))}</span>
          <span>· mix ${esc(compact.format(decomposition.mix_effect))}</span>
          <span>· top dim <strong>${esc(dim || "–")}</strong></span>` : ""}
        </div>
      </div>
    </div>

    <div class="grid cards-2">
      <div>
        <div class="card" style="margin-bottom:16px">
          <div class="card-head"><h2>Ranked causes</h2><span class="small muted">${(e.causes || []).length} survived</span></div>
          ${(e.causes || []).map(renderCause).join("") || `<div class="empty">No ranked cause for this verdict.</div>`}
        </div>
        <div class="card" style="margin-bottom:16px">
          <div class="card-head"><h2>Contribution waterfall</h2><span class="small muted">${esc(dim || "")} segments</span></div>
          ${waterfall(segments, decomposition?.total_delta ?? e.total_delta, metric)}
        </div>
        <div class="card">
          <div class="card-head"><h2>KPI series &amp; event overlay</h2><span class="small muted">anomaly window shaded</span></div>
          ${lineChart(artifact.metric_series || [], artifact.context_events || [], e.anomaly)}
          <div class="legend">
            <span><i style="background:#2dd4bf"></i>${esc(metric)}</span>
            <span><i style="background:rgba(251,113,133,.5)"></i>anomaly window</span>
            <span><i style="background:rgba(167,139,250,.5)"></i>context events</span>
          </div>
        </div>
      </div>
      <div>
        <div class="card verdict-card ${esc(e.verdict)}" style="margin-bottom:16px">
          <h3>Verdict</h3>
          <div class="row spread">${verdictPill(e.verdict)}<span class="small muted">confidence ${pct(e.verdict_confidence, 0)}</span></div>
          <div class="verdict-title">${e.verdict === "data_issue" ? "Data problem, not demand" : e.verdict === "no_anomaly" ? "No anomaly" : e.verdict === "uncertain" ? "Inconclusive" : "Real business change"}</div>
          <p class="muted small" style="margin:0">${esc(e.summary || "")}</p>
        </div>
        ${renderDq(e.dq)}
        <div style="height:16px"></div>
        ${renderTruth(artifact, top)}
        ${top ? `<div class="card" style="margin-top:16px">
          <h3>Leading cause evidence</h3>
          <div class="cause-title">${esc(top.cause_type)} · ${esc(top.segment)}</div>
          <div class="muted small" style="margin-top:4px">${(top.evidence || []).map((ev) => esc(ev.label)).join(" · ")}</div>
        </div>` : ""}
      </div>
    </div>

    <div style="height:16px"></div>
    ${renderHypotheses(e.hypotheses)}`;
}

/* --------------------------------------------------------------- scorecard */
function scoreBar(label, block, baseline) {
  if (!block || block.value == null) return "";
  const value = block.value;
  const scale = Math.max(1, value * 1.1, block.ci_high || 0, baseline || 0);
  const left = Math.max(0, Math.min(100, (value / scale) * 100));
  const lo = Math.max(0, Math.min(100, ((block.ci_low || 0) / scale) * 100));
  const hi = Math.max(0, Math.min(100, ((block.ci_high || 0) / scale) * 100));
  const base = baseline != null ? Math.max(0, Math.min(100, (baseline / scale) * 100)) : null;
  return `<div class="score-row">
    <div class="score-label">${esc(label)}</div>
    <div class="score-bar">
      <div class="fill" style="width:${left.toFixed(1)}%"></div>
      <div class="ci" style="left:${lo.toFixed(1)}%;width:${Math.max(1, hi - lo).toFixed(1)}%"></div>
      ${base != null ? `<div class="baseline" style="left:${base.toFixed(1)}%" title="baseline"></div>` : ""}
    </div>
    <div class="score-val">${pct(value)}</div>
  </div>`;
}

function statCard(label, block, suffix = "") {
  if (!block || block.value == null) return "";
  const value = suffix === "ms" ? `${Math.round(block.value)} ms` : suffix === "%" ? `${block.value.toFixed(1)}%` : block.value.toFixed(2);
  const ci = suffix === "ms"
    ? `${Math.round(block.ci_low)}–${Math.round(block.ci_high)} ms`
    : suffix === "%" ? `${block.ci_low.toFixed(1)}–${block.ci_high.toFixed(1)}%` : `${block.ci_low.toFixed(2)}–${block.ci_high.toFixed(2)}`;
  return `<div class="stat"><span>${esc(label)}</span><b>${esc(value)}</b><div class="faint small">95% CI ${esc(ci)}</div></div>`;
}

function renderScorecardPage(scorecard) {
  if (!scorecard) return `<div class="empty">Scorecard not built. Run <code>make eval</code>.</div>`;
  const s = scorecard.system, b = scorecard.baseline;
  const perType = Object.entries(scorecard.per_type || {});
  return `
    <div class="page-head">
      <div><h1>Scorecard</h1><p>${scorecard.meta.incidents} injected incidents · ${scorecard.meta.clean_windows} clean windows · ${scorecard.meta.bootstrap_rounds} bootstrap rounds</p></div>
      <span class="pill neutral">Olist base data</span>
    </div>
    <div class="grid cards-2-even" style="margin-bottom:18px">
      <div class="card">
        <div class="card-head"><h2>Cause accuracy</h2><span class="small muted">bar = 95% bootstrap CI · amber = baseline</span></div>
        ${scoreBar("Top-1 cause accuracy", s.top1_accuracy, b.top1_accuracy?.value)}
        ${scoreBar("Top-3 cause accuracy", s.top3_accuracy, b.top3_accuracy?.value)}
        ${scoreBar("Data-issue accuracy", s.data_issue_accuracy)}
        ${scoreBar("Data-issue recall", s.data_issue_recall)}
        <div class="row spread small muted" style="margin-top:12px">
          <span>Top-1 lift <strong style="color:var(--accent)">${(scorecard.top1_delta_vs_baseline.value * 100).toFixed(1)} pts</strong></span>
          <span>Top-3 lift <strong style="color:var(--accent)">${(scorecard.top3_delta_vs_baseline.value * 100).toFixed(1)} pts</strong></span>
        </div>
      </div>
      <div class="card">
        <div class="card-head"><h2>Operations</h2></div>
        <div class="grid" style="grid-template-columns:1fr 1fr;gap:10px">
          ${statCard("Time to explanation", s.time_to_explanation_ms, "ms")}
          ${statCard("Contribution MAE", s.contribution_error_pct_mae, "%")}
          ${statCard("False-alarm rate", s.false_alarm_rate)}
          ${statCard("No-anomaly rate", s.no_anomaly_rate)}
        </div>
        <p class="small muted" style="margin:12px 0 0">Contribution error median: ${s.contribution_error_median != null ? s.contribution_error_median.toFixed(1) + "%" : "–"} · baseline MAE ${b.contribution_error_pct_mae?.value != null ? b.contribution_error_pct_mae.value.toFixed(1) + "%" : "–"}</p>
      </div>
    </div>
    <div class="card flush">
      <div class="card-head" style="padding:16px 18px 0"><h2>By incident type</h2></div>
      <table>
        <thead><tr><th>Type</th><th class="num">n</th><th class="num">Top-1</th><th class="num">Top-3</th><th class="num">Mean time</th></tr></thead>
        <tbody>${perType.map(([type, row]) => `<tr style="cursor:default">
          <td><strong>${esc(type)}</strong></td>
          <td class="num">${row.n}</td>
          <td class="num">${row.top1_accuracy != null ? pct(row.top1_accuracy) : "–"}</td>
          <td class="num">${row.top3_accuracy != null ? pct(row.top3_accuracy) : "–"}</td>
          <td class="num">${row.mean_time_ms != null ? Math.round(row.mean_time_ms) + " ms" : "–"}</td>
        </tr>`).join("")}</tbody>
      </table>
    </div>`;
}

/* --------------------------------------------------------------- task page */
function renderTasksPage() {
  return `
    <div class="page-head"><div><h1>Task adapter</h1><p>Registered task types that wrap the investigation machinery with a typed contract.</p></div></div>
    <div class="grid cards-2">
      <div class="card">
        <div class="card-head"><h2>explain this metric movement</h2><span class="pill ok">registered</span></div>
        <p class="muted small">Input: an incident id, or a metric plus a window. Output: the ranked-cause <code>Explanation</code> Pydantic model.</p>
        <label class="field"><span>Incident id</span><input id="task-incident" value="INC-0001" /></label>
        <div class="row">
          <button class="btn btn-primary" id="task-run">Run task</button>
          <span class="small muted" id="task-status"></span>
        </div>
      </div>
      <div class="card">
        <h3>Output</h3>
        <pre class="mono small" id="task-output" style="max-height:520px;overflow:auto;white-space:pre-wrap;color:var(--muted)">Run the task to see the typed output.</pre>
      </div>
    </div>`;
}

async function runTask() {
  const status = $("#task-status"), out = $("#task-output");
  status.textContent = "running…";
  out.textContent = "";
  try {
    const result = await api("/api/tasks/explain", {
      method: "POST",
      body: JSON.stringify({ incident_id: $("#task-incident").value.trim() }),
    });
    out.textContent = JSON.stringify(result, null, 2);
    status.textContent = `${Math.round(result.elapsed_ms)} ms`;
  } catch (error) {
    status.textContent = error.message;
  }
}

/* ------------------------------------------------------------------ inject */
function openInject() { $("#inject-modal").classList.remove("hidden"); }
function closeInject() { $("#inject-modal").classList.add("hidden"); }

async function runInject() {
  if (state.injecting) return;
  state.injecting = true;
  const button = $("#inject-run"), status = $("#inject-status");
  button.disabled = true;
  status.textContent = "Injecting rows, running LangGraph, testing hypotheses…";
  try {
    const seedInput = $("#inject-seed").value;
    const payload = {
      type: $("#inject-type").value || null,
      seed: seedInput ? Number(seedInput) : null,
    };
    const artifact = await api("/api/inject", { method: "POST", body: JSON.stringify(payload) });
    status.textContent = "Done.";
    closeInject();
    state.overview = await api("/api/overview");
    location.hash = `#/investigation/${artifact.incident_id}`;
  } catch (error) {
    status.textContent = `Failed: ${error.message}`;
  } finally {
    state.injecting = false;
    button.disabled = false;
  }
}

/* ---------------------------------------------------------------- routing */
async function route() {
  const hash = location.hash.replace(/^#/, "") || "/";
  state.route = hash;
  try {
    if (hash.startsWith("/investigation/")) {
      await renderInvestigationPage(decodeURIComponent(hash.split("/")[2] || ""));
      return;
    }
    if (hash === "/scorecard") {
      const scorecard = state.overview?.scorecard || await api("/api/scorecard").catch(() => null);
      $("#app").innerHTML = renderScorecardPage(scorecard);
      return;
    }
    if (hash === "/tasks") {
      $("#app").innerHTML = renderTasksPage();
      return;
    }
    state.overview = await api("/api/overview");
    $("#app").innerHTML = renderOverviewPage(state.overview);
  } catch (error) {
    $("#app").innerHTML = `<div class="empty">Failed to load: ${esc(error.message)}<br><br>Run <code>make dashboard</code> to build the workspace.</div>`;
  }
}

document.addEventListener("click", (event) => {
  const nav = event.target.closest("[data-nav]");
  if (nav) { location.hash = nav.dataset.nav; return; }
  if (event.target.closest("#inject-open")) openInject();
  if (event.target.closest("#inject-close, #inject-cancel")) closeInject();
  if (event.target.closest("#inject-run")) runInject();
  if (event.target.closest("#task-run")) runTask();
});

$("#inject-modal").addEventListener("click", (event) => {
  if (event.target.id === "inject-modal") closeInject();
});

window.addEventListener("hashchange", route);
document.addEventListener("DOMContentLoaded", route);
if (document.readyState !== "loading") route();
