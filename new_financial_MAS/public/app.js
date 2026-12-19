// New Financial MAS – browser UI.
// Streams NDJSON events from /api/analyze and renders the agent pipeline live.
// Security: every server/web-derived string is escaped before it touches innerHTML,
// and only http(s) links are ever rendered.
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const safeUrl = (u) => (/^https?:\/\//i.test(u || "") ? u : null);

const NODES = [
  ["planner", "🧭", "Plan"], ["market", "💹", "Market", 1], ["fundamentals", "📊", "Fundamentals", 1],
  ["news", "📰", "News", 1], ["risk", "⚠️", "Risk", 1], ["verifier", "🔍", "Verify"], ["writer", "📝", "Report"],
];
const STARTERS = [
  "Is NVIDIA a buy for a 3-year horizon?",
  "Analyze Reliance Industries – valuation and risks",
  "What's the latest news sentiment on Tesla?",
  "Is HDFC Bank fairly valued right now?",
  "Toyota Motor: buy, hold or sell?",
];

// ── storage ──────────────────────────────────────────────────────────────
const store = {
  get settings() { return { key: "", model: "gpt-5-mini", depth: "medium", ...JSON.parse(localStorage.getItem("fmas.settings") || "{}") }; },
  set settings(v) { localStorage.setItem("fmas.settings", JSON.stringify(v)); },
  get convs() { return JSON.parse(localStorage.getItem("fmas.convs") || "[]"); },
  set convs(v) { localStorage.setItem("fmas.convs", JSON.stringify(v.slice(0, 50))); },
};
let convs = store.convs, current = null, busy = false;

// ── formatting ───────────────────────────────────────────────────────────
const num = (v, d = 2) => (v == null || isNaN(v) ? "—" : Number(v).toLocaleString(undefined, { maximumFractionDigits: d }));
const big = (v, cur) => (v == null ? "—" : `${cur ? cur + " " : ""}${Intl.NumberFormat(undefined, { notation: "compact", maximumFractionDigits: 2 }).format(v)}`);
const pct = (v) => (v == null ? "—" : `${v > 0 ? "+" : ""}${num(v)}%`);
function md(text) {
  const out = []; let list = false;
  for (const raw of esc(text).split("\n")) {
    const l = raw.trim().replace(/\*\*(.+?)\*\*/g, "<b>$1</b>");
    const item = l.match(/^[-*•]\s+(.*)/);
    if (item) { if (!list) { out.push("<ul>"); list = true; } out.push(`<li>${item[1]}</li>`); continue; }
    if (list) { out.push("</ul>"); list = false; }
    if (/^#{1,4}\s/.test(l)) out.push(`<h2>${l.replace(/^#+\s/, "")}</h2>`);
    else if (l) out.push(`<p>${l}</p>`);
  }
  if (list) out.push("</ul>");
  return out.join("");
}

// ── rendering a turn from its event log ──────────────────────────────────
function reduce(events) {
  const s = { steps: {}, agents: {}, plan: null, verification: null, report: null, done: null, error: null };
  for (const e of events) {
    if (e.type === "step") s.steps[e.id] = e;
    else if (e.type === "plan") s.plan = e.plan;
    else if (e.type === "agent") s.agents[e.id] = e;
    else if (e.type === "verification") s.verification = e;
    else if (e.type === "report") s.report = e.report;
    else if (e.type === "done") s.done = e;
    else if (e.type === "error") s.error = e.error;
  }
  return s;
}

function pipelineHTML(s) {
  const chosen = s.plan?.is_valid_security ? s.plan.agents : null;
  return `<div class="pipeline">${NODES.map(([id, icon, label, par]) => {
    let st = s.steps[id]?.status || "";
    if (!st && (s.done || s.error || (s.plan && !s.plan.is_valid_security)) ) st = "skipped";
    if (!st && par && chosen && !chosen.includes(id)) st = "skipped";
    return `<div class="node ${st}"><div class="dot">${icon}</div>${esc(label)}${par ? '<div class="par">parallel</div>' : ""}<div class="det">${esc(s.steps[id]?.detail || "")}</div></div>`;
  }).join("")}</div>`;
}

function cardHTML(s, idx) {
  let h = pipelineHTML(s);
  if (s.error) return h + `<div class="bubble" style="color:#c62828">⚠ ${esc(s.error)}</div>`;
  if (s.plan && !s.plan.is_valid_security) return h + `<div class="reject">I can only analyse a specific listed stock or ETF. ${esc(s.plan.rejection_reason || "")}</div>`;
  const p = s.plan || {}, m = s.agents.market?.data || {}, f = s.agents.fundamentals?.data || {}, r = s.agents.risk?.data || {}, n = s.agents.news?.data;
  const cur = m.currency || p.currency || "";
  if (s.report) {
    const rep = s.report;
    h += `<div class="verdict"><div class="rec ${esc(rep.recommendation)}">${esc(rep.recommendation.replace("_", " "))}</div>
      <div><div class="co">${esc(p.company_name)}<small>${esc(p.ticker)} · ${esc(p.exchange)}</small></div>
      <div class="head">${esc(rep.headline)}</div>
      <span class="conf ${esc(rep.confidence)}">Confidence: ${esc(rep.confidence)}</span></div></div>`;
  } else if (p.company_name) {
    h += `<div class="verdict"><div><div class="co">${esc(p.company_name)}<small>${esc(p.ticker)} · ${esc(p.exchange)}</small></div><div class="head">${esc(p.user_focus)}</div></div></div>`;
  }
  if (s.agents.market || s.agents.fundamentals || s.agents.risk) {
    const k = [
      ["Price", m.price != null ? `${cur} ${num(m.price)}` : "—", m.change_pct > 0 ? "up" : m.change_pct < 0 ? "down" : ""],
      ["Day change", pct(m.change_pct), m.change_pct > 0 ? "up" : m.change_pct < 0 ? "down" : ""],
      ["52-wk range", m.week52_low != null ? `${num(m.week52_low)} – ${num(m.week52_high)}` : "—"],
      ["Market cap", big(m.market_cap, cur)],
      ["P/E (TTM)", num(f.pe_ttm, 1)], ["Fwd P/E", num(f.forward_pe, 1)],
      ["Rev growth", pct(f.revenue_growth_yoy_pct)], ["Net margin", f.net_margin_pct == null ? "—" : num(f.net_margin_pct) + "%"],
      ["Debt / Equity", f.debt_to_equity == null ? "—" : num(f.debt_to_equity) + "x"],
      ["Beta", num(r.beta)], ["Volatility 1y", r.volatility_1y_pct == null ? "—" : num(r.volatility_1y_pct) + "%"],
      ["Analyst target", r.analyst_target_price != null ? `${cur} ${num(r.analyst_target_price)}` : "—"],
    ];
    h += `<div class="kpis">${k.map(([l, v, c]) => `<div class="kpi ${c || ""}"><small>${esc(l)}</small><b>${esc(v)}</b></div>`).join("")}</div>`;
  }
  if (s.report) {
    const rep = s.report, li = (a) => (a || []).map((x) => `<li>${esc(x)}</li>`).join("");
    h += `<div class="cols"><div class="box bull"><h4>▲ Bull case</h4><ul>${li(rep.bull_case)}</ul></div><div class="box bear"><h4>▼ Bear case</h4><ul>${li(rep.bear_case)}</ul></div></div>`;
    h += `<div class="report">${md(rep.report_markdown)}</div>`;
  }
  if (n?.items?.length) h += `<details><summary>News (${esc(n.overall_sentiment)})</summary>${n.items.map((i) => `<div class="check">${esc(i.date || "")} – <b>${esc(i.headline)}</b> (${esc(i.sentiment)}): ${esc(i.why_it_matters)}</div>`).join("")}</details>`;
  if (s.verification) {
    const v = s.verification;
    h += `<details><summary>Verifier: <span class="quality ${esc(v.quality)}">${esc(v.quality)} · ${esc(v.score)}/100</span></summary>${v.checks.map((c) => `<div class="check ${esc(c.level)}">${esc(c.msg)}</div>`).join("")}</details>`;
  }
  if (s.done) {
    const u = Object.values(s.done.usage || {}).reduce((a, x) => ({ i: a.i + x.input_tokens, o: a.o + x.output_tokens, w: a.w + x.web_searches }), { i: 0, o: 0, w: 0 });
    const nSrc = Object.values(s.agents).reduce((a, x) => a + (x.sources?.length || 0), 0);
    h += `<div class="meta"><span>⏱ ${esc(s.done.seconds)}s</span><span>🔎 ${u.w} web searches</span><span>🧮 ${u.i.toLocaleString()} in / ${u.o.toLocaleString()} out tokens</span>
      <button data-src="${idx}">📚 ${nSrc} sources</button></div>
      <div class="disclaimer">Generated by AI from live web sources. For education only, not investment advice. Verify figures before acting.</div>`;
  }
  return h;
}

// ── conversation UI ──────────────────────────────────────────────────────
function render() {
  const msgs = $("#messages"); msgs.innerHTML = "";
  $("#empty").hidden = !!current?.turns.length;
  $("#convTitle").textContent = current?.title || "New analysis";
  (current?.turns || []).forEach((t, i) => {
    msgs.insertAdjacentHTML("beforeend", `<div class="msg user"><div class="bubble">${esc(t.query)}</div></div><div class="msg assistant" id="turn${i}">${cardHTML(reduce(t.events), i)}</div>`);
  });
  msgs.scrollTop = msgs.scrollHeight;
  renderList();
}
function updateTurn(i) {
  const el = $(`#turn${i}`); if (!el) return;
  el.innerHTML = cardHTML(reduce(current.turns[i].events), i);
  const msgs = $("#messages"); msgs.scrollTop = msgs.scrollHeight;
}
function renderList() {
  const q = $("#convSearch").value.toLowerCase(), ul = $("#convList"); ul.innerHTML = "";
  for (const c of convs.filter((c) => c.title.toLowerCase().includes(q))) {
    const rec = reduce(c.turns.at(-1)?.events || []).report?.recommendation;
    const color = { BUY: "#2b8a3e", HOLD: "#a66f00", SELL: "#c92a2a" }[rec];
    const li = document.createElement("li"); if (c.id === current?.id) li.className = "active";
    li.innerHTML = `<span>${esc(c.title)}</span>${color ? `<span class="tag" style="background:${color}22;color:${color}">${esc(rec)}</span>` : ""}<b class="del" title="Delete">✕</b>`;
    li.onclick = (e) => {
      if (e.target.classList.contains("del")) { convs = convs.filter((x) => x.id !== c.id); store.convs = convs; if (current?.id === c.id) current = null; render(); return; }
      if (!busy) { current = c; render(); }
    };
    ul.appendChild(li);
  }
}
function save() { convs = [current, ...convs.filter((c) => c.id !== current.id)]; store.convs = convs; }

function showSources(i) {
  const s = reduce(current.turns[i].events);
  $("#panelTitle").textContent = "Sources";
  $("#panelBody").innerHTML = Object.entries(s.agents).map(([id, a]) =>
    `<div class="srcgrp">${esc(id)}</div>` + (a.sources || []).map((x) => {
      const u = safeUrl(x.url); if (!u) return "";
      let host = ""; try { host = new URL(u).hostname; } catch {}
      return `<a href="${esc(u)}" target="_blank" rel="noopener noreferrer" title="${esc(x.title)}">${esc(x.title)}<small>${esc(host)}</small></a>`;
    }).join("") || '<div class="hint">No sources cited.</div>').join("");
  $("#panel").hidden = false;
}
$("#messages").addEventListener("click", (e) => { const b = e.target.closest("[data-src]"); if (b) showSources(+b.dataset.src); });
$("#closePanel").onclick = () => ($("#panel").hidden = true);

// ── run an analysis ──────────────────────────────────────────────────────
async function analyze(query) {
  query = query.trim(); if (!query || busy) return;
  const st = store.settings;
  if (!st.key) { $("#settings").showModal(); return; }
  if (!current) current = { id: crypto.randomUUID(), title: query.slice(0, 60), turns: [] };
  const turn = { query, events: [] }, i = current.turns.push(turn) - 1;
  busy = true; $("#send").disabled = true; $("#input").value = ""; render();
  const push = (e) => { turn.events.push(e); updateTurn(i); };
  try {
    const res = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-OpenAI-Key": st.key },
      body: JSON.stringify({ query, model: st.model, search_context_size: st.depth }),
    });
    if (!res.ok) {
      let msg = `Request failed (${res.status})`;
      try { const j = await res.json(); msg = typeof j.detail === "string" ? j.detail : "Invalid request."; } catch {}
      throw new Error(msg);
    }
    const reader = res.body.getReader(), dec = new TextDecoder(); let buf = "";
    for (;;) {
      const { value, done } = await reader.read(); if (done) break;
      buf += dec.decode(value, { stream: true });
      let nl; while ((nl = buf.indexOf("\n")) >= 0) { const l = buf.slice(0, nl).trim(); buf = buf.slice(nl + 1); if (l) push(JSON.parse(l)); }
    }
    if (!turn.events.some((e) => e.type === "done" || e.type === "error")) push({ type: "error", error: "The analysis was cut off before it finished. Try again or use a lower search depth." });
  } catch (err) {
    push({ type: "error", error: err.message || "Network error" });
  } finally {
    const rep = reduce(turn.events);
    if (rep.plan?.company_name && current.turns.length === 1) current.title = `${rep.plan.company_name} (${rep.plan.ticker})`;
    save(); busy = false; $("#send").disabled = false; render();
  }
}

function exportMd() {
  if (!current) return;
  const parts = [`# ${current.title}\n`];
  for (const t of current.turns) {
    const s = reduce(t.events);
    parts.push(`> ${t.query}\n`);
    if (s.report) parts.push(`**${s.report.recommendation}** · Confidence ${s.report.confidence}\n\n${s.report.report_markdown}\n`);
    const src = Object.values(s.agents).flatMap((a) => a.sources || []);
    if (src.length) parts.push("### Sources\n" + src.map((x) => `- [${x.title}](${x.url})`).join("\n") + "\n");
    parts.push("_For education only. Not investment advice._\n");
  }
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([parts.join("\n")], { type: "text/markdown" }));
  a.download = `${current.title.replace(/[^\w]+/g, "_")}.md`; a.click();
}

// ── settings & wiring ────────────────────────────────────────────────────
function refreshSettingsUI() {
  const st = store.settings;
  $("#modelBadge").textContent = `${st.model} · web search`;
  $("#keyBar").hidden = !!st.key;
}
$("#openSettings").onclick = $("#keyBarLink").onclick = (e) => {
  e.preventDefault(); const st = store.settings;
  $("#apiKey").value = st.key; $("#model").value = st.model; $("#depth").value = st.depth; $("#settings").showModal();
};
$("#saveSettings").onclick = () => { store.settings = { key: $("#apiKey").value.trim(), model: $("#model").value, depth: $("#depth").value }; $("#settings").close(); refreshSettingsUI(); };
$("#clearKey").onclick = () => { store.settings = { ...store.settings, key: "" }; $("#apiKey").value = ""; refreshSettingsUI(); };
$("#newChat").onclick = () => { if (!busy) { current = null; render(); $("#input").focus(); } };
$("#exportChat").onclick = exportMd;
$("#convSearch").oninput = renderList;
$("#send").onclick = () => analyze($("#input").value);
$("#input").addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); analyze($("#input").value); } });
$("#input").addEventListener("input", (e) => { e.target.style.height = "auto"; e.target.style.height = e.target.scrollHeight + "px"; });
$("#starter").innerHTML = STARTERS.map((s) => `<button>${esc(s)}</button>`).join("");
$("#starter").onclick = (e) => { if (e.target.tagName === "BUTTON") analyze(e.target.textContent); };
refreshSettingsUI(); render();
