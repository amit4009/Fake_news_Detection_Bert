// Single-page client for the classifier API: /health, /metadata, /predict, /feedback.
// No framework and no build step. User text is only ever written with textContent.
"use strict";

const EXAMPLES = [
  ["Wire-service style", "Senate passes bipartisan infrastructure bill after weeks of talks"],
  ["Tabloid style", "WATCH: Obama Gets DESTROYED By Reporter Over His Disastrous Iran Deal [Video]"],
  ["Same words, plain case", "obama gets destroyed by reporter over his disastrous iran deal"],
  ["Out of scope: celebrity news", "Jennifer Aniston and Brad Pitt spotted together at Malibu restaurant"],
];
const UNSURE_MARGIN = 0.15; // |p_fake - threshold| below this is reported as low confidence
const HISTORY_SIZE = 8;

const $ = (id) => document.getElementById(id);
const state = { threshold: 0.5, feedback: false, maxChars: 1000, current: null };

async function api(path, options = {}) {
  const res = await fetch(path, {
    ...options,
    headers: { "Content-Type": "application/json", "X-Traffic-Tag": "ui", ...options.headers },
  });
  let body = null;
  try { body = await res.json(); } catch { /* empty or non-JSON body */ }
  if (!res.ok) {
    const detail = body && body.detail;
    const message = typeof detail === "string" ? detail
      : Array.isArray(detail) && detail.length ? detail[0].msg
      : `HTTP ${res.status}`;
    throw new Error(message);
  }
  return body;
}

function setStatus(kind, text) {
  $("status").className = `status ${kind}`;
  $("status-text").textContent = text;
}

async function loadModelInfo() {
  try {
    const health = await api("/health");
    if (!health.model_loaded) { setStatus("down", "Model loading…"); return; }
    const meta = await api("/metadata");
    state.threshold = meta.threshold;
    state.feedback = meta.feedback_enabled;
    state.maxChars = meta.max_chars;
    $("text").maxLength = meta.max_chars;
    $("meter-threshold").style.left = `${meta.threshold * 100}%`;
    $("scope").textContent = meta.intended_use;
    setStatus("ok", `${meta.base_model} · v${meta.model_version ?? "?"}`);
  } catch {
    setStatus("down", "API unreachable");
  }
  updateCount();
}

function updateCount() {
  $("count").textContent = `${$("text").value.length} / ${state.maxChars}`;
}

function showError(message) {
  $("error").textContent = message;
  $("error").hidden = !message;
}

function verdictText(p) {
  if (Math.abs(p - state.threshold) < UNSURE_MARGIN) {
    return "Close to the threshold: low confidence either way.";
  }
  return p >= state.threshold
    ? "Resembles the fake-news headlines the model was trained on."
    : "Resembles the real-news (wire-service) headlines the model was trained on.";
}

function render(text, r) {
  const fake = r.label === "fake";
  const unsure = Math.abs(r.p_fake - state.threshold) < UNSURE_MARGIN;
  $("label").textContent = r.label;
  $("label").className = `badge ${r.label}${unsure ? " unsure" : ""}`;
  $("verdict-text").textContent = verdictText(r.p_fake);
  $("meter-fill").className = `meter-fill${fake ? " fake" : ""}`;
  $("meter-fill").style.width = `${(r.p_fake * 100).toFixed(1)}%`;
  $("p-fake").textContent = r.p_fake.toFixed(3);
  $("model").textContent = `v${r.model_version ?? "?"}`;
  $("latency").textContent = `${Math.round(r.latency_ms)} ms`;
  $("pid").textContent = r.prediction_id;
  $("truncated").hidden = !r.truncated;

  $("feedback").hidden = !state.feedback;
  $("fb-yes").disabled = false;
  $("fb-no").disabled = false;
  $("fb-status").textContent = "";
  $("result").hidden = false;

  state.current = { id: r.prediction_id, label: r.label };
  addHistory(text, r);
}

function addHistory(text, r) {
  const li = document.createElement("li");
  const tag = document.createElement("span");
  tag.className = `tag ${r.label}`;
  tag.textContent = r.label;
  const p = document.createElement("span");
  p.className = "p";
  p.textContent = r.p_fake.toFixed(3);
  const t = document.createElement("span");
  t.className = "t";
  t.textContent = text;
  t.title = text;
  li.append(tag, p, t);
  const list = $("history");
  list.prepend(li);
  while (list.children.length > HISTORY_SIZE) list.lastElementChild.remove();
  $("history-section").hidden = false;
}

async function classify(event) {
  event?.preventDefault();
  const text = $("text").value.trim();
  if (!text) { showError("Enter a headline first."); $("text").focus(); return; }
  showError("");
  const button = $("submit");
  button.disabled = true;
  button.textContent = "Classifying…";
  try {
    const r = await api("/predict", { method: "POST", body: JSON.stringify({ text }) });
    render(text, r);
  } catch (err) {
    showError(`Could not classify: ${err.message}`);
  } finally {
    button.disabled = false;
    button.textContent = "Classify";
  }
}

async function sendFeedback(wasRight) {
  const current = state.current;
  if (!current) return;
  const label = wasRight ? current.label : (current.label === "fake" ? "true" : "fake");
  $("fb-yes").disabled = true;
  $("fb-no").disabled = true;
  try {
    await api("/feedback", {
      method: "POST",
      body: JSON.stringify({ prediction_id: current.id, label }),
    });
    $("fb-status").textContent = `Thanks: recorded as ${label}.`;
  } catch (err) {
    $("fb-status").textContent = `Not recorded: ${err.message}`;
    $("fb-yes").disabled = false;
    $("fb-no").disabled = false;
  }
}

function init() {
  for (const [name, text] of EXAMPLES) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = name;
    b.title = text;
    b.addEventListener("click", () => { $("text").value = text; updateCount(); classify(); });
    $("examples").append(b);
  }
  $("form").addEventListener("submit", classify);
  $("text").addEventListener("input", updateCount);
  $("text").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) classify(e);
  });
  $("fb-yes").addEventListener("click", () => sendFeedback(true));
  $("fb-no").addEventListener("click", () => sendFeedback(false));
  loadModelInfo();
}

document.addEventListener("DOMContentLoaded", init);
