// Launch checker that runs in the browser.
//
// Re-implements the Python text model (src/models.py TextModel) step by step:
// scikit-learn's TfidfVectorizer (lowercase, strip accents, English stop
// words, words and word pairs, 1 + log term counts, L2 length), the nine
// timing and listing-shape features scaled the same way, then logistic
// regression. The weights come from docs/model/text_model.json, written by
// src/export_web_model.py. Nothing typed here leaves the browser.

const TAGLINE_LIMIT = 60;
let MODEL = null;

// ---------- loading ----------

async function loadModel(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`model file returned HTTP ${response.status}`);
  const model = await response.json();
  model.index = new Map(model.terms.map((term, i) => [term, i]));
  model.stop = new Set(model.stop_words);
  return model;
}

// ---------- text, matching Python ----------

function codePoints(text) { return Array.from(text); }               // Python counts code points
function pyLen(text) { return codePoints(text).length; }
function pySlice(text, n) { return codePoints(text).slice(0, n).join(""); }
function pyWords(text) { return text.split(/\s+/).filter(Boolean).length; } // str.split()

function topicList(topics) {
  return (topics || "").split(/[|,]/).map(t => t.trim().toLowerCase()).filter(Boolean);
}

function launchText(name, tagline, description, topics) {
  const topicText = topicList(topics).join(" ").replace(/-/g, "_");
  return pySlice(`${name} . ${tagline} . ${description} . ${topicText}`, MODEL.max_text_chars);
}

function stripAccents(text) {
  const decomposed = text.normalize("NFKD");
  return decomposed === text ? text : decomposed.replace(/\p{Mn}/gu, "");
}

function terms(text) {
  const tokens = (stripAccents(text.toLowerCase()).match(/[\p{L}\p{N}_]{2,}/gu) || [])
    .filter(token => !MODEL.stop.has(token));
  const out = tokens.slice();
  for (let i = 0; i + 1 < tokens.length; i++) out.push(`${tokens[i]} ${tokens[i + 1]}`);
  return out;
}

function tfidf(text) {
  const counts = new Map();
  for (const term of terms(text)) {
    const i = MODEL.index.get(term);
    if (i !== undefined) counts.set(i, (counts.get(i) || 0) + 1);
  }
  const values = new Map();
  let norm = 0;
  for (const [i, count] of counts) {
    const value = (1 + Math.log(count)) * MODEL.idf[i];
    values.set(i, value);
    norm += value * value;
  }
  norm = Math.sqrt(norm);
  if (norm > 0) for (const [i, value] of values) values.set(i, value / norm);
  return values;
}

// launched is "YYYY-MM-DDTHH:MM" in Pacific time
function numericFeatures(name, tagline, description, topics, launched) {
  const [datePart, timePart] = launched.split("T");
  const [y, m, d] = datePart.split("-").map(Number);
  const hour = Number(timePart.split(":")[0]);
  const weekday = (new Date(Date.UTC(y, m - 1, d)).getUTCDay() + 6) % 7; // 0 = Monday
  const descriptionChars = pyLen(description);
  return [
    weekday, weekday >= 5 ? 1 : 0, hour, hour === 0 ? 1 : 0,
    pyWords(tagline), Math.log1p(descriptionChars), descriptionChars > 0 ? 1 : 0,
    topicList(topics).length, pyWords(name),
  ];
}

// ---------- scoring ----------

function scoreLaunch({ name, tagline, description, topics, launched }) {
  const words = tfidf(launchText(name, tagline, description, topics));
  let logit = MODEL.intercept;
  const contributions = [];
  for (const [i, value] of words) {
    const c = value * MODEL.term_weights[i];
    logit += c;
    contributions.push([MODEL.terms[i], c]);
  }
  numericFeatures(name, tagline, description, topics, launched).forEach((x, j) => {
    logit += ((x - MODEL.numeric_mean[j]) / MODEL.numeric_scale[j]) * MODEL.numeric_weights[j];
  });
  const probability = 1 / (1 + Math.exp(-logit));
  contributions.sort((a, b) => b[1] - a[1]);
  return {
    probability,
    timesBaseRate: probability / MODEL.base_rate,
    percentile: percentile(probability),
    helping: contributions.filter(c => c[1] > 0).slice(0, 5).map(c => c[0]),
    hurting: contributions.filter(c => c[1] < 0).reverse().slice(0, 5).map(c => c[0]),
  };
}

// Share of 2024 test launches scoring below p (interpolated between percentiles).
function percentile(p) {
  const q = MODEL.test_score_percentiles;
  if (p <= q[0]) return 0;
  if (p >= q[100]) return 100;
  let k = 0;
  while (q[k + 1] < p) k++;
  return k + (p - q[k]) / ((q[k + 1] - q[k]) || 1);
}

// ---------- input checks, matching src/predict.py ----------

function pacificNow() {
  const parts = Object.fromEntries(new Intl.DateTimeFormat("en-CA", {
    timeZone: "America/Los_Angeles", year: "numeric", month: "2-digit", day: "2-digit",
    hour: "2-digit", minute: "2-digit", hourCycle: "h23",
  }).formatToParts(new Date()).map(p => [p.type, p.value]));
  return `${parts.year}-${parts.month}-${parts.day}T${parts.hour}:${parts.minute}`;
}

function nextMidnightLaunch() {
  const [date] = pacificNow().split("T");
  const [y, m, d] = date.split("-").map(Number);
  const next = new Date(Date.UTC(y, m - 1, d + 1));
  return `${next.toISOString().slice(0, 10)}T00:01`;
}

function checkInputs(raw) {
  const warnings = [];
  const clean = value => (value || "").split(/\s+/).filter(Boolean).join(" ");
  const fields = { name: clean(raw.name), tagline: clean(raw.tagline), description: clean(raw.description) };
  for (const field of ["name", "tagline"]) {
    if (!fields[field]) throw new Error(`The ${field} is required.`);
  }
  for (const field of ["name", "tagline", "description"]) {
    const length = pyLen(fields[field]);
    if (length > MODEL.max_text_chars) {
      warnings.push(`The ${field} is ${length.toLocaleString()} characters; only the first ${MODEL.max_text_chars.toLocaleString()} are used.`);
      fields[field] = pySlice(fields[field], MODEL.max_text_chars);
    }
  }
  const launched = raw.launched || nextMidnightLaunch();
  if (!/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}/.test(launched)) throw new Error("Could not read the launch time.");
  if (pyLen(fields.tagline) > TAGLINE_LIMIT) {
    warnings.push(`The tagline is ${pyLen(fields.tagline)} characters; Product Hunt allows ${TAGLINE_LIMIT}.`);
  }
  if (!fields.description) warnings.push("No description given; scores are usually lower without one.");
  const letters = `${fields.name} ${fields.tagline}`.match(/\p{L}/gu) || [];
  if (letters.length && letters.filter(c => c.charCodeAt(0) < 128).length / letters.length < 0.5) {
    warnings.push("The text looks mostly non-English; the model learned from English launches.");
  }
  const topics = topicList(raw.topics.replace(/\s*,\s*/g, ",").replace(/ /g, "-"));
  const unknown = topics.filter(t => !MODEL.index.has(t.replace(/-/g, "_")));
  if (unknown.length) warnings.push(`Topics the model has not seen are ignored: ${unknown.join(", ")}.`);
  if (launched.slice(0, 16) < pacificNow().slice(0, 10)) {
    warnings.push("The launch time is in the past; the score is what the model would have predicted then.");
  }
  return { ...fields, topics: topics.join("|"), launched, warnings };
}

// ---------- page ----------

function showResult(result, warnings) {
  const pct = result.probability < 0.001 ? "under 0.1%" : `${(result.probability * 100).toFixed(1)}%`;
  const rank = result.percentile >= 50
    ? `Top ${Math.max(1, Math.round(100 - result.percentile))}% of 2024 launches`
    : `Bottom ${Math.max(1, Math.round(result.percentile))}% of 2024 launches`;
  const words = list => list.length ? list.map(w => `<em>${escapeHtml(w.replace(/_/g, " "))}</em>`).join(", ") : "none";
  document.getElementById("checker-result").innerHTML = `
    ${warnings.map(w => `<p class="warn">${escapeHtml(w)}</p>`).join("")}
    <div class="example">
      <div class="pitch">Chance of a top-5 finish</div>
      <div class="score ${result.timesBaseRate >= 1 ? "hi" : "lo"}">${pct}</div>
      <div class="why">${result.timesBaseRate < 0.1 ? "under 0.1" : result.timesBaseRate.toFixed(1)}&times; a typical launch &middot; ${rank}<br>
        Words helping: ${words(result.helping)}<br>Words hurting: ${words(result.hurting)}</div>
    </div>`;
}

function showError(message) {
  document.getElementById("checker-result").innerHTML = `<p class="warn err">${escapeHtml(message)}</p>`;
}

function escapeHtml(text) {
  return text.replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

async function initChecker() {
  const form = document.getElementById("checker-form");
  if (!form) return;
  const button = form.querySelector("button");
  form.elements.launched.value = nextMidnightLaunch();
  try {
    MODEL = await loadModel("model/text_model.json");
    document.getElementById("topic-hints").textContent = MODEL.topics.slice(0, 14).join(", ");
    button.disabled = false;
    button.textContent = "Check my launch";
  } catch (error) {
    showError(`The model could not be loaded (${error.message}). Try reloading the page.`);
    return;
  }
  form.addEventListener("submit", event => {
    event.preventDefault();
    try {
      const inputs = checkInputs({
        name: form.elements.name.value, tagline: form.elements.tagline.value,
        description: form.elements.description.value, topics: form.elements.topics.value,
        launched: form.elements.launched.value,
      });
      showResult(scoreLaunch(inputs), inputs.warnings);
    } catch (error) {
      showError(error.message);
    }
  });
}

if (typeof document !== "undefined") document.addEventListener("DOMContentLoaded", initChecker);
