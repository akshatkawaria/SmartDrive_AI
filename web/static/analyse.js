import { $, $$, esc, getJSON, fx, pct, mmss, isNum, unit, lineChart, windowStrip, stateBand, tabs, errorState, emptyState } from './common.js';

const form = $('#form'), status = $('#status'), go = $('#go'), out = $('#result');
const KEY = 'smartdrive:last-trip';
let trip = null, selected = 0;

// ------------------------------------------------------------------ form
const source = () => form.source.value;
function showSource() {
  $$('[data-for]').forEach((el) => { el.hidden = el.dataset.for !== source(); });
  status.textContent = ''; status.classList.remove('is-error');
}
$$('input[name="source"]').forEach((r) => r.addEventListener('change', showSource));

async function loadMeta() {
  try {
    const m = await getJSON('/api/meta');
    $('#model-chip').textContent = `Model ${m.model.algorithm} v${m.model.model_version}, pipeline v${m.model.pipeline_version}, ${m.model.window_s} s windows`;
    $('#demo').innerHTML = m.demo_trips.map((d) => `<option>${esc(d)}</option>`).join('');
    if (m.uah_trips.length) {
      $('#uah').innerHTML = m.uah_trips.map((t) => { const p = t.split('-'); return `<option value="${esc(t)}">${esc(`${p[2]}, ${p[3]}, ${p[4]}, ${t.slice(0, 8)}`)}</option>`; }).join('');
    } else {
      $('#src-uah').disabled = true;
      $('#lbl-uah').title = 'No licensed UAH-DriveSet copy on this server';
    }
    $$('[data-disclaimer]').forEach((el) => { el.textContent = m.disclaimer; });
  } catch (e) {
    $('#model-chip').textContent = 'Model unavailable';
    $('#model-chip').classList.add('chip--out');
    status.textContent = `${e.message}`; status.classList.add('is-error');
    go.disabled = true;
  }
}

form.addEventListener('submit', async (e) => {
  e.preventDefault();
  const fd = new FormData();
  fd.set('source', source());
  fd.set('gyro_unit', form.gyro_unit.value);
  fd.set('accel', form.accel.value);
  const need = (input, msg) => { if (!input.files.length) { status.textContent = msg; status.classList.add('is-error'); input.focus(); return false; } return true; };
  if (source() === 'demo') fd.set('demo', form.demo.value);
  if (source() === 'uah') fd.set('uah', form.uah.value);
  if (source() === 'csv') { if (!need(form.file, 'Choose a trip CSV first.')) return; fd.set('file', form.file.files[0]); }
  if (source() === 'pair') {
    if (!need(form.acc_file, 'Choose Accelerometer.csv first.') || !need(form.gyro_file, 'Choose Gyroscope.csv first.')) return;
    fd.set('acc_file', form.acc_file.files[0]); fd.set('gyro_file', form.gyro_file.files[0]);
  }
  status.classList.remove('is-error');
  status.textContent = 'Validating, cleaning, resampling and classifying the trip…';
  go.disabled = true; go.setAttribute('aria-busy', 'true');
  out.innerHTML = '<div class="block"><div class="skeleton skeleton--row" aria-hidden="true"></div><div class="skeleton skeleton--chart" aria-hidden="true"></div></div>';
  try {
    trip = await getJSON('/api/analyse', { method: 'POST', body: fd });
    try { sessionStorage.setItem(KEY, JSON.stringify(trip)); } catch { /* too large to keep: fine */ }
    status.textContent = trip.result ? `Trip analysed: ${trip.result.summary.n_windows} windows classified.` : 'Trip refused.';
    render();
    out.scrollIntoView({ behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth', block: 'start' });
  } catch (err) {
    status.textContent = '';
    errorState(out, 'The trip was not analysed', `${err.message} Check the file and try again.`);
  } finally {
    go.disabled = false; go.removeAttribute('aria-busy');
  }
});

// ------------------------------------------------------------------ result
const verdictCls = (v) => (v === 'Aggressive' ? 'is-found' : '');

function stat(label, value, sub = '', cls = '') {
  return `<dl class="stat ${cls}"><dt>${esc(label)}</dt><dd>${value}</dd>${sub ? `<div class="sub">${sub}</div>` : ''}</dl>`;
}

function notesHtml(t) {
  const n = [];
  if (t.kind === 'uah') n.push(['note--out', '<b>In-sample.</b> The deployed model was trained on all 28 UAH trips, including this one. The genuine result, from the model that never saw this driver, is below.']);
  if (t.kind === 'field') n.push(['', '<b>No labels exist</b> for this recording, so its predictions cannot be checked. Different phone, mount, vehicle and country than the training data.']);
  (t.result?.summary.notes || []).forEach((x) => n.push([x.includes('outside the range') ? 'note--out' : '', esc(x)]));
  (t.report?.errors || []).forEach((x) => n.push(['note--out', `<b>Refused:</b> ${esc(x)}`]));
  (t.report?.warnings || []).forEach((x) => n.push(['', `<b>Check:</b> ${esc(x)}`]));
  return n.length ? `<div class="notes">${n.map(([c, h]) => `<p class="note ${c}">${h}</p>`).join('')}</div>` : '';
}

function validationHtml(rep) {
  if (!rep) return '';
  const s = rep.stats || {};
  return `<div class="panels panels--4" style="margin-top: var(--space-lg)">
    ${stat('Rows', unit((s.rows ?? 0).toLocaleString('en'), 'rows'))}
    ${stat('Duration', unit(fx(s.duration_s, 0), 's'))}
    ${stat('Sampling', unit(fx(s.estimated_hz, 1), 'Hz'), (s.estimated_hz || 0) >= 8 ? 'fast enough' : 'below 8 Hz, check', (s.estimated_hz || 0) >= 8 ? '' : 'is-out')}
    ${stat('Missing values', unit(fx(s.missing_pct, 1), '%'), (s.missing_pct || 0) < 5 ? 'below 5 %' : 'above 5 %, check', (s.missing_pct || 0) < 5 ? '' : 'is-out')}
  </div>`;
}

function render() {
  const t = trip;
  if (!t) { out.innerHTML = ''; return; }
  const head = `<div class="block__head"><h2>${esc(t.name)}</h2><span class="chips"><span class="chip">${esc(t.kind_label)}</span></span></div>`;
  if (!t.result) {
    out.innerHTML = `<section class="block">${head}<div class="state state--error ticks"><h3>The trip could not be analysed</h3><p>${esc(t.error || 'Unknown error')}</p></div>${validationHtml(t.report)}${notesHtml(t)}</section>`;
    return;
  }
  const r = t.result, sm = r.summary, wins = r.windows;
  const oor = sm.share_windows_outside_training_range;
  selected = wins.reduce((best, w, i) => (w.prob_aggressive > wins[best].prob_aggressive ? i : best), 0);
  const ho = r.heldout;
  out.innerHTML = `
  <section class="block" aria-labelledby="res-title">
    <div class="block__head"><h2 id="res-title">${esc(t.name)}</h2><span class="chips"><span class="chip">${esc(t.kind_label)}</span><span class="chip">${fx(sm.analysed_duration_s, 0)} s analysed</span><span class="chip">${esc(sm.model)}, ${sm.window_s} s windows</span></span></div>
    <div class="panels"><div class="reading">
      <div><div class="small muted">Trip verdict, Aggressive when mean P ≥ 0.5</div><div class="reading__value ${verdictCls(sm.overall_prediction)}">${esc(sm.overall_prediction)}</div></div>
      <div class="reading__stats">
        ${stat('Mean P(aggressive)', `<span class="num">${fx(sm.mean_prob_aggressive)}</span>`)}
        ${stat('Windows', `<span class="num">${sm.n_windows}</span>`, Object.entries(sm.window_counts).map(([k, v]) => `${esc(k)} ${v}`).join(', '))}
        ${stat('Outside training range', isNum(oor) ? unit(pct(oor), '%') : 'n/a', 'of windows', isNum(oor) && oor > 0.25 ? 'is-out' : '')}
      </div>
    </div></div>
    ${notesHtml(t)}
    ${ho ? `<div class="block__head" style="margin-top: var(--space-xl)"><h2>Genuine held-out result</h2><p>Scored by the model trained without driver ${esc(ho.driver)}</p></div>
      <div class="panels panels--3">${stat('Instructed behaviour', esc(ho.truth), 'dataset ground truth')}${stat('Held-out verdict', esc(ho.verdict), `mean P ${fx(ho.mean_p)}`, verdictCls(ho.verdict))}${stat('Windows correct', unit(pct(ho.windows_correct), '%'), `of ${ho.windows} windows`, ho.verdict === ho.truth ? '' : 'is-out')}</div>` : ''}
  </section>

  <section class="block" aria-label="Trip detail">
    <div class="tabs" role="tablist" aria-label="Trip detail">
      <button type="button" role="tab" id="t-tl" aria-controls="p-tl" aria-selected="true">Timeline</button>
      <button type="button" role="tab" id="t-ex" aria-controls="p-ex" aria-selected="false">Explain a window</button>
      <button type="button" role="tab" id="t-sig" aria-controls="p-sig" aria-selected="false">Signals</button>
      <button type="button" role="tab" id="t-risk" aria-controls="p-risk" aria-selected="false">Risk index (experimental)</button>
      <button type="button" role="tab" id="t-sen" aria-controls="p-sen" aria-selected="false">Sensors and range</button>
      ${r.route ? '<button type="button" role="tab" id="t-route" aria-controls="p-route" aria-selected="false">Route</button>' : ''}
    </div>
    <div role="tabpanel" id="p-tl" aria-labelledby="t-tl">${timelineHtml(r)}</div>
    <div role="tabpanel" id="p-ex" aria-labelledby="t-ex" hidden>${explainShell(wins)}</div>
    <div role="tabpanel" id="p-sig" aria-labelledby="t-sig" hidden>${signalsHtml(r)}</div>
    <div role="tabpanel" id="p-risk" aria-labelledby="t-risk" hidden>${riskHtml(r)}</div>
    <div role="tabpanel" id="p-sen" aria-labelledby="t-sen" hidden>${sensorsHtml(r)}</div>
    ${r.route ? `<div role="tabpanel" id="p-route" aria-labelledby="t-route" hidden>${routeHtml(r)}</div>` : ''}
  </section>

  <section class="block">
    ${validationHtml(t.report)}
    <details class="more" style="margin-top: var(--space-lg)"><summary>All ${wins.length} windows</summary>${windowsTable(wins)}
      <p style="margin-bottom: var(--space-md)"><button class="btn btn--line btn--sm" type="button" id="dl">Download window predictions (CSV)</button></p></details>
    <details class="more"><summary>Preprocessing report</summary><pre>${esc(JSON.stringify(r.preprocessing, null, 2))}</pre></details>
  </section>`;
  tabs(out);
  $('#dl').addEventListener('click', () => download(wins));
  bindStrip();
  $('#win').addEventListener('change', (e) => { selected = +e.target.value; explain(); redrawStrip(); });
  explain();
}

// ---- timeline
function timelineHtml(r) {
  const ev = r.events, counts = {};
  ev.forEach((e) => { counts[e.kind] = (counts[e.kind] || 0) + 1; });
  const aggr = r.episodes.filter((e) => e.state === 'Aggressive');
  return `
    <div class="block__head"><h2>Window predictions</h2><p>${r.summary.window_s} s windows, 50 % overlap. Lime at or above 0.5; ringed windows are outside the training range. Select a window to explain it.</p></div>
    <div class="chart" id="strip" tabindex="0" aria-label="Window probabilities: use the arrow keys to select a window">${windowStrip(r.windows, { selected })}</div>
    <div class="chart" style="margin-top: var(--space-md)">${stateBand(r.episodes, ev)}</div>
    <div class="chart-legend"><span class="key"><i class="found"></i>aggressive (mean P ≥ 0.5)</span><span class="key"><i class="normal"></i>normal</span><span class="key"><i class="t3"></i>turn marker</span><span class="key"><i class="out"></i>outside training range</span></div>
    <div class="grid-12 block">
      <div>
        <div class="block__head"><h2>Event markers</h2><p>Threshold rules on the model's motion signals, not model predictions.</p></div>
        <div class="panels">${['Strong horizontal force', 'Turn', 'Outside training range'].map((k) => stat(k, `<span class="num">${counts[k] || 0}</span>`, { 'Strong horizontal force': `a_h above ${fx(r.thresholds.firm_acc, 1)} m/s²`, Turn: `|yaw rate| above ${fx(r.thresholds.turn_rate)} rad/s for 1.5 s`, 'Outside training range': 'window features outside UAH range' }[k], k === 'Outside training range' && counts[k] ? 'is-out' : '')).join('')}</div>
      </div>
      <div>
        <div class="block__head"><h2>Aggressive episodes</h2><p>Contiguous time with mean P ≥ 0.5.</p></div>
        ${aggr.length ? `<div class="table-wrap" tabindex="0"><table class="ledger"><thead><tr><th>Starts</th><th class="num">Length</th><th class="num">Peak P</th><th>Markers inside</th></tr></thead><tbody>${aggr.map((e) => {
          const inside = {}; ev.filter((x) => x.t >= e.t0 && x.t <= e.t1).forEach((x) => { inside[x.kind] = (inside[x.kind] || 0) + 1; });
          return `<tr class="is-live"><td>${mmss(e.t0)}</td><td class="num">${unit(fx(e.duration_s, 0), 's')}</td><td class="num">${fx(e.peak_p)}</td><td>${Object.entries(inside).map(([k, n]) => `${n} ${esc(k.toLowerCase())}`).join(', ') || 'none'}</td></tr>`;
        }).join('')}</tbody></table></div>` : '<div class="state ticks"><h3>No aggressive episodes</h3><p>No moment of this trip reached mean P(aggressive) ≥ 0.5.</p></div>'}
      </div>
    </div>`;
}
function bindStrip() {
  const el = $('#strip');
  el.addEventListener('click', (e) => { const i = e.target.closest('[data-i]')?.dataset.i; if (i !== undefined) { selected = +i; $('#win').value = selected; redrawStrip(); explain(); } });
  el.addEventListener('keydown', (e) => {
    const d = e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0;
    if (!d) return;
    e.preventDefault();
    selected = Math.max(0, Math.min(trip.result.windows.length - 1, selected + d));
    $('#win').value = selected; redrawStrip(); explain();
  });
}
function redrawStrip() { $('#strip').innerHTML = windowStrip(trip.result.windows, { selected }); }

// ---- explain
function explainShell(wins) {
  return `<div class="grid-21">
    <div>
      <div class="block__head"><h2>Explain a window</h2><p>Occlusion: the change in P(aggressive) when a feature is set to this trip's median. What the model relies on, not physical causes.</p></div>
      <div class="field" style="max-width: 32rem; margin-bottom: var(--space-lg)"><label for="win">Window</label>
        <select class="input" id="win">${wins.map((w, i) => `<option value="${i}"${i === selected ? ' selected' : ''}>${i + 1}: ${mmss(w.t_start)} to ${mmss(w.t_end)}, ${esc(w.predicted_class)} (${fx(w.prob_aggressive)})</option>`).join('')}</select></div>
      <div id="contrib"></div>
    </div>
    <div id="explain-side"></div>
  </div>`;
}
async function explain() {
  const box = $('#contrib'), side = $('#explain-side');
  if (!box) return;
  box.innerHTML = '<div class="skeleton skeleton--row" aria-hidden="true"></div>';
  try {
    const x = await getJSON(`/api/trips/${trip.id}/windows/${selected}/explain`);
    const max = Math.max(...x.contributions.map((c) => Math.abs(c.value)), 1e-9);
    box.innerHTML = `<ul class="compare">${x.contributions.map((c) => `<li class="${c.value > 0 ? 'is-model' : 'is-check'}"><span>${esc(c.description)}</span><span class="bar" aria-hidden="true"><i style="--v:${Math.abs(c.value) / max}"></i></span><span class="num">${c.value > 0 ? '+' : ''}${fx(c.value, 3)}</span></li>`).join('')}</ul>
      <div class="chart-legend"><span class="key"><i class="found"></i>pushes towards aggressive</span><span class="key"><i class="normal"></i>pushes towards normal</span></div>`;
    side.innerHTML = `<div class="panels">${stat('Prediction', esc(x.predicted_class), `confidence ${fx(x.confidence)}, ${mmss(x.t_start)} to ${mmss(x.t_end)}`, verdictCls(x.predicted_class))}${stat('P(aggressive)', `<span class="num">${fx(x.prob_aggressive)}</span>`)}</div>`;
  } catch (e) {
    box.innerHTML = `<div class="state state--error ticks"><h3>No explanation</h3><p>${esc(e.message)}</p></div>`;
    side.innerHTML = '';
  }
}

// ---- signals
function signalsHtml(r) {
  const s = r.signals, x = s.map((d) => d.t);
  const mk = (col, title, cls) => `<div class="chart" style="margin-bottom: var(--space-lg)">${lineChart({ x, series: [{ y: s.map((d) => d[col]), cls }], h: 150, yTitle: title, xFmt: mmss, label: title })}</div>`;
  const axes = (cols, title) => `<div class="chart" style="margin-bottom: var(--space-lg)">${lineChart({ x, series: cols.map((c, i) => ({ y: s.map((d) => d[c]), cls: `s-${i + 1}` })), h: 170, yTitle: title, xFmt: mmss, label: title })}</div>`;
  return `<div class="block__head"><h2>Motion signals the model reads</h2><p>Projections onto gravity: the same for any phone orientation.</p></div>
    ${mk('a_h', 'a_h, horizontal acceleration (m/s²): braking, accelerating, cornering', 's-1')}
    ${mk('a_v', 'a_v, vertical acceleration (m/s²): road vibration', 's-2')}
    ${mk('jerk_h', 'jerk_h, how abruptly the horizontal force changes (m/s³)', 's-1')}
    ${mk('yaw_rate', 'yaw rate (rad/s): turning', 's-2')}
    <div class="block__head" style="margin-top: var(--space-xl)"><h2>Phone axes after processing</h2></div>
    ${axes(['ax', 'ay', 'az'], 'Accelerometer, gravity removed (m/s²)')}
    ${axes(['gx', 'gy', 'gz'], 'Gyroscope (rad/s)')}
    <div class="chart-legend"><span class="key"><i class="t1"></i>x</span><span class="key"><i class="t2"></i>y</span><span class="key"><i class="t3"></i>z</span></div>`;
}

// ---- risk (experimental): share of analysed time with mean P ≥ 0.5, running along the trip
function riskHtml(r) {
  const sm = r.summary;
  const eps = r.episodes.filter((e) => e.state !== 'Not analysed');
  let agg = 0, tot = 0;
  const x = [], y = [];
  eps.forEach((e) => { tot += e.duration_s; if (e.state === 'Aggressive') agg += e.duration_s; x.push(e.t1); y.push(100 * agg / Math.max(tot, 1e-9)); });
  if (eps.length) { x.unshift(eps[0].t0); y.unshift(eps[0].state === 'Aggressive' ? 100 : 0); }
  const bands = r.risk_bands.map((b) => `${esc(b.name)} up to ${b.upper}`).join(', ');
  return `<p class="note note--found"><b>Experimental.</b> The index re-expresses the window predictions as a share of time. It is not an accident probability and was not validated against crashes, claims or expert ratings.</p>
    <div class="grid-12 block">
      <div class="measured ticks"><span class="measured__value">${fx(sm.risk_index, 0)}</span><span class="measured__label">risk index, ${esc(sm.risk_band)}</span><span class="measured__tol">${fx(sm.aggressive_time_share * sm.analysed_duration_s, 0)} s aggressive of ${fx(sm.analysed_duration_s, 0)} s analysed</span></div>
      <div>
        <div class="block__head"><h2>Running index</h2><p>R = 100 × time with mean P(aggressive) ≥ 0.5, divided by time analysed. Each 0.1 s moment counts once.</p></div>
        ${x.length > 1 ? `<div class="chart">${lineChart({ x, series: [{ y, cls: 's-found' }], h: 200, yDomain: [0, 100], xFmt: mmss, rules: r.risk_bands.slice(0, -1).map((b) => ({ y: b.upper, label: b.name })), label: 'Running risk index' })}</div>` : ''}
        <p class="help" style="margin-top: var(--space-sm)">Bands: ${bands}. Presentation choices, not calibrated thresholds.</p>
      </div>
    </div>`;
}

// ---- sensors and training range
function sensorsHtml(r) {
  const g = r.gravity, p = r.preprocessing, grid = r.grid;
  const raw = p.accel_includes_gravity;
  const feats = r.features_vs_training || [];
  return `<div class="panels panels--4">
      ${stat('Gravity axis', g ? `<span class="num">${esc(g.sign)}${esc(g.axis)}</span>` : 'n/a', g ? `mount tilt ${fx(g.tilt_deg, 0)}° off that axis` : 'needs one raw-accelerometer file')}
      ${stat('Accelerometer', raw ? 'raw' : 'linear', raw ? 'gravity included' : 'vertical not measurable', raw ? '' : 'is-out')}
      ${stat('Grid', unit(fx(grid.hz, 0), 'Hz'), `${grid.points.toLocaleString('en')} points, ${fx(grid.duration_s / 60, 1)} min, ${grid.segments} gap-free pieces`)}
      ${stat('Filters', unit(`${grid.gravity_cutoff_hz} / ${grid.lowpass_hz}`, 'Hz'), 'gravity estimate / noise low-pass')}
    </div>
    <div class="block__head block"><h2>This trip against the training data</h2><p>Outside both training ranges means a different phone, mount, car or road: predictions are less reliable.</p></div>
    ${feats.length ? `<div class="table-wrap" tabindex="0"><table class="ledger"><thead><tr><th>Feature</th><th class="num">This trip, median</th><th class="num">Training Normal, p5 to p95</th><th class="num">Training Aggressive, p5 to p95</th><th>Range</th></tr></thead><tbody>${feats.map((f) => {
      const n = f.training.Normal || {}, a = f.training.Aggressive || {};
      const lo = Math.min(n.p5 ?? Infinity, a.p5 ?? Infinity), hi = Math.max(n.p95 ?? -Infinity, a.p95 ?? -Infinity);
      const inside = f.trip_median >= lo && f.trip_median <= hi;
      return `<tr><td>${esc(f.description)}</td><td class="num">${fx(f.trip_median, 3)}</td><td class="num">${fx(n.p5, 3)} to ${fx(n.p95, 3)}</td><td class="num">${fx(a.p5, 3)} to ${fx(a.p95, 3)}</td><td>${inside ? 'inside' : '<span class="chip chip--out">outside</span>'}</td></tr>`;
    }).join('')}</tbody></table></div>` : '<p class="muted">Training reference missing: run <code>python -m src.analysis_v2</code>.</p>'}`;
}

function routeHtml(r) {
  const pts = r.route.filter((p) => isNum(p.lat) && isNum(p.lon));
  if (pts.length < 3) return '<p class="muted">No usable GPS in this recording.</p>';
  const lats = pts.map((p) => p.lat), lons = pts.map((p) => p.lon);
  const la0 = Math.min(...lats), la1 = Math.max(...lats), lo0 = Math.min(...lons), lo1 = Math.max(...lons);
  const k = Math.cos((la0 + la1) / 2 * Math.PI / 180), W = 800, H = 460, pad = 20;
  const sx = (W - 2 * pad) / ((lo1 - lo0) * k || 1), sy = (H - 2 * pad) / ((la1 - la0) || 1), s = Math.min(sx, sy);
  const pAt = (t) => { const w = r.windows.filter((x) => t >= x.t_start && t < x.t_end); return w.length ? w.reduce((a, x) => a + x.prob_aggressive, 0) / w.length : null; };
  const dots = pts.map((p) => { const q = pAt(p.t); return `<circle class="${q === null ? 'f-gap' : q >= 0.5 ? 'f-found' : 'f-normal'}" cx="${(pad + (p.lon - lo0) * k * s).toFixed(1)}" cy="${(H - pad - (p.lat - la0) * s).toFixed(1)}" r="2.2"/>`; }).join('');
  return `<div class="block__head"><h2>Route</h2><p>GPS, shown for context only; never a model input. Coloured by the windows covering each point.</p></div><div class="chart"><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Route of the trip">${dots}</svg></div>`;
}

function windowsTable(wins) {
  return `<div class="table-wrap" tabindex="0"><table class="ledger"><thead><tr><th>#</th><th>Start</th><th>End</th><th>Prediction</th><th class="num">P(aggressive)</th><th class="num">Confidence</th><th>Range</th></tr></thead><tbody>${wins.map((w, i) => `<tr${w.prob_aggressive >= 0.5 ? ' class="is-live"' : ''}><td>${i + 1}</td><td>${mmss(w.t_start)}</td><td>${mmss(w.t_end)}</td><td>${esc(w.predicted_class)}</td><td class="num">${fx(w.prob_aggressive, 3)}</td><td class="num">${fx(w.confidence, 3)}</td><td>${w.in_training_range === false ? `<span class="chip chip--out">outside, ${w.n_features_out_of_range} features</span>` : 'inside'}</td></tr>`).join('')}</tbody></table></div>`;
}

function download(wins) {
  const cols = Object.keys(wins[0]);
  const csv = [cols.join(','), ...wins.map((w) => cols.map((c) => w[c]).join(','))].join('\n');
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([csv], { type: 'text/csv' }));
  a.download = 'smartdrive_windows.csv';
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

// ------------------------------------------------------------------ start
showSource();
loadMeta();
try {
  const last = JSON.parse(sessionStorage.getItem(KEY) || 'null');
  if (last && last.result) {
    trip = last; render();
    // the server keeps explanations for recent trips only; say so if this one has gone
    status.textContent = 'Showing the trip you analysed last in this tab.';
  } else {
    emptyState(out, 'No trip analysed yet', 'Pick a demo trip and press <b>Analyse trip</b>, or upload your own recording. The verdict, each window, the signals and the training-range check appear here.');
    out.firstElementChild.classList.add('block');
  }
} catch { /* storage unavailable */ }
