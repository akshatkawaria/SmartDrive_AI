import { $, esc, getJSON, fx, pct, isNum, compareList, tabs, errorState } from './common.js';

const view = $('#view');

function render(d) {
  const totalMin = d.uah_classes.reduce((a, c) => a + c.minutes, 0);
  const tr = d.trips || [];
  const byDriver = {};
  tr.forEach((t) => { (byDriver[t.driver] ||= { Normal: 0, Aggressive: 0 })[t.label] += 1; });
  view.removeAttribute('aria-busy');
  view.innerHTML = `
  <section aria-labelledby="ds">
    <h2 id="ds" class="visually-hidden">Datasets</h2>
    <div class="table-wrap" tabindex="0"><table class="ledger">
      <thead><tr><th>Dataset</th><th>Used for</th><th>Size</th><th>Licence</th></tr></thead>
      <tbody>${d.datasets.map((s, i) => `<tr${i === 0 ? ' class="is-live"' : ''}><td>${esc(s.name)}<div class="small muted">${esc(s.cite)}</div></td><td>${esc(s.role)}</td><td>${s.facts.map(([v, k]) => `<span class="num">${esc(v)}</span> ${esc(k)}`).join('<br>')}</td><td>${esc(s.licence)}</td></tr>`).join('')}</tbody>
    </table></div>
    <p class="help" style="margin-top: var(--space-sm)">The datasets are never pooled, because their labels mean different things.</p>
  </section>

  <section class="block grid-2" aria-labelledby="uah">
    <div>
      <div class="block__head"><h2 id="uah">UAH-DriveSet, by instructed behaviour</h2><p>Trip-level labels: what each driver was told to do for the whole trip.</p></div>
      ${compareList(d.uah_classes.map((c) => ({ name: `${c.name}, ${c.trips} trips`, value: c.minutes, kind: c.name === 'Aggressive' ? 'model' : c.name === 'Normal' ? 'check' : 'baseline' })), Math.max(...d.uah_classes.map((c) => c.minutes)), 1)}
      <p class="help" style="margin-top: var(--space-sm)">Minutes of recording, ${fx(totalMin, 0)} in all. ${isNum(d.windows_used.normal) ? `60 s windows used: ${d.windows_used.normal} normal, ${d.windows_used.aggressive} aggressive.` : ''} Drowsy is a different construct: excluded, never relabelled.</p>
    </div>
    <div>
      <div class="block__head"><h2>Data-quality checks</h2><p>Read from the files, not the dataset descriptions.</p></div>
      <div class="table-wrap" tabindex="0"><table class="ledger"><thead><tr><th>Check</th><th>Result</th><th>Status</th></tr></thead>
      <tbody>${d.quality.map((q) => `<tr><td>${esc(q.check)}</td><td>${esc(q.value)}</td><td>${q.ok ? 'passes' : '<span class="chip chip--out">limits use</span>'}</td></tr>`).join('')}</tbody></table></div>
    </div>
  </section>

  <section class="block" aria-labelledby="more">
    <h2 id="more" class="visually-hidden">Per dataset</h2>
    <div class="tabs" role="tablist" aria-label="Per dataset">
      <button type="button" role="tab" id="d-tr" aria-controls="dp-tr" aria-selected="true">UAH trips</button>
      <button type="button" role="tab" id="d-fe" aria-controls="dp-fe" aria-selected="false">Ferreira 2017</button>
      <button type="button" role="tab" id="d-ze" aria-controls="dp-ze" aria-selected="false">Zenodo events</button>
      <button type="button" role="tab" id="d-na" aria-controls="dp-na" aria-selected="false">Nazirkar audit (v1)</button>
    </div>
    <div role="tabpanel" id="dp-tr" aria-labelledby="d-tr">
      <div class="panels panels--3" style="margin-bottom: var(--space-lg)">${Object.entries(byDriver).slice(0, 6).map(([k, v]) => `<dl class="stat"><dt>Driver ${esc(k)}</dt><dd><span class="num">${v.Normal + v.Aggressive}</span><span class="u">\u2009trips</span></dd><div class="sub">${v.Normal} normal, ${v.Aggressive} aggressive</div></dl>`).join('')}</div>
      ${tr.length ? `<div class="table-wrap" tabindex="0"><table class="ledger"><thead><tr><th>Trip</th><th>Driver</th><th>Road</th><th>Label</th><th class="num">Held-out P</th><th class="num">Windows</th><th>Held-out verdict</th></tr></thead>
      <tbody>${tr.map((t) => `<tr><td>${esc(t.trip_id)}</td><td>${esc(t.driver)}</td><td>${esc(t.road)}</td><td>${esc(t.label)}</td><td class="num">${fx(t.proba, 3)}</td><td class="num">${t.n_windows}</td><td>${(t.pred === 1 ? 'Aggressive' : 'Normal') === t.label ? 'right' : '<span class="chip chip--out">wrong</span>'}</td></tr>`).join('')}</tbody></table></div>` : '<p class="muted">Trip table not found.</p>'}
      <p class="help" style="margin-top: var(--space-sm)">A window means "from an aggressively driven trip", not "contains a harsh manoeuvre".</p>
    </div>
    <div role="tabpanel" id="dp-fe" aria-labelledby="d-fe" hidden>
      <p class="lead">Video-annotated aggressive braking, acceleration, turns and lane changes. Within Ferreira our features reach macro-F1 <b>${fx(d.ferreira.within_macro_f1)}</b> (AUC ${fx(d.ferreira.within_auc)}); the UAH model does <b>not</b> transfer (macro-F1 ${fx(d.ferreira.cross_macro_f1)}).</p>
    </div>
    <div role="tabpanel" id="dp-ze" aria-labelledby="d-ze" hidden>
      <p class="lead">Escottá &amp; Beccaro (2022), CC BY 4.0. One driver annotated 169 manoeuvres by voice over three trips. Linear acceleration only, so the deployed pipeline's gravity projection cannot be applied.</p>
      ${d.zenodo ? `<p class="help" style="margin: var(--space-sm) 0 var(--space-lg)">MD5 of all ${d.zenodo.n_files} files checked against Zenodo: ${d.zenodo.md5_ok ? 'all match' : 'mismatch'}.</p>
      ${d.zenodo.plausibility ? `<div class="table-wrap" tabindex="0"><table class="ledger"><thead><tr><th>Class</th><th>Physics check</th><th class="num">Events</th><th class="num">Consistent</th></tr></thead><tbody>${d.zenodo.plausibility.map((p) => `<tr><td>${esc(p.class_name)}</td><td>${esc(p.rule)}</td><td class="num">${p.n}</td><td class="num">${p.consistent}</td></tr>`).join('')}</tbody></table></div>` : ''}` : '<p class="muted">Run <code>python -m src.event_experiment</code>.</p>'}
    </div>
    <div role="tabpanel" id="dp-na" aria-labelledby="d-na" hidden>
      <div class="panels panels--4">
        <dl class="stat is-out"><dt>Normal time stationary</dt><dd><span class="num">${pct(d.nazirkar.normal_stationary)}</span><span class="u">\u2009%</span></dd><div class="sub">below 0.5 m/s</div></dl>
        <dl class="stat"><dt>v1 macro-F1</dt><dd class="num">${fx(d.nazirkar.v1_macro_f1)}</dd><div class="sub">leave-one-trip-out</div></dl>
        <dl class="stat"><dt>GPS speed alone</dt><dd class="num">${fx(d.nazirkar.speed_only)}</dd><div class="sub">beat v1</div></dl>
        <dl class="stat is-out"><dt>v1 on moving windows</dt><dd class="num">${fx(d.nazirkar.moving_only)}</dd><div class="sub">chance</div></dl>
      </div>
      <p class="note" style="margin-top: var(--space-md)">The v1 labels encode moving versus stopped, which is why pipeline v2 moved to UAH-DriveSet. ${d.nazirkar.recheck ? esc(d.nazirkar.recheck) : ''}</p>
    </div>
  </section>

  <section class="block" aria-labelledby="repro">
    <div class="block__head"><h2 id="repro">Reproduce</h2><p>UAH-DriveSet needs its licence accepted; it is never redistributed.</p></div>
    <details class="more" open><summary>Commands</summary><pre>pip install -r requirements.txt
python scripts/download_dataset.py --dataset uah --accept-uah-licence
python -m src.experiment &amp;&amp; python -m src.analysis_v2
python -m pytest
uvicorn web.server:app --port 8000</pre></details>
  </section>`;
  tabs(view);
}

async function load() {
  try { render(await getJSON('/api/data')); } catch (e) { errorState(view, 'The dataset facts did not load', e.message, load); }
}
load();
