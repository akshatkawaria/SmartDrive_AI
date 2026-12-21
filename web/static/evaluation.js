import { $, esc, getJSON, fx, isNum, unit, compareList, lineChart, tabs, errorState, emptyState } from './common.js';

const view = $('#view');
const stat = (label, value, sub = '', cls = '') => `<dl class="stat ${cls}"><dt>${esc(label)}</dt><dd>${value}</dd>${sub ? `<div class="sub">${sub}</div>` : ''}</dl>`;
const NAMES = { acc: 'Accelerometer only', rot: 'Rotation only', fusion_no_vertical: 'Both, without vertical', fusion: 'Both sensors (selected)' };

function confusion(m) {
  const tot = m.tn + m.fp + m.fn + m.tp, cell = (v, lbl) => {
    const share = v / Math.max(1, tot);
    return `<div class="cell" style="--v:${Math.min(1, share * 2)}"><b>${v}</b>${lbl}</div>`;
  };
  return `<div class="cm" role="table" aria-label="Confusion matrix for ${esc(m.model)}">
    <div></div><div>Predicted normal</div><div>Predicted aggressive</div>
    <div>True normal</div>${cell(m.tn, 'correct')}${cell(m.fp, 'false alarm')}
    <div>True aggressive</div>${cell(m.fn, 'missed')}${cell(m.tp, 'caught')}
  </div>`;
}

function render(d) {
  if (!d.available) {
    emptyState(view, 'Results missing', 'Run <code>python -m src.experiment</code> and <code>python -m src.analysis_v2</code>, then reload.');
    return;
  }
  const tp = d.pooled, sel = d.selection;
  const models = [...d.models].sort((a, b) => b.test_macro_f1 - a.test_macro_f1);
  const selModel = d.models.find((m) => m.model === sel.model) || models[0];
  const ev = d.event_experiment;
  view.removeAttribute('aria-busy');
  view.innerHTML = `
  <section aria-labelledby="lead">
    <div class="grid-12">
      <div class="measured ticks"><h2 id="lead" class="visually-hidden">Selected model</h2>
        <span class="measured__value">${fx(tp.macro_f1, 3)}</span>
        <span class="measured__label">macro-F1, pooled windows of held-out drivers</span>
        <span class="measured__tol">${esc(sel.model)}, ${sel.window_s} s windows, chosen on validation (${fx(sel.val_macro_f1, 3)}), nested leave-one-driver-out, class weights from training folds</span>
      </div>
      <div class="panels panels--3">
        ${stat('Balanced accuracy', `<span class="num">${fx(tp.balanced_accuracy, 3)}</span>`)}
        ${stat('ROC-AUC', `<span class="num">${fx(tp.roc_auc, 3)}</span>`)}
        ${stat('Accuracy', `<span class="num">${fx(tp.accuracy, 3)}</span>`)}
        ${stat('Aggressive recall', `<span class="num">${fx(tp.recall_aggressive, 3)}</span>`, `precision ${fx(tp.precision_aggressive, 3)}`, 'is-found')}
        ${stat('Normal recall', `<span class="num">${fx(tp.recall_normal, 3)}</span>`, `precision ${fx(tp.precision_normal, 3)}`)}
        ${stat('Windows', `<span class="num">${tp.support_normal + tp.support_aggressive}</span>`, `${tp.support_normal} normal, ${tp.support_aggressive} aggressive`)}
      </div>
    </div>
  </section>

  <section class="block grid-21" aria-labelledby="algo">
    <div>
      <div class="block__head"><h2 id="algo">Algorithms compared</h2><p>${sel.window_s} s windows, test macro-F1 on held-out drivers.</p></div>
      ${compareList(models.map((m) => ({ name: m.model, value: m.test_macro_f1, kind: m.model === sel.model ? 'model' : 'check' })))}
    </div>
    <div>
      <div class="block__head"><h2>Confusion matrix</h2></div>
      <div class="field" style="margin-bottom: var(--space-md)"><label for="cm-model">Model</label><select class="input" id="cm-model">${models.map((m) => `<option${m.model === sel.model ? ' selected' : ''}>${esc(m.model)}</option>`).join('')}</select></div>
      <div id="cm">${confusion(selModel)}</div>
    </div>
  </section>

  <section class="block grid-2" aria-labelledby="validity">
    <div>
      <div class="block__head"><h2 id="validity">Is it more than a speed detector?</h2><p>Every row keeps drivers apart, except the last, which shows what leaking does.</p></div>
      ${compareList(d.validity.map((v) => ({ name: v.name, value: v.macro_f1, kind: v.kind })))}
    </div>
    <div class="notes" style="align-content: start">
      <p class="note"><b>Speed is not the shortcut.</b> With equal speed distributions (speed AUC ${fx(d.speed_matched.speed_auc)}) the model keeps ${fx(d.speed_matched.macro_f1)}.</p>
      <p class="note"><b>Moving only:</b> ${fx(d.moving_only.macro_f1)} on ${d.moving_only.n} windows above 20 km/h.</p>
      <p class="note note--out"><b>Leaky split</b> reports ${fx(d.leaky)}; every number on this page uses driver splits instead.</p>
    </div>
  </section>

  <section class="block" aria-labelledby="more">
    <h2 id="more" class="visually-hidden">More results</h2>
    <div class="tabs" role="tablist" aria-label="More results">
      <button type="button" role="tab" id="e-dr" aria-controls="ep-dr" aria-selected="true">Each unseen driver</button>
      <button type="button" role="tab" id="e-ab" aria-controls="ep-ab" aria-selected="false">Sensor ablation</button>
      <button type="button" role="tab" id="e-win" aria-controls="ep-win" aria-selected="false">Window length</button>
      <button type="button" role="tab" id="e-imp" aria-controls="ep-imp" aria-selected="false">Feature importance</button>
      <button type="button" role="tab" id="e-all" aria-controls="ep-all" aria-selected="false">All metrics</button>
    </div>
    <div role="tabpanel" id="ep-dr" aria-labelledby="e-dr">
      <div class="table-wrap" tabindex="0"><table class="ledger"><thead><tr><th>Held-out driver</th><th class="num">Macro-F1</th><th class="num">ROC-AUC</th><th class="num">Normal recall</th><th class="num">Aggressive recall</th></tr></thead>
      <tbody>${d.per_driver.map((r) => `<tr><td>${esc(r.driver)}</td><td class="num">${fx(r.macro_f1, 3)}</td><td class="num">${fx(r.roc_auc, 3)}</td><td class="num">${fx(r.recall_normal, 3)}</td><td class="num">${fx(r.recall_aggressive, 3)}</td></tr>`).join('')}</tbody></table></div>
    </div>
    <div role="tabpanel" id="ep-ab" aria-labelledby="e-ab" hidden>
      <div class="block__head"><h2>Which sensors carry the signal</h2><p>Same model and folds, feature groups removed.</p></div>
      ${compareList(d.ablation.map((a) => ({ name: `${NAMES[a.group] || a.group}, ${a.n_features} features`, value: a.macro_f1, kind: a.group === 'fusion' ? 'model' : 'check' })))}
    </div>
    <div role="tabpanel" id="ep-win" aria-labelledby="e-win" hidden>
      <div class="block__head"><h2>Window length, ${esc(sel.model)}</h2><p>Longer windows see more of the drive per decision.</p></div>
      <div class="chart">${lineChart({ x: d.window_effect.map((w) => w.window_s), series: [{ y: d.window_effect.map((w) => w.macro_f1), cls: 's-1' }], marks: d.window_effect.map((w) => ({ x: w.window_s, y: w.macro_f1, cls: w.window_s === sel.window_s ? 'f-found' : 'f-trace', title: `${w.window_s} s: ${fx(w.macro_f1, 3)}` })), h: 220, xFmt: (v) => `${v} s`, yTitle: 'test macro-F1', label: 'Macro-F1 by window length' })}</div>
    </div>
    <div role="tabpanel" id="ep-imp" aria-labelledby="e-imp" hidden>
      <div class="block__head"><h2>Permutation importance</h2><p>Drop in score when a feature is shuffled: associations the model uses, not causes.</p></div>
      ${d.importance ? compareList(d.importance.map((r) => ({ name: r.description, value: r.mean, kind: 'check' })), Math.max(...d.importance.map((r) => r.mean)), 3) : '<p class="muted">Not computed.</p>'}
    </div>
    <div role="tabpanel" id="ep-all" aria-labelledby="e-all" hidden>
      <div class="table-wrap" tabindex="0"><table class="ledger"><thead><tr><th>Model</th><th class="num">Validation F1</th><th class="num">Test macro-F1</th><th class="num">Accuracy</th><th class="num">Balanced</th><th class="num">ROC-AUC</th><th class="num">Precision, aggr.</th><th class="num">Recall, aggr.</th><th class="num">Worst driver F1</th></tr></thead>
      <tbody>${models.map((m) => `<tr${m.model === sel.model ? ' class="is-live"' : ''}><td>${esc(m.model)}</td>${['val_macro_f1', 'test_macro_f1', 'accuracy', 'balanced_accuracy', 'roc_auc', 'precision_aggressive', 'recall_aggressive', 'driver_min'].map((k) => `<td class="num">${fx(m[k], 3)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>
      <details class="more"><summary>Model card</summary><pre>${esc(JSON.stringify(d.model_card, null, 2))}</pre></details>
    </div>
  </section>

  ${ev ? `<section class="block" aria-labelledby="events">
    <div class="block__head"><h2 id="events">Separate experiment: driving-event classification</h2><p>Zenodo Driving Events Dataset, 7 classes, nested leave-one-trip-out. Not the deployed model.</p></div>
    <div class="panels panels--5">
      ${stat('Macro-F1, 7 classes', `<span class="num">${fx(ev.macro_f1, 3)}</span>`, '169 events')}
      ${stat('Balanced accuracy', `<span class="num">${fx(ev.balanced_accuracy, 3)}</span>`)}
      ${stat('Shuffled-label null, max', `<span class="num">${fx(ev.null_max, 3)}</span>`, `p = ${fx(ev.p_value, 3)}`)}
      ${stat('Majority class', `<span class="num">${fx(ev.majority, 3)}</span>`)}
      ${stat('Transfer to Ferreira', `<span class="num">${fx(ev.ferreira_transfer, 3)}</span>`, 'same classes, not compatible', 'is-out')}
    </div>
    <div class="notes">
      <p class="note">One driver, one car, one phone, three trips: this measures generalisation to <b>a new trip of the same driver</b>, not to new drivers.</p>
      <p class="note">Each event is classified from its <b>annotated interval</b>; finding events is not evaluated here.</p>
      ${isNum(ev.trip_mixed) ? `<p class="note note--out">Trip-mixed folds report ${fx(ev.trip_mixed)}; every number above keeps trips apart.</p>` : ''}
    </div>
    <details class="more" style="margin-top: var(--space-lg)"><summary>Per-class results</summary>
      <div class="table-wrap" tabindex="0"><table class="ledger"><thead><tr><th>Class</th>${Object.keys(ev.per_class[0] || {}).filter((k) => k !== 'cls').map((k) => `<th class="num">${esc(k.replace(/_/g, ' '))}</th>`).join('')}</tr></thead>
      <tbody>${ev.per_class.map((r) => `<tr><td>${esc(r.cls)}</td>${Object.entries(r).filter(([k]) => k !== 'cls').map(([, v]) => `<td class="num">${isNum(v) ? fx(v, 3) : esc(v)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>
    </details>
  </section>` : ''}`;
  tabs(view);
  $('#cm-model').addEventListener('change', (e) => { $('#cm').innerHTML = confusion(d.models.find((m) => m.model === e.target.value)); });
  void unit;
}

async function load() {
  try { render(await getJSON('/api/evaluation')); } catch (e) { errorState(view, 'The results did not load', e.message, load); }
}
load();
