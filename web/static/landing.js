import { $, getJSON, fx, isNum, mmss, compareList, errorState, esc } from './common.js';
import { mountCloud } from './cloud.js';

mountCloud($('#cloud'));

// the section cut: one trip's horizontal acceleration as a profile of points, windows bracketed beneath
function cut(demo) {
  const sig = demo.signal, wins = demo.windows;
  const W = 1200, H = 320, m = { l: 8, r: 8, t: 12, b: 92 };
  const t0 = sig[0].t, t1 = sig[sig.length - 1].t;
  const vals = sig.map((r) => r.a_h).filter(isNum).sort((a, b) => a - b);
  const vmax = (vals[Math.floor(vals.length * 0.985)] || 1) * 1.25;
  const X = (t) => m.l + ((t - t0) / (t1 - t0)) * (W - m.l - m.r);
  const Y = (v) => H - m.b - (v / vmax) * (H - m.t - m.b);
  const pWin = (t) => {
    const cover = wins.filter((w) => t >= w.t_start && t < w.t_end);
    return cover.length ? cover.reduce((a, w) => a + w.prob_aggressive, 0) / cover.length : null;
  };
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Horizontal acceleration of the demo trip with its 60 second windows">`;
  sig.forEach((r) => {
    if (!isNum(r.a_h)) return;
    const p = pWin(r.t);
    const cls = p === null ? 'f-gap' : p >= 0.5 && r.a_h > vmax * 0.35 ? 'f-found' : 'f-trace';
    s += `<circle class="${cls}" cx="${X(r.t).toFixed(1)}" cy="${Y(Math.min(r.a_h, vmax)).toFixed(1)}" r="1.8"/>`;
  });
  s += `<line class="axis" x1="${m.l}" x2="${W - m.r}" y1="${H - m.b}" y2="${H - m.b}"/>`;
  wins.forEach((w, i) => {
    const y = H - m.b + 16 + (i % 2) * 30, x0 = X(w.t_start), x1 = X(Math.min(w.t_end, t1));
    const cls = w.prob_aggressive >= 0.5 ? 'f-found' : 'f-normal';
    s += `<rect class="${cls}" x="${x0}" y="${y}" width="${Math.max(2, x1 - x0 - 3)}" height="3"/>`;
    if (w.in_training_range === false) s += `<rect class="f-out" x="${x0}" y="${y + 5}" width="${Math.max(2, x1 - x0 - 3)}" height="1.5"/>`;
    s += `<text x="${x0}" y="${y + 20}">${mmss(w.t_start)}  P ${fx(w.prob_aggressive)}</text>`;
  });
  return s + '</svg>';
}

async function load() {
  try {
    const d = await getJSON('/api/landing');
    const h = d.headline;
    $('[data-f="macro_f1"]').textContent = fx(h.macro_f1, 3);
    $('[data-f="tolerance"]').textContent = `per driver ${fx(h.driver_min)} to ${fx(h.driver_max)}, ${h.n_drivers} drivers, nested leave-one-driver-out; ${h.trips_correct} of ${h.trips_total} trips right`;
    $('#compare').innerHTML = compareList(d.comparison.map((r) => ({ name: r.name, value: r.macro_f1, kind: r.kind })));
    $('#cut').innerHTML = `<div class="chart">${cut(d.demo)}</div>`;
    const sm = d.demo.summary;
    $('#cut-sub').innerHTML = `${esc(d.demo.name.split(' (')[0])}: ${sm.n_windows} windows of 60 s with 50 % overlap. Mean probability ${fx(sm.mean_prob_aggressive)}, so the trip reads <b>${esc(sm.overall_prediction.toLowerCase())}</b>.`;
    $('[data-disclaimer]').textContent = d.disclaimer;
  } catch (e) {
    errorState($('#compare'), 'The figures did not load', `${e.message} Reload the page to try again.`, load);
    $('#cut').innerHTML = '';
  }
}
load();
