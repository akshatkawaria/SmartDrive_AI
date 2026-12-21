// SmartDrive AI: shared helpers for every page (fetch, formatting, small SVG charts, tabs).
// Colours never appear here: every mark carries a class that site.css colours from the theme tokens.

export const $ = (s, r = document) => r.querySelector(s);
export const $$ = (s, r = document) => [...r.querySelectorAll(s)];

export const esc = (v) => String(v ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

export async function getJSON(url, opts) {
  const r = await fetch(url, opts);
  let body = null;
  try { body = await r.json(); } catch { /* not JSON */ }
  if (!r.ok) {
    const d = body && body.detail;
    throw new Error(typeof d === 'string' ? d : Array.isArray(d) ? d.map((x) => x.msg).join('; ') : `The server answered ${r.status}.`);
  }
  return body;
}

export const isNum = (v) => typeof v === 'number' && Number.isFinite(v);
export const fx = (v, d = 2) => (isNum(v) ? v.toFixed(d) : 'n/a');
export const pct = (v, d = 0) => (isNum(v) ? `${(100 * v).toFixed(d)}` : 'n/a');
export const mmss = (s) => (isNum(s) ? `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}` : 'n/a');
export const unit = (v, u) => `<span class="num">${v}</span><span class="u">\u2009${esc(u)}</span>`;

// a state for any region that loads data
export function skeleton(el, kind = 'chart', n = 1) {
  el.innerHTML = Array.from({ length: n }, () => `<div class="skeleton skeleton--${kind}" aria-hidden="true"></div>`).join('');
  el.setAttribute('aria-busy', 'true');
}
export function errorState(el, title, text, retry) {
  el.removeAttribute('aria-busy');
  el.innerHTML = `<div class="state state--error panels"><div><h2>${esc(title)}</h2><p>${esc(text)}</p>${retry ? '<p style="margin-top:12px"><button class="btn btn--line btn--sm" type="button" data-retry>Try again</button></p>' : ''}</div></div>`;
  if (retry) el.querySelector('[data-retry]').addEventListener('click', retry);
}
export function emptyState(el, title, html, action) {
  el.removeAttribute('aria-busy');
  el.innerHTML = `<div class="state ticks"><h2>${esc(title)}</h2><p>${html}</p>${action || ''}</div>`;
}

// ------------------------------------------------------------------ charts (SVG strings)
const W = 800;
const scale = (d0, d1, r0, r1) => (v) => r0 + ((v - d0) / ((d1 - d0) || 1)) * (r1 - r0);
function ticks(min, max, n = 5) {
  const span = max - min || 1;
  const step0 = span / n, mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= n) || step0;
  const out = [];
  for (let v = Math.ceil(min / step) * step; v <= max + 1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}
const fmtTick = (v) => (Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(0) : +v.toFixed(2) + '');

/**
 * Line chart. opts: { x: number[], series: [{ y, cls, dash }], h, yDomain, xFmt, yTitle, rules: [{ y, label }],
 * bands: [{ x0, x1, cls }], marks: [{ x, y, cls, title }], label }
 */
export function lineChart(opts) {
  const h = opts.h || 220, m = { l: 44, r: 12, t: 18, b: 26 };
  const xs = opts.x;
  const all = opts.series.flatMap((s) => s.y).filter(isNum);
  let [y0, y1] = opts.yDomain || [Math.min(...all), Math.max(...all)];
  if (!opts.yDomain) { const pad = (y1 - y0) * 0.08 || 1; y0 -= pad; y1 += pad; }
  const x0 = opts.xDomain ? opts.xDomain[0] : xs[0], x1 = opts.xDomain ? opts.xDomain[1] : xs[xs.length - 1];
  const X = scale(x0, x1, m.l, W - m.r), Y = scale(y0, y1, h - m.b, m.t);
  const yt = ticks(y0, y1, 4), xt = ticks(x0, x1, 7);
  let s = `<svg viewBox="0 0 ${W} ${h}" role="img" aria-label="${esc(opts.label || '')}">`;
  (opts.bands || []).forEach((b) => { s += `<rect class="${b.cls || 'f-band'}" x="${X(b.x0)}" y="${m.t}" width="${Math.max(0.5, X(b.x1) - X(b.x0))}" height="${h - m.t - m.b}" opacity="${b.opacity ?? 1}"><title>${esc(b.title || '')}</title></rect>`; });
  s += '<g class="grid">' + yt.map((v) => `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(v)}" y2="${Y(v)}"/>`).join('') + '</g>';
  s += yt.map((v) => `<text x="${m.l - 6}" y="${Y(v) + 4}" text-anchor="end">${fmtTick(v)}</text>`).join('');
  s += xt.map((v) => `<text x="${X(v)}" y="${h - 6}" text-anchor="middle">${opts.xFmt ? opts.xFmt(v) : fmtTick(v)}</text>`).join('');
  if (opts.yTitle) s += `<text class="title" x="${m.l}" y="10">${esc(opts.yTitle)}</text>`;
  (opts.rules || []).forEach((r) => { s += `<line class="thr" x1="${m.l}" x2="${W - m.r}" y1="${Y(r.y)}" y2="${Y(r.y)}"/>${r.label ? `<text x="${W - m.r}" y="${Y(r.y) - 4}" text-anchor="end">${esc(r.label)}</text>` : ''}`; });
  opts.series.forEach((ser) => {
    let d = '', pen = false;
    ser.y.forEach((v, i) => {
      if (!isNum(v) || !isNum(xs[i])) { pen = false; return; }
      d += `${pen ? 'L' : 'M'}${X(xs[i]).toFixed(1)},${Y(Math.max(y0, Math.min(y1, v))).toFixed(1)}`; pen = true;
    });
    s += `<path class="line ${ser.cls || 's-1'}${ser.dash ? ' line--dash' : ''}" d="${d}"/>`;
  });
  (opts.marks || []).forEach((p) => { s += `<circle class="${p.cls || 'f-found'}" cx="${X(p.x)}" cy="${Y(p.y)}" r="${p.r || 4}"><title>${esc(p.title || '')}</title></circle>`; });
  s += `<line class="axis" x1="${m.l}" x2="${W - m.r}" y1="${h - m.b}" y2="${h - m.b}" stroke-width="1"/>`;
  return s + '</svg>';
}

/** Window strip: one bar per window, height = P(aggressive), lime at or above 0.5; out-of-range windows ringed. */
export function windowStrip(wins, opts = {}) {
  const h = opts.h || 160, m = { l: 44, r: 12, t: 14, b: 26 };
  if (!wins.length) return '';
  const t0 = Math.min(...wins.map((w) => w.t_start)), t1 = Math.max(...wins.map((w) => w.t_end));
  const X = scale(t0, t1, m.l, W - m.r), Y = scale(0, 1, h - m.b, m.t);
  const step = wins.length > 1 ? wins[1].t_start - wins[0].t_start : wins[0].t_end - wins[0].t_start;
  let s = `<svg viewBox="0 0 ${W} ${h}" role="img" aria-label="${esc(opts.label || 'Window probabilities')}">`;
  s += '<g class="grid">' + [0, 0.5, 1].map((v) => `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(v)}" y2="${Y(v)}"/>`).join('') + '</g>';
  s += [0, 0.5, 1].map((v) => `<text x="${m.l - 6}" y="${Y(v) + 4}" text-anchor="end">${v}</text>`).join('');
  s += ticks(t0, t1, 7).map((v) => `<text x="${X(v)}" y="${h - 6}" text-anchor="middle">${mmss(v)}</text>`).join('');
  wins.forEach((w, i) => {
    const x = X(w.t_start), bw = Math.max(1.5, X(w.t_start + step) - x - 1.5);
    const found = w.prob_aggressive >= 0.5, out = w.in_training_range === false;
    const cls = `win ${found ? 'f-found' : 'f-normal'}${out ? ' s-out' : ''}${opts.selected === i ? ' is-sel' : ''}`;
    s += `<rect class="${cls}" data-i="${i}" x="${x}" y="${Y(w.prob_aggressive)}" width="${bw}" height="${Math.max(1, Y(0) - Y(w.prob_aggressive))}"${out ? ' stroke-width="1.5"' : ''}><title>${mmss(w.t_start)} to ${mmss(w.t_end)}: P ${fx(w.prob_aggressive)}${out ? ', outside training range' : ''}</title></rect>`;
  });
  s += `<line class="thr" x1="${m.l}" x2="${W - m.r}" y1="${Y(0.5)}" y2="${Y(0.5)}"/>`;
  return s + '</svg>';
}

/** Timeline of contiguous states: Aggressive (lime), Normal, Not analysed (gap). */
export function stateBand(eps, events = [], opts = {}) {
  const h = opts.h || 70, m = { l: 44, r: 12, t: 8, b: 24 };
  if (!eps.length) return '';
  const t0 = Math.min(...eps.map((e) => e.t0)), t1 = Math.max(...eps.map((e) => e.t1));
  const X = scale(t0, t1, m.l, W - m.r);
  const cls = { Aggressive: 'f-found', Normal: 'f-normal', 'Not analysed': 'f-gap' };
  let s = `<svg viewBox="0 0 ${W} ${h}" role="img" aria-label="Behaviour timeline">`;
  eps.forEach((e) => { s += `<rect class="${cls[e.state]}" x="${X(e.t0)}" y="${m.t}" width="${Math.max(0.5, X(e.t1) - X(e.t0))}" height="${h - m.t - m.b - 12}"><title>${esc(e.state)} ${mmss(e.t0)} to ${mmss(e.t1)}</title></rect>`; });
  const evCls = { 'Strong horizontal force': 'f-muted', Turn: 'f-trace', 'Outside training range': 'f-out' };
  events.forEach((e) => { s += `<circle class="${evCls[e.kind] || 'f-muted'}" cx="${X(e.t)}" cy="${h - m.b - 4}" r="2.5"><title>${esc(e.kind)} at ${mmss(e.t)}</title></circle>`; });
  s += ticks(t0, t1, 7).map((v) => `<text x="${X(v)}" y="${h - 6}" text-anchor="middle">${mmss(v)}</text>`).join('');
  return s + '</svg>';
}

/** Ruled comparison list (HTML): rows of { name, value, kind }, domain 0..max. */
export function compareList(rows, max = 1, digits = 3) {
  return `<ul class="compare">${rows.map((r) => `<li class="is-${esc(r.kind || 'baseline')}"><span>${esc(r.name)}</span><span class="bar" aria-hidden="true"><i style="--v:${isNum(r.value) ? Math.max(0, Math.min(1, r.value / max)) : 0}"></i></span><span class="num">${fx(r.value, digits)}</span></li>`).join('')}</ul>`;
}

// ------------------------------------------------------------------ tabs: arrow keys, and every panel shows without script
export function tabs(root) {
  const btns = $$('[role="tab"]', root);
  const select = (b) => {
    btns.forEach((x) => {
      const on = x === b;
      x.setAttribute('aria-selected', on); x.tabIndex = on ? 0 : -1;
      const p = document.getElementById(x.getAttribute('aria-controls'));
      if (p) p.hidden = !on;
    });
    b.dispatchEvent(new CustomEvent('tab-shown', { bubbles: true }));
  };
  btns.forEach((b, i) => {
    b.addEventListener('click', () => select(b));
    b.addEventListener('keydown', (e) => {
      const d = e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0;
      if (!d) return;
      const n = btns[(i + d + btns.length) % btns.length]; n.focus(); select(n);
    });
  });
  if (btns.length) select(btns.find((b) => b.getAttribute('aria-selected') === 'true') || btns[0]);
}

export function markNav() {
  const here = location.pathname.replace(/\/$/, '') || '/';
  $$('.nav__links a').forEach((a) => { if (a.getAttribute('href') === here) a.setAttribute('aria-current', 'page'); });
}
markNav();
