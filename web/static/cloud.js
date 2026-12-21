// The landing page's point cloud: a real demo trip's vibration spectrogram as a terrain of measured points.
// x = time, depth = frequency, height = vibration energy. A sweep the width of the model's 60 s window passes
// through and lights the points; where the model read the window as aggressive, high points turn lime (found).
// Colours come from the theme tokens (read from CSS), never from this file.
import { getJSON, fx, mmss } from './common.js';

const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

function ramp(n) {
  // n colour steps from --point-lo to --point-hi, mixed by the browser and read back
  const probe = document.createElement('span');
  probe.style.display = 'none';
  document.body.append(probe);
  const out = [];
  for (let k = 0; k < n; k++) {
    probe.style.color = `color-mix(in oklab, var(--point-hi) ${Math.round((100 * k) / (n - 1))}%, var(--point-lo))`;
    out.push(getComputedStyle(probe).color);
  }
  probe.remove();
  return out;
}

export async function mountCloud(stage) {
  const canvas = stage.querySelector('canvas');
  const ctx = canvas.getContext('2d');
  const calloutA = stage.querySelector('[data-callout="peak"]');
  const calloutB = stage.querySelector('[data-callout="found"]');
  let data;
  try { data = await getJSON('/api/hero-cloud'); } catch { stage.querySelector('.hero__cap').textContent = 'The trip could not be loaded.'; return; }

  const pts = data.points; // [t, f, e, p]
  const N = pts.length;
  const STEPS = 18;
  const colours = ramp(STEPS);
  const lime = css('--color-accent');
  const white = css('--color-ink');
  const winW = data.windows.length ? data.windows[0].t_end - data.windows[0].t_start : 0.3;

  // anchors for the two callouts: the loudest point overall, and the loudest point the model found
  let peak = 0, found = -1;
  for (let i = 0; i < N; i++) {
    if (pts[i][3] < 0.5 && (pts[peak][3] >= 0.5 || pts[i][2] > pts[peak][2])) peak = i;
    if (pts[i][3] >= 0.5 && (found < 0 || pts[i][2] > pts[found][2])) found = i;
  }
  if (calloutA) calloutA.querySelector('.num').innerHTML = `${fx(pts[peak][1] * data.max_hz, 1)}<span class="u">\u2009Hz</span>`;
  if (calloutA) calloutA.querySelector('.what').textContent = `strongest vibration in a calm window, ${mmss(pts[peak][0] * data.duration_s)}`;
  if (calloutB && found >= 0) {
    calloutB.querySelector('.num').innerHTML = `P\u2009${fx(pts[found][3])}`;
    calloutB.querySelector('.what').textContent = 'window read as aggressive';
  } else if (calloutB) calloutB.remove();

  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  let w = 0, h = 0, dpr = 1;
  const resize = () => {
    dpr = Math.min(2, window.devicePixelRatio || 1);
    w = stage.clientWidth; h = stage.clientHeight;
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
  };
  resize();
  new ResizeObserver(resize).observe(stage);

  let tiltX = 0, tiltY = 0;
  stage.addEventListener('pointermove', (e) => {
    const r = stage.getBoundingClientRect();
    tiltX = ((e.clientX - r.left) / r.width - 0.5) * 0.12;
    tiltY = ((e.clientY - r.top) / r.height - 0.5) * 0.08;
  });
  stage.addEventListener('pointerleave', () => { tiltX = 0; tiltY = 0; });

  const buckets = Array.from({ length: STEPS }, () => []);
  const lit = [], foundPts = [];
  const ease = (x) => (x < 0.5 ? 4 * x * x * x : 1 - (-2 * x + 2) ** 3 / 2);

  function frame(ms) {
    const t = ms / 1000;
    const yaw = -0.55 + Math.sin((t / 120) * Math.PI * 2) * 0.35 + tiltX; // a slow turn
    const pitch = 0.62 + tiltY;
    const period = 7.5, ph = (t % period) / period;
    const sweep = reduce ? 0.42 : -winW + ease(ph) * (1 + 2 * winW);
    const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
    const S = Math.min(w * 0.98, h * 1.45), ox = w * 0.5, oy = h * 0.6;
    for (const b of buckets) b.length = 0;
    lit.length = 0; foundPts.length = 0;
    let ax = 0, ay = 0, bx = 0, by = 0;
    for (let i = 0; i < N; i++) {
      const p = pts[i];
      const X = (p[0] - 0.5) * 1.6, Z = (p[1] - 0.5) * 0.9, Y = p[2] * 0.42;
      const x1 = X * cy - Z * sy, z1 = X * sy + Z * cy;
      const y2 = Y * cp - z1 * sp, z2 = Y * sp + z1 * cp;
      const persp = 1 / (1.9 - z2 * 0.55);
      const sx = ox + x1 * S * persp, syy = oy - y2 * S * persp;
      const size = Math.max(0.7, 1.9 * persp);
      const fade = Math.min(1, Math.max(0, 1.25 - Math.abs(x1) * 0.9));
      if (i === peak) { ax = sx; ay = syy; }
      if (i === found) { bx = sx; by = syy; }
      if (fade <= 0.02) continue;
      const inSweep = p[0] >= sweep && p[0] <= sweep + winW;
      if (p[3] >= 0.5 && p[2] > 0.62 && p[0] <= sweep + winW) foundPts.push(sx, syy, size, fade);
      else if (inSweep && p[2] > 0.25) lit.push(sx, syy, size, fade);
      else buckets[Math.min(STEPS - 1, Math.floor(p[2] * STEPS))].push(sx, syy, size, fade);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const draw = (arr, colour, boost = 1) => {
      ctx.fillStyle = colour;
      for (let k = 0; k < arr.length; k += 4) {
        ctx.globalAlpha = Math.min(1, arr[k + 3] * boost);
        const s = arr[k + 2];
        ctx.fillRect(arr[k] - s / 2, arr[k + 1] - s / 2, s, s);
      }
    };
    buckets.forEach((b, k) => draw(b, colours[k], 0.5 + (0.5 * k) / STEPS));
    draw(lit, white);
    draw(foundPts, lime);
    ctx.globalAlpha = 1;
    const place = (el, x, y) => { if (el) el.style.transform = `translate(${Math.round(x + 34)}px, ${Math.round(y - 22)}px)`; };
    place(calloutA, ax, ay);
    place(calloutB, bx, by);
  }

  if (reduce) { frame(0); return; }
  let raf = 0, on = false;
  const loop = (ms) => { frame(ms); raf = requestAnimationFrame(loop); };
  new IntersectionObserver(([e]) => {
    if (e.isIntersecting && !on) { on = true; raf = requestAnimationFrame(loop); }
    else if (!e.isIntersecting && on) { on = false; cancelAnimationFrame(raf); }
  }).observe(stage);
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) { cancelAnimationFrame(raf); on = false; } else if (!on) { on = true; raf = requestAnimationFrame(loop); }
  });
}
