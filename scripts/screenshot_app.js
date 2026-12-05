// Screenshots of every dashboard page (reports/figures/app/), and a check that no page shows
// an exception. Start the app first:
//   streamlit run app/dashboard.py --server.headless true --server.port 8599
// then:  node scripts/screenshot_app.js [uah|demo] [--mobile]
// "uah" (default) analyses a held-out UAH-DriveSet trip (needs the licensed local copy).
// --mobile also captures a phone-sized view of each page (reports/figures/app/mobile/).
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');
const out = path.join(__dirname, '..', 'reports', 'figures', 'app') + path.sep;
const source = process.argv[2] && !process.argv[2].startsWith('--') ? process.argv[2] : 'uah';
const mobile = process.argv.includes('--mobile');
const PAGES = [['Overview', '1_overview'], ['Upload Trip', '2_upload'], ['Trip Replay', '3_replay'], ['Risk Timeline', '4_risk'],
               ['Sensor Lab', '5_sensor_lab'], ['Model Performance', '6_performance'], ['Dataset Explorer', '7_dataset'],
               ['About', '8_about']];

async function run(viewport, dir, scale) {
  fs.mkdirSync(dir, { recursive: true });
  const b = await chromium.launch();
  const p = await b.newPage({ viewport, deviceScaleFactor: scale });
  const errs = [];
  p.on('pageerror', e => errs.push(e.message));
  await p.goto('http://localhost:8599', { waitUntil: 'networkidle', timeout: 180000 });
  const settle = async (ms = 120000) => {
    await p.waitForTimeout(1500);
    await p.waitForFunction(() => !document.querySelector('[data-testid="stStatusWidget"]'), null, { timeout: ms }).catch(() => {});
    await p.waitForTimeout(3000);
  };
  const check = async (name) => {
    const n = await p.locator('[data-testid="stException"]').count();
    if (n) errs.push(`${name}: ${n} exception(s) shown`);
  };
  const nav = async (name) => {
    const side = p.locator('[data-testid="stSidebar"]');
    if (!(await side.isVisible())) await p.locator('[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"] button').first().click();
    // dispatch the click: Playwright can judge the restyled radio label to be outside the viewport
    const item = side.locator('label').filter({ hasText: name }).first();
    await item.waitFor({ timeout: 180000 });          // a freshly started server can take a while to render
    await item.dispatchEvent('click');
    if (viewport.width < 700) await p.keyboard.press('Escape').catch(() => {});
    await settle();
  };
  await settle();
  // analyse a trip first so trip pages have content
  await nav('Upload Trip');
  if (source === 'uah') {
    await p.locator('[data-testid="stMain"] label').filter({ hasText: 'UAH-DriveSet trip' }).first().click(); await settle();
    await p.getByRole('button', { name: 'Analyse UAH trip' }).click();
  } else {
    await p.getByRole('button', { name: 'Analyse demo trip' }).click();
  }
  await settle(300000);
  for (const [n, f] of PAGES) {
    await nav(n);
    // Streamlit scrolls inside its own container: grow the viewport to the content height for a full capture
    const h = await p.evaluate(() => { const m = document.querySelector('[data-testid="stMain"]'); return m ? m.scrollHeight : 1000; });
    await p.setViewportSize({ width: viewport.width, height: Math.min(Math.max(h, viewport.height), 9000) });
    await p.waitForTimeout(2500);
    await p.screenshot({ path: dir + f + '.png' });
    await p.setViewportSize(viewport);
    await check(n);
  }
  await b.close();
  return errs;
}

(async () => {
  let errs = await run({ width: 1440, height: 1000 }, out, 2);
  if (mobile) errs = errs.concat(await run({ width: 390, height: 844 }, out + 'mobile' + path.sep, 2));
  console.log(errs.length ? 'PROBLEMS: ' + JSON.stringify(errs) : 'no page errors or exceptions');
})();
