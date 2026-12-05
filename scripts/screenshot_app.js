// Screenshots of every dashboard page (reports/figures/app/), and a check that no page shows
// an exception. Start the app first:
//   streamlit run app/dashboard.py --server.headless true --server.port 8599
// then:  node scripts/screenshot_app.js [uah|demo]
// "uah" (default) analyses a held-out UAH-DriveSet trip (needs the licensed local copy).
const { chromium } = require('playwright');
const path = require('path');
const out = path.join(__dirname, '..', 'reports', 'figures', 'app') + path.sep;
const source = process.argv[2] || 'uah';
(async () => {
  const b = await chromium.launch();
  const p = await b.newPage({ viewport: { width: 1440, height: 1000 }, deviceScaleFactor: 2 });
  const errs = [];
  p.on('pageerror', e => errs.push(e.message));
  await p.goto('http://localhost:8599', { waitUntil: 'networkidle' });
  const settle = async (ms = 120000) => {
    await p.waitForTimeout(1500);
    await p.waitForFunction(() => !document.querySelector('[data-testid="stStatusWidget"]'), null, { timeout: ms }).catch(() => {});
    await p.waitForTimeout(2500);
  };
  const check = async (name) => {
    const n = await p.locator('[data-testid="stException"]').count();
    if (n) errs.push(`${name}: ${n} exception(s) shown`);
  };
  await settle();
  await p.screenshot({ path: out + '1_home.png' }); await check('Home');
  const nav = async (name) => { await p.locator('[data-testid="stSidebar"] label').filter({ hasText: name }).first().click(); await settle(); };
  await nav('Dataset Explorer'); await p.screenshot({ path: out + '2_dataset.png' }); await check('Dataset');
  await nav('Upload Trip');
  if (source === 'uah') {
    await p.locator('label').filter({ hasText: 'UAH-DriveSet trip' }).first().click(); await settle();
    await p.getByRole('button', { name: 'Analyse UAH trip' }).click();
  } else {
    await p.getByRole('button', { name: 'Analyse demo trip' }).click();
  }
  await settle(300000);
  await p.screenshot({ path: out + '3_upload.png' }); await check('Upload');
  for (const [n, f] of [['Driving Behaviour', '4_behaviour'], ['Risk Timeline', '5_risk'], ['Sensor Analytics', '6_sensors'],
                        ['Model Performance', '7_performance'], ['About', '8_about']]) {
    await nav(n); await p.screenshot({ path: out + f + '.png', fullPage: n === 'Model Performance' }); await check(n);
  }
  console.log(errs.length ? 'PROBLEMS: ' + JSON.stringify(errs) : 'no page errors or exceptions');
  await b.close();
})();
