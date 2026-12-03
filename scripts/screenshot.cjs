const path = require('path');
const fs = require('fs');
const { chromium } = require('playwright');

const BASE = process.env.DEMO_BASE_URL || 'http://127.0.0.1:8000';
const OUT = path.join(__dirname, '..', 'data', 'eval', 'shots');

(async () => {
  fs.mkdirSync(OUT, { recursive: true });
  const browser = await chromium.launch({
    headless: true,
    args: ['--force-device-scale-factor=2']
  });
  const errors = [];
  const ctx = await browser.newContext({ viewport: { width: 1440, height: 960 }, deviceScaleFactor: 2 });
  const page = await ctx.newPage();
  page.on('console', m => { if (m.type() === 'error') errors.push('[console] ' + m.text()); });
  page.on('pageerror', e => errors.push('[pageerror] ' + e.message));
  page.on('requestfailed', r => errors.push('[reqfail] ' + r.url() + ' ' + (r.failure() || {}).errorText));

  // ── 看板 ──
  await page.goto(BASE + '/dashboard.html', { waitUntil: 'networkidle' });
  await page.waitForSelector('#kpis .cell', { timeout: 15000 });
  await page.waitForTimeout(800);
  await page.screenshot({ path: OUT + '/01-dashboard.png', fullPage: true });

  // ── 下钻抽屉 ──
  const row = await page.$('#detTable tbody tr');
  if (row) {
    await row.click();
    await page.waitForSelector('#drawer.show', { timeout: 10000 });
    await page.waitForTimeout(1500);   // 等证据图
    await page.screenshot({ path: OUT + '/02-trace-drawer.png', fullPage: false });
    await page.keyboard.press('Escape');
  }

  // ── 工作台 ──
  await page.goto(BASE + '/workbench.html', { waitUntil: 'networkidle' });
  await page.waitForTimeout(2500);
  await page.screenshot({ path: OUT + '/03-workbench.png', fullPage: false });

  // 若有疑似件：选第一件并等图
  const item = await page.$('.qitem');
  if (item) {
    await item.click();
    await page.waitForTimeout(2000);
    await page.screenshot({ path: OUT + '/04-workbench-selected.png', fullPage: false });
  }

  // ── 模型版本接口 & 判定接口直接验证 ──
  const health = await page.evaluate(() => fetch('/v1/health').then(r => r.json()));
  console.log('HEALTH:', JSON.stringify(health));
  console.log('CONSOLE_ERRORS:', errors.length);
  errors.slice(0, 12).forEach(e => console.log('  ', e));
  await browser.close();
})();
