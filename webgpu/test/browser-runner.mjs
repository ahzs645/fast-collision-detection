// Optional CI runner. Install the pinned browser harness first:
// npm install --no-save playwright@1.62.1
// npx playwright install chromium
import { mkdir, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { serve } from './serve.mjs?v=2.0.0-b';

let chromium;
try { ({ chromium } = await import('playwright')); }
catch { throw new Error('Install the browser harness: npm install --no-save playwright@1.62.1 && npx playwright install chromium'); }
const output = fileURLToPath(new URL('../test-output/', import.meta.url));
await mkdir(output, { recursive: true });
const service = await serve({ port: 0 });
let browser;
try {
  browser = await chromium.launch({ headless: true, args: [
    '--enable-unsafe-webgpu', '--use-angle=swiftshader', '--enable-features=Vulkan', '--use-vulkan=swiftshader',
  ] });
  async function runPage(name, path, jsonSelector, statusSelector, timeout = 240_000) {
    const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    let result;
    try {
      await page.goto(`${service.url}${path}`);
      await page.locator(`${statusSelector}[data-state="passed"], ${statusSelector}[data-state="failed"]`).waitFor({ timeout });
      result = JSON.parse(await page.locator(jsonSelector).textContent());
      result.environment = 'Headless Chromium CI; software adapter when SwiftShader is selected. Not a hardware performance benchmark.';
      result.pageErrors = errors;
    } catch (error) { result = { passed: false, error: error.message, pageErrors: errors }; }
    await writeFile(`${output}/${name}.json`, JSON.stringify(result, null, 2) + '\n');
    await page.screenshot({ path: `${output}/${name}.png`, fullPage: false });
    console.log(JSON.stringify({ suite: name, passed: result.passed, summary: result.summary, error: result.error, adapter: result.adapter, pageErrors: errors }, null, 2));
    if (!result.passed || errors.length) process.exitCode = 1;
    await page.close();
  }
  await runPage('validation', 'test/?autorun=1', '#validation-json', '#status');
  await runPage('dynamic-quick', 'benchmark/?autorun=1', '#benchmark-json', '#status', 480_000);
  await runPage('simulation', 'simulation/?autorun=1', '#validation-json', '#validation-status', 240_000);
} finally {
  await browser?.close();
  await service.close();
}
