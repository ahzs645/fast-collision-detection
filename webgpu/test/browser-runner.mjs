// Optional CI runner. Install the pinned browser harness first:
// npm install --no-save playwright@1.62.1
// npx playwright install chromium
import { mkdir, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { serve } from './serve.mjs';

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
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.goto(`${service.url}test/?autorun=1`);
  await page.locator('#status[data-state="passed"], #status[data-state="failed"]').waitFor({ timeout: 180_000 });
  const result = JSON.parse(await page.locator('#validation-json').textContent());
  result.environment = 'Headless Chromium CI; software adapter when SwiftShader is selected. Not a hardware performance benchmark.';
  result.pageErrors = errors;
  await writeFile(`${output}/validation.json`, JSON.stringify(result, null, 2) + '\n');
  await page.screenshot({ path: `${output}/validation.png`, fullPage: true });
  console.log(JSON.stringify({ passed: result.passed, summary: result.summary, error: result.error, adapter: result.adapter, pageErrors: errors }, null, 2));
  if (!result.passed || errors.length) process.exitCode = 1;
} finally {
  await browser?.close();
  await service.close();
}
