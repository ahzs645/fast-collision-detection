// Give every internal module/asset reference the same release token. GitHub
// Pages caches modules independently; mixed shader/host releases are invalid.
// Run once before publishing: node test/stamp-assets.mjs 2.0.0-a
import { readdir, readFile, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { dirname, join, extname, resolve } from 'node:path';
const self = fileURLToPath(import.meta.url), root = resolve(dirname(self), '..');
const version = process.argv[2];
if (!version || !/^[A-Za-z0-9._-]+$/.test(version)) throw new Error('Provide a simple release token, e.g. 2.0.0-a');
let changed = 0;
async function walk(directory) {
  for (const entry of await readdir(directory, { withFileTypes: true })) {
    const path = join(directory, entry.name);
    if (entry.isDirectory()) {
      if (!['node_modules', 'test-output', 'results'].includes(entry.name)) await walk(path);
    } else if (path !== self && ['.js', '.mjs', '.html', '.css'].includes(extname(path))) {
      const before = await readFile(path, 'utf8');
      const after = before.replace(/(['"`])(\.{1,2}\/[^'"`\s]+?\.(?:m?js|css|wgsl))(?:\?v=[A-Za-z0-9._-]+)?\1/g,
        (_, quote, asset) => `${quote}${asset}?v=${version}${quote}`);
      if (after !== before) { await writeFile(path, after); changed++; }
    }
  }
}
await walk(root);
console.log(`Stamped ${changed} files for release ${version}`);
