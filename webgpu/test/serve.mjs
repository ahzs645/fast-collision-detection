import { createServer } from 'node:http';
import { readFile, stat } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { resolve, extname, sep } from 'node:path';

export async function serve({ port = 8080, host = '127.0.0.1' } = {}) {
  const root = fileURLToPath(new URL('../', import.meta.url));
  const types = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.mjs': 'text/javascript; charset=utf-8', '.css': 'text/css; charset=utf-8', '.wgsl': 'text/plain; charset=utf-8', '.json': 'application/json' };
  const server = createServer(async (request, response) => {
    try {
      const pathname = decodeURIComponent(new URL(request.url, 'http://localhost').pathname);
      let path = resolve(root, `.${pathname}`);
      if (path !== resolve(root) && !path.startsWith(resolve(root) + sep)) throw new Error('Path outside web root');
      if ((await stat(path)).isDirectory()) path = resolve(path, 'index.html');
      const bytes = await readFile(path);
      response.writeHead(200, { 'Content-Type': types[extname(path)] || 'application/octet-stream', 'Cache-Control': 'no-store' });
      response.end(bytes);
    } catch {
      response.writeHead(404, { 'Content-Type': 'text/plain' }); response.end('Not found');
    }
  });
  await new Promise((done, reject) => { server.once('error', reject); server.listen(port, host, done); });
  return { server, url: `http://${host}:${server.address().port}/`, close: () => new Promise(done => server.close(done)) };
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const service = await serve({ port: Number(process.env.PORT || 8080) });
  console.log(`FastCollision WebGPU: ${service.url}`);
}
