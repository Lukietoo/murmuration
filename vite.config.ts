import { mkdir, realpath, writeFile } from 'node:fs/promises';
import type { IncomingMessage, ServerResponse } from 'node:http';
import { dirname, resolve, sep } from 'node:path';
import type { Plugin } from 'vite';
import { defineConfig } from 'vitest/config';
import { checkSavePath, MAX_SAVE_BYTES, SAVE_ROOTS } from './src/modes/savePath.js';

/**
 * Dev-only `POST /__save?path=<project-relative>`: lets ?bench and ?record write their output
 * (results, poster, GIF, fallback video) straight into the repo. Never part of a build.
 */
function devSave(): Plugin {
  return {
    name: 'murmuration:dev-save',
    apply: 'serve',
    configureServer(server) {
      const root = server.config.root;
      server.middlewares.use('/__save', (req, res) => {
        void handleSave(root, req, res);
      });
    },
  };
}

async function handleSave(root: string, req: IncomingMessage, res: ServerResponse): Promise<void> {
  const reply = (status: number, body: Record<string, unknown>): void => {
    res.statusCode = status;
    res.setHeader('Content-Type', 'application/json');
    res.end(JSON.stringify(body));
  };
  if (req.method !== 'POST') return reply(405, { error: 'POST only' });
  // Any page open in the browser can POST to localhost; only the dev page itself may write files.
  if (req.headers.origin !== undefined && !sameOrigin(req.headers.origin, req.headers.host)) {
    return reply(403, { error: 'cross-origin request refused' });
  }
  const rel = checkSavePath(new URL(req.url ?? '', 'http://dev.invalid').searchParams.get('path'));
  if (!rel) return reply(400, { error: `path must be a plain file path under ${SAVE_ROOTS.join(', ')}` });
  if (Number(req.headers['content-length'] ?? 0) > MAX_SAVE_BYTES) return reply(413, { error: 'body too large' });

  try {
    const chunks: Buffer[] = [];
    let bytes = 0;
    for await (const chunk of req as AsyncIterable<Buffer>) {
      bytes += chunk.length;
      if (bytes > MAX_SAVE_BYTES) return reply(413, { error: 'body too large' });
      chunks.push(chunk);
    }
    const file = resolve(root, rel);
    await mkdir(dirname(file), { recursive: true });
    // The path itself is clean; also make sure no symlinked folder leads out of the project.
    const [realRoot, realDir] = await Promise.all([realpath(root), realpath(dirname(file))]);
    if (!realDir.startsWith(realRoot + sep)) return reply(403, { error: 'path leaves the project' });
    await writeFile(file, Buffer.concat(chunks));
    reply(200, { path: rel, bytes });
  } catch (err) {
    reply(500, { error: err instanceof Error ? err.message : String(err) });
  }
}

function sameOrigin(origin: string, host: string | undefined): boolean {
  try {
    return new URL(origin).host === host;
  } catch {
    return false; // e.g. "null" from sandboxed frames
  }
}

export default defineConfig({
  // Relative base so the build works at https://<user>.github.io/murmuration/ or any static host.
  base: './',
  plugins: [devSave()],
  build: {
    target: 'es2022',
  },
  test: {
    include: ['tests/**/*.test.ts'],
    testTimeout: 60_000,
    // Dawn holds native handles; one process keeps a single GPU device for all suites.
    pool: 'forks',
    fileParallelism: false,
  },
});
