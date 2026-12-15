export interface Saved {
  path: string;
  bytes: number;
}

/**
 * Write a file into the repo through the dev server's `POST /__save` (vite.config.ts), which only
 * accepts paths under public/media/, docs/ and results/. Production builds have no such endpoint.
 */
export async function saveFile(path: string, body: Blob | string): Promise<Saved> {
  if (!import.meta.env.DEV) throw new Error('saving needs the dev server (npm run dev)');
  const res = await fetch(`/__save?path=${encodeURIComponent(path)}`, { method: 'POST', body });
  if (!res.ok) throw new Error(`saving ${path} failed: ${res.status} ${await res.text()}`);
  return (await res.json()) as Saved;
}
