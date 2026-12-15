/**
 * Path guard for the dev-only `POST /__save?path=` endpoint (vite.config.ts). Kept free of Node
 * imports so the same rule is unit-tested and shared with the browser-side caller.
 */

/** Project folders the endpoint may write into. */
export const SAVE_ROOTS = ['public/media/', 'docs/', 'results/'] as const;

export const MAX_SAVE_BYTES = 64 * 1024 * 1024;

// Plain file-name characters only, and no leading dot: rules out "..", dotfiles, "%2e", NUL, ":".
const SEGMENT = /^[A-Za-z0-9_-][A-Za-z0-9._-]*$/;

/**
 * Normalize a project-relative path, or return null if it may not be written. Deliberately strict:
 * traversal is rejected outright rather than resolved, so there is nothing clever to get wrong.
 */
export function checkSavePath(raw: string | null | undefined): string | null {
  if (!raw) return null;
  const segments = raw.replace(/\\/g, '/').split('/');
  if (segments[0] === '') return null; // absolute: "/etc/…" or "//host/…"
  const kept = segments.filter((s) => s !== '' && s !== '.');
  if (kept.length === 0 || !kept.every((s) => SEGMENT.test(s))) return null;
  const path = kept.join('/');
  return SAVE_ROOTS.some((root) => path.startsWith(root) && path.length > root.length) ? path : null;
}
