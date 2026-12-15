import { describe, expect, it } from 'vitest';
import { checkSavePath } from '../../src/modes/savePath';

describe('checkSavePath', () => {
  it('allows plain files under the three output folders', () => {
    expect(checkSavePath('public/media/fallback.mp4')).toBe('public/media/fallback.mp4');
    expect(checkSavePath('docs/demo.gif')).toBe('docs/demo.gif');
    expect(checkSavePath('results/bench.json')).toBe('results/bench.json');
    expect(checkSavePath('results/m1/bench-2026_12.json')).toBe('results/m1/bench-2026_12.json');
  });

  it('normalizes harmless spelling differences', () => {
    expect(checkSavePath('./docs/screenshot.png')).toBe('docs/screenshot.png');
    expect(checkSavePath('docs//demo.gif')).toBe('docs/demo.gif');
    expect(checkSavePath('docs\\demo.gif')).toBe('docs/demo.gif');
    expect(checkSavePath('docs/./demo.gif')).toBe('docs/demo.gif');
  });

  it('rejects traversal outright, even when it would land inside an allowed folder', () => {
    expect(checkSavePath('../etc/passwd')).toBeNull();
    expect(checkSavePath('docs/../src/main.ts')).toBeNull();
    expect(checkSavePath('docs/../docs/demo.gif')).toBeNull();
    expect(checkSavePath('results/..\\..\\secrets')).toBeNull();
    expect(checkSavePath('docs/%2e%2e/x')).toBeNull();
  });

  it('rejects absolute paths', () => {
    expect(checkSavePath('/docs/demo.gif')).toBeNull();
    expect(checkSavePath('//server/share/docs/x')).toBeNull();
    expect(checkSavePath('\\docs\\x')).toBeNull();
    expect(checkSavePath('C:/docs/x')).toBeNull();
    expect(checkSavePath('C:\\docs\\x')).toBeNull();
  });

  it('rejects everything outside public/media/, docs/ and results/', () => {
    expect(checkSavePath('index.html')).toBeNull();
    expect(checkSavePath('src/main.ts')).toBeNull();
    expect(checkSavePath('public/index.html')).toBeNull();
    expect(checkSavePath('public/mediax/a.mp4')).toBeNull();
    expect(checkSavePath('docsx/a.gif')).toBeNull();
    expect(checkSavePath('Docs/a.gif')).toBeNull();
    expect(checkSavePath('node_modules/x/index.js')).toBeNull();
  });

  it('rejects folders themselves, dotfiles and odd characters', () => {
    expect(checkSavePath('docs')).toBeNull();
    expect(checkSavePath('docs/')).toBeNull();
    expect(checkSavePath('public/media')).toBeNull();
    expect(checkSavePath('docs/.env')).toBeNull();
    expect(checkSavePath('results/.git/config')).toBeNull();
    expect(checkSavePath('docs/a b.png')).toBeNull();
    expect(checkSavePath('docs/a\0.png')).toBeNull();
    expect(checkSavePath('docs/a:b')).toBeNull();
  });

  it('rejects missing input', () => {
    expect(checkSavePath(null)).toBeNull();
    expect(checkSavePath(undefined)).toBeNull();
    expect(checkSavePath('')).toBeNull();
  });
});
