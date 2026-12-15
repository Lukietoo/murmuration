import { defineConfig } from 'vitest/config';

export default defineConfig({
  // Relative base so the build works at https://<user>.github.io/murmuration/ or any static host.
  base: './',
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
