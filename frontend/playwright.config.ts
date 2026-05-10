import { defineConfig } from '@playwright/test'

export default defineConfig({
  testDir: './e2e',
  timeout: 60000,
  retries: 0,
  use: {
    baseURL: 'https://localhost/rag/',
    headless: true,
    actionTimeout: 10000,
    ignoreHTTPSErrors: true,
  },
})
