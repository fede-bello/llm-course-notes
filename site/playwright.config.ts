import { defineConfig, devices } from '@playwright/test';

const CI = Boolean(process.env.CI);
/** Set BASE_URL to test a deployed site; otherwise the built site is served with `astro preview`. */
const BASE_URL = process.env.BASE_URL;
const PORT = 4417;
// Local runs use the installed Chrome; CI installs Playwright's Chromium.
const channel = CI ? undefined : 'chrome';

export default defineConfig({
  testDir: 'tests/e2e',
  fullyParallel: true,
  forbidOnly: CI,
  retries: CI ? 1 : 0,
  reporter: CI ? [['github'], ['list']] : 'list',
  use: {
    baseURL: BASE_URL ?? `http://127.0.0.1:${PORT}`,
    trace: 'retain-on-failure',
  },
  projects: [
    { name: 'desktop', use: { ...devices['Desktop Chrome'], channel } },
    { name: 'mobile', use: { ...devices['Pixel 7'], channel } },
  ],
  webServer: BASE_URL
    ? undefined
    : {
        command: `npm run preview -- --ignore-lock --host 127.0.0.1 --port ${PORT}`,
        url: `http://127.0.0.1:${PORT}/`,
        reuseExistingServer: !CI,
        timeout: 60_000,
      },
});
