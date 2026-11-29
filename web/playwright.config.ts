import { defineConfig } from "@playwright/test";

const cleanEnv = {
  PATH: process.env.PATH ?? "",
  HOME: process.env.HOME ?? "",
  SYSTEMROOT: process.env.SYSTEMROOT ?? "",
  HF_HUB_OFFLINE: "1",
  TRANSFORMERS_OFFLINE: "1",
  HF_HUB_DISABLE_TELEMETRY: "1",
  STEER_MODEL: "",
  STEER_DEVICE: "cpu",
  STEER_TEST_MODEL: "1",
  NEXT_TELEMETRY_DISABLED: "1",
};

export default defineConfig({
  testDir: "e2e",
  fullyParallel: true,
  workers: 2,
  use: {
    baseURL: "http://127.0.0.1:3100",
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
  },
  reporter: [["list"], ["html", { open: "never" }]],
  projects: [{ name: "chromium", use: { browserName: "chromium" } }],
  webServer: [
    {
      command: "node scripts/test-server.mjs web",
      url: "http://127.0.0.1:3100",
      env: cleanEnv,
      reuseExistingServer: false,
    },
    {
      command: "node scripts/test-server.mjs engine",
      url: "http://127.0.0.1:8100/health",
      env: cleanEnv,
      reuseExistingServer: false,
      timeout: 60000,
    },
  ],
});
