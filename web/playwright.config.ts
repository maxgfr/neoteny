import { defineConfig, devices } from "@playwright/test";

// The gates of SPEC §11.3 run against the built page (`npm run build`), served by `vite preview`.
// One worker: the model is large and the gates share nothing but the machine.
export default defineConfig({
  testDir: "tests",
  timeout: 20 * 60_000,
  workers: 1,
  reporter: [["list"], ["json", { outputFile: "test-results/report.json" }]],
  use: {
    baseURL: "http://127.0.0.1:4173/",
    trace: "retain-on-failure",
  },
  webServer: {
    command: "npm run preview",
    url: "http://127.0.0.1:4173/",
    reuseExistingServer: true,
    timeout: 60_000,
  },
  projects: [
    {
      name: "chromium",
      use: {
        ...devices["Desktop Chrome"],
        launchOptions: { args: ["--enable-unsafe-webgpu", "--enable-features=Vulkan,WebGPU", "--use-angle=metal"] },
      },
    },
  ],
});
