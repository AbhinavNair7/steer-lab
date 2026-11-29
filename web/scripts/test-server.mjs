import { spawn } from "node:child_process";

// Playwright merges env with its parent. Start the actual servers with this allowlist.
const env = {
  PATH: process.env.PATH ?? "",
  HOME: process.env.HOME ?? "",
  SYSTEMROOT: process.env.SYSTEMROOT ?? "",
  HF_HUB_OFFLINE: "1",
  TRANSFORMERS_OFFLINE: "1",
  HF_HUB_DISABLE_TELEMETRY: "1",
  STEER_TEST_MODEL: "1",
  STEER_WS_URL: "ws://127.0.0.1:8100/ws",
  NEXT_TELEMETRY_DISABLED: "1",
};
const web = process.argv[2] === "web";
const child = spawn(
  web ? process.execPath : "../api/.venv/bin/python",
  web
    ? [
        "node_modules/next/dist/bin/next",
        "start",
        "--hostname",
        "127.0.0.1",
        "--port",
        "3100",
      ]
    : [
        "-m",
        "uvicorn",
        "steer_lab.ws:app",
        "--host",
        "127.0.0.1",
        "--port",
        "8100",
      ],
  { env, stdio: "inherit" },
);
for (const signal of ["SIGINT", "SIGTERM"])
  process.on(signal, () => child.kill(signal));
child.on("error", (error) => {
  console.error(error.message);
  process.exitCode = 1;
});
child.on("exit", (code) => {
  process.exitCode = code ?? 1;
});
