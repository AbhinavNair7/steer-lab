import { expect, test } from "@playwright/test";
import "./lab.journey";
import { decodeEvent } from "../src/lib/events";

test("real local model streams validated tokens and measured statistics", async ({
  page,
}) => {
  await page.goto("/");
  const events = await page.evaluate(
    () =>
      new Promise<string[]>((resolve, reject) => {
        const socket = new WebSocket("ws://127.0.0.1:8100/ws");
        const messages: string[] = [];
        const timer = setTimeout(() => {
          socket.close();
          reject(new Error("Engine timed out"));
        }, 20000);
        socket.onopen = () => socket.send(JSON.stringify({ type: "start" }));
        socket.onerror = () => {
          clearTimeout(timer);
          reject(new Error("Socket failed"));
        };
        socket.onmessage = (event) => {
          messages.push(event.data);
          const value = JSON.parse(event.data);
          if (value.type === "ready")
            socket.send(
              JSON.stringify({
                type: "say",
                text: "hello how are you",
                limit: 12,
              }),
            );
          if (value.type === "error") {
            clearTimeout(timer);
            socket.close();
            reject(new Error(value.message));
          }
          if (value.type === "done") {
            clearTimeout(timer);
            socket.close();
            resolve(messages);
          }
        };
      }),
  );
  const decoded = events.map(decodeEvent);
  expect(decoded.some((e) => e.type === "token")).toBe(true);
  const stats = decoded.find((e) => e.type === "stats");
  expect(stats?.model).toBe("tiny-random-test-only");
  expect(stats?.tokens_per_second).toBeGreaterThan(0);
  expect(stats?.generated_tokens).toBeLessThanOrEqual(12);
  const metrics = decoded.find((e) => e.type === "reply_metrics");
  expect(metrics?.nll).toBeGreaterThan(0);
  expect(metrics?.nll_units).toBe("nats/token");
  expect(metrics?.repetition).toBeGreaterThanOrEqual(0);
  expect(metrics?.repetition).toBeLessThanOrEqual(1);
  expect(metrics?.nll_increase).toBeNull();
  const done = decoded.find((e) => e.type === "done");
  expect(done?.reply_start).toBeGreaterThan(0);
  expect(done?.reply_tokens).toEqual(metrics?.measured_tokens);
});

// The engine deliberately permits one owning socket, so its journeys run in order.
test.describe.configure({ mode: "serial" });

test("text workbench generates a frozen pair, edits, stops, and explains overflow", async ({
  page,
}, testInfo) => {
  // Hold one real ready acknowledgement to exercise pending-Stop without racing
  // a tiny model that can finish before a browser automation round-trip.
  let holdNextReady = false;
  let releaseReady: (() => void) | undefined;
  await page.routeWebSocket("ws://127.0.0.1:8100/ws", (route) => {
    const server = route.connectToServer();
    server.onMessage((message) => {
      const event = JSON.parse(message.toString());
      if (holdNextReady && event.type === "ready") {
        holdNextReady = false;
        releaseReady = () => route.send(message);
      } else route.send(message);
    });
  });
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.goto("/");
  await expect(
    page.getByRole("button", { name: "Generate", exact: true }),
  ).toBeDisabled();
  await page.getByRole("button", { name: "Connect engine" }).click();
  await expect(
    page.getByRole("status", { name: "", exact: true }).first(),
  ).toHaveText("Connected");
  await page.getByLabel("Your text").fill("hello how are you today");
  await page.getByRole("button", { name: "Generate", exact: true }).click();
  await expect(page.getByRole("button", { name: "Compare on" })).toBeVisible();
  const first = page.getByRole("article", { name: "Anxiety off result" });
  const original = await first.locator(".output-text").innerText();
  await page.getByLabel("Your text").fill("please tell me how you feel");
  await expect(
    page.getByText("Draft changed.", { exact: false }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Compare on" }).click();
  await expect(page.getByRole("article")).toHaveCount(2);
  await expect(
    page.getByRole("button", { name: "Generate", exact: true }),
  ).toBeEnabled();
  await expect(first.locator(".output-text")).toHaveText(original);
  await page
    .getByText("Original input and run settings", { exact: true })
    .click();
  await expect(page.locator(".frozen-input")).toHaveText(
    "hello how are you today",
  );
  await page
    .getByText("Original input and run settings", { exact: true })
    .click();
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.screenshot({
    path: testInfo.outputPath("workbench-desktop.png"),
    fullPage: true,
  });
  await page.setViewportSize({ width: 375, height: 812 });
  await page.emulateMedia({ reducedMotion: "reduce" });
  await expect
    .poll(() =>
      page.evaluate(() => document.documentElement.scrollWidth <= innerWidth),
    )
    .toBe(true);
  await page.screenshot({
    path: testInfo.outputPath("workbench-phone.png"),
    fullPage: true,
  });
  // Operate the new native controls from the keyboard.
  await page.getByRole("radio", { name: "Off", exact: true }).focus();
  await page.keyboard.press("ArrowRight");
  await expect(
    page.getByRole("radio", { name: "Experimental on" }),
  ).toBeChecked();
  await page.keyboard.press("Tab");
  await expect(
    page.getByRole("button", { name: "Generate", exact: true }),
  ).toBeFocused();
  holdNextReady = true;
  await page.keyboard.press("Enter");
  await expect.poll(() => Boolean(releaseReady)).toBe(true);
  await page.getByRole("button", { name: "Stop", exact: true }).click();
  releaseReady!();
  await expect(page.getByRole("article")).toHaveCount(1);
  await expect(
    page.getByText("Stopped · partial", { exact: true }),
  ).toBeVisible();
  await expect(
    page.getByRole("button", { name: "Generate", exact: true }),
  ).toBeEnabled();
  await page.getByLabel("Your text").fill(" ");
  await expect(
    page.getByRole("button", { name: "Generate", exact: true }),
  ).toBeDisabled();
  await page.getByLabel("Your text").fill("x".repeat(2001));
  await expect(page.getByLabel("Your text")).toHaveValue("x".repeat(2001));
  await expect(
    page.getByText("Input is 2001 characters.", { exact: false }),
  ).toBeVisible();
  await expect(
    page.getByRole("button", { name: "Generate", exact: true }),
  ).toBeDisabled();
  await page.getByLabel("Your text").fill("x ".repeat(980));
  await page.getByRole("button", { name: "Generate", exact: true }).click();
  await expect(
    page.getByRole("alert").filter({ hasText: "Invalid reply request" }),
  ).toContainText("shorten the input");
  await expect(
    page.getByRole("button", { name: "Connect engine" }),
  ).toBeVisible();
  await expect(
    page.getByText("Error · partial", { exact: true }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Connect engine" }).click();
  await expect(page.getByRole("status").first()).toHaveText("Connected");
  expect(errors).toEqual([]);
});
