import { test, expect } from "@playwright/test";
import Ajv from "ajv";
import schema from "../src/lib/lab.schema.json";
import type { LabEvent } from "../src/lib/lab-protocol";
import savedRun from "../../docs/results/behaviour-lab-v1/interview-edith-anxiety-internal.json";

test("lab runs, forks, compares and stops with saved evidence", async ({
  page,
}, info) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto("/lab");
  await expect(page.getByRole("status")).toHaveText("Connected");
  await expect(page.getByText("Software test mode:")).toBeVisible();
  await page.getByLabel("Supported target profile").selectOption("detail-high");
  await page
    .getByRole("button", { name: "Run interview", exact: true })
    .focus();
  await page.keyboard.press("Enter");
  await expect(
    page.getByRole("button", { name: "Stop interview" }),
  ).toBeVisible();
  await expect(page.getByRole("article")).toHaveCount(1, { timeout: 30000 });
  await expect(
    page.getByRole("button", { name: "Run interview", exact: true }),
  ).toBeVisible({ timeout: 30000 });
  await expect(
    page.getByRole("article").getByText("Turn 4 · interviewer"),
  ).toBeVisible();
  await page
    .getByRole("button", { name: "Fork after turn 1", exact: true })
    .click();
  await expect(page.getByLabel("Supported target profile")).toBeFocused();
  await page
    .getByLabel("Supported target profile")
    .selectOption("cooperation-low");
  await page
    .getByRole("button", { name: "Run interview", exact: true })
    .click();
  await expect(
    page.getByRole("button", { name: "Run interview", exact: true }),
  ).toBeVisible({ timeout: 30000 });
  await expect(page.getByRole("article")).toHaveCount(2);
  await expect(
    page.getByText("1 shared completed turns.", { exact: false }),
  ).toBeVisible();
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.screenshot({
    path: info.outputPath("lab-desktop.png"),
    fullPage: true,
  });
  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.setViewportSize({ width: 375, height: 812 });
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBe(true);
  await page.screenshot({
    path: info.outputPath("lab-phone.png"),
    fullPage: true,
  });
  await page
    .getByRole("button", { name: "Start from beginning instead" })
    .click();
  await page
    .getByRole("button", { name: "Run interview", exact: true })
    .click();
  await page
    .getByRole("button", { name: "Stop interview", exact: true })
    .click();
  await expect(
    page.getByRole("button", { name: "Run interview", exact: true }),
  ).toBeVisible({ timeout: 30000 });
  await expect(page.getByRole("article").first()).toContainText("stopped");
  expect(errors).toEqual([]);
});

// Display fixture only: no generation, provider call or persisted cost changes.
test("lab saved cost is not labelled a conservative budget charge", async ({
  page,
}) => {
  const valid = new Ajv({ strict: false }).compile<LabEvent>(schema);
  await page.routeWebSocket("**/lab", (socket) => {
    const server = socket.connectToServer();
    server.onMessage((message) => {
      const event: unknown = JSON.parse(message.toString());
      if (valid(event) && event.type === "catalog") {
        socket.send(
          JSON.stringify({
            ...event,
            runs: [
              {
                ...savedRun,
                id: "cost-fixture",
                cost: 0.002,
                usage_cost: 0.001,
              },
            ],
          }),
        );
      } else {
        socket.send(message);
      }
    });
  });
  await page.goto("/lab");
  await expect(page.getByRole("status")).toHaveText("Connected");
  await page.getByLabel("Inspect saved run").selectOption("cost-fixture");
  await expect(
    page.getByText(
      "Recorded token-priced cost: $0.00200; recalculated usage cost above.",
    ),
  ).toBeVisible();
  await expect(
    page.getByText("Conservative budget charge:", { exact: false }),
  ).toHaveCount(0);
});
