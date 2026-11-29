import { describe, expect, it } from "vitest";
import { decodeEvent } from "./events";

describe("engine event boundary", () => {
  it("accepts actual token events", () => {
    expect(
      decodeEvent(
        JSON.stringify({
          type: "token",
          run_id: null,
          text: "Hello",
          index: 1,
          position: 42,
          reply_id: "turn1",
        }),
      ),
    ).toEqual({
      type: "token",
      run_id: null,
      text: "Hello",
      index: 1,
      position: 42,
      reply_id: "turn1",
    });
  });
  it.each([
    { type: "token", text: 1, index: 1 },
    { type: "token", text: "Hello" },
    { text: "Hello", index: 1 },
    { type: "invented", value: 42 },
    { type: "stats", tokens_per_second: "fast" },
    { type: "done", text: "x", secret: "unexpected" },
  ])("rejects invalid or invented events %j", (value) => {
    expect(() => decodeEvent(JSON.stringify(value))).toThrow("invalid event");
  });
});
