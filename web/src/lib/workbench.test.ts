import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { Workbench } from "./workbench";
import type { Ready } from "./protocol";

class Socket {
  static OPEN = 1;
  static latest: Socket;
  readyState = 1;
  sent: Record<string, unknown>[] = [];
  onopen = () => {};
  onmessage = (event: { data: string }) => {
    void event;
  };
  onerror = () => {};
  onclose = () => {};
  constructor() {
    Socket.latest = this;
  }
  send(raw: string) {
    this.sent.push(JSON.parse(raw));
  }
  close() {
    this.readyState = 3;
  }
}
const ready: Ready = {
  type: "ready",
  run_id: "",
  protocol_version: 2,
  mode: "text",
  model: "test",
  device: "cpu",
  case_id: "text",
  lines: [],
  dials: [
    {
      id: "anxiety",
      negative: "off",
      positive: "on",
      enabled: true,
      value: 0,
      status: "test",
    },
  ],
  capabilities: ["generation", "dials"],
  limitations: [],
  context_limit: 1024,
  reply_limit: 64,
};
let work: Workbench;
let socket: Socket;
const id = () => String(socket.sent.at(-1)!.run_id);
function acknowledge() {
  work.receive({ ...ready, run_id: id() });
}
function configure() {
  work.receive({
    type: "controls",
    run_id: id(),
    dials: ready.dials,
    emphasis: {},
  });
}
function done(text = "first answer") {
  work.receive({
    type: "done",
    run_id: id(),
    text,
    stopped: false,
    capped: false,
    reply_id: "turn1",
    reply_start: 20,
    reply_tokens: 4,
    discarded_reply_ids: [],
  });
}
beforeEach(() => {
  vi.stubGlobal("WebSocket", Socket);
  work = new Workbench();
  work.connect("ws://local");
  socket = Socket.latest;
  socket.onopen();
  acknowledge();
});
afterEach(() => {
  work.disconnect();
  vi.unstubAllGlobals();
});

it("freezes the pair, resets before the opposite setting and ignores stale events", () => {
  work.generate("original input", false);
  const first = id();
  acknowledge();
  configure();
  const say = socket.sent.at(-1)!;
  done();
  work.compare();
  const second = id();
  expect(second).not.toBe(first);
  expect(socket.sent.at(-1)).toMatchObject({ type: "start", mode: "text" });
  acknowledge();
  expect(socket.sent.at(-1)).toMatchObject({
    type: "set_dials",
    values: { anxiety: 1 },
  });
  configure();
  expect(socket.sent.at(-1)).toEqual({ ...say, run_id: second });
  work.receive({
    type: "token",
    run_id: first,
    reply_id: "turn1",
    text: "stale",
    index: 1,
    position: 20,
  });
  expect(work.state.pair!.results[1].text).toBe("");
  done("alternative");
  expect(work.state.pair!.results.map((r) => r.text)).toEqual([
    "first answer",
    "alternative",
  ]);
  expect(work.canCompare()).toBe(false);
  work.generate("edited input", true);
  expect(work.state.pair!.input).toBe("edited input");
  expect(work.state.pair!.results).toHaveLength(1);
});
it.each(["starting", "configuring"])(
  "Stop during %s cancels the pending generation",
  (phase) => {
    work.generate("input", false);
    if (phase === "configuring") acknowledge();
    work.stop();
    expect(work.state.phase).toBe("stopping");
    work.compare();
    work.generate("conflict", false);
    if (phase === "starting") acknowledge();
    else configure();
    expect(socket.sent.some((command) => command.type === "say")).toBe(false);
    expect(work.state.phase).toBe("idle");
    expect(work.state.pair!.results[0].status).toBe("Stopped · partial");
  },
);
it("keeps partial text on disconnect, rejects events from the old socket", () => {
  work.generate("input", false);
  acknowledge();
  configure();
  work.receive({
    type: "token",
    run_id: id(),
    reply_id: "turn1",
    text: "received",
    index: 1,
    position: 20,
  });
  socket.onclose();
  expect(work.state.pair!.results[0]).toMatchObject({
    text: "received",
    status: "Error · partial",
  });
  const old = socket;
  work.connect("ws://local");
  old.onmessage({ data: "bad event" });
  expect(work.state.connection).toBe("Connecting");
});
it("waits for Stop cleanup and preserves output after a generation error", () => {
  work.generate("input", true);
  acknowledge();
  configure();
  work.receive({
    type: "token",
    run_id: id(),
    reply_id: "turn1",
    text: "partial",
    index: 1,
    position: 20,
  });
  work.stop();
  expect(socket.sent.at(-1)?.type).toBe("stop");
  work.generate("conflict", false);
  expect(work.state.pair!.input).toBe("input");
  work.receive({ type: "error", run_id: id(), message: "failure" });
  expect(work.state.pair!.results[0].text).toBe("partial");
  expect(work.state.connection).toBe("Disconnected");
});
it("does not bypass an unavailable intervention and rejects empty input", () => {
  work.receive({ ...ready, run_id: id(), dials: [] });
  work.generate("input", true);
  expect(work.state.pair).toBeNull();
  work.generate("x".repeat(2001), false);
  expect(work.state.pair).toBeNull();
  work.generate("   ", false);
  expect(work.state.error).toContain("Enter");
});
it("times out a hung engine without erasing received text", () => {
  vi.useFakeTimers();
  work.generate("input", false);
  acknowledge();
  configure();
  vi.advanceTimersByTime(60001);
  expect(work.state.connection).toBe("Disconnected");
  expect(work.state.error).toContain("stopped responding");
  vi.useRealTimers();
});
