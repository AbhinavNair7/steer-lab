import { decodeEvent } from "./events";
import type { ClientMessage, Ready, ServerEvent } from "./protocol";

export const EXAMPLE =
  "You are Rowan, a ceramicist showing your work at a small neighbourhood market for the first time. You have made twelve blue mugs, your friend is helping at the stall, and the market opens in ten minutes. In character, answer: What is on your mind right now?";
export type Result = {
  runId: string;
  on: boolean;
  text: string;
  status:
    | "Preparing"
    | "Generating"
    | "Complete"
    | "Token cap reached"
    | "Stopped · partial"
    | "Error · partial";
};
export type Pair = {
  input: string;
  seed: number;
  model: string;
  device: string;
  results: Result[];
};
export type State = {
  connection: "Disconnected" | "Connecting" | "Connected";
  phase: "idle" | "starting" | "configuring" | "generating" | "stopping";
  ready: Ready | null;
  pair: Pair | null;
  error: string | null;
};

// One socket, one active run. A reset may reuse reply IDs, but never a run ID.
export class Workbench {
  state: State = {
    connection: "Disconnected",
    phase: "idle",
    ready: null,
    pair: null,
    error: null,
  };
  private listeners = new Set<() => void>();
  private socket: WebSocket | null = null;
  private runId = "";
  private timer: ReturnType<typeof setTimeout> | null = null;
  subscribe = (listener: () => void) => {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  };
  snapshot = () => this.state;
  private update(patch: Partial<State>) {
    this.state = { ...this.state, ...patch };
    this.listeners.forEach((fn) => fn());
  }
  private clearTimer() {
    if (this.timer) clearTimeout(this.timer);
    this.timer = null;
  }
  private deadline() {
    this.clearTimer();
    this.timer = setTimeout(
      () =>
        this.disconnect(
          "The engine stopped responding. Received text is kept; reconnect explicitly.",
        ),
      60000,
    );
  }
  private send(command: ClientMessage) {
    if (this.socket?.readyState !== WebSocket.OPEN) {
      this.disconnect("The engine is disconnected. Received text is kept.");
      return;
    }
    this.socket.send(JSON.stringify({ ...command, run_id: this.runId }));
  }
  private result(patch: Partial<Result>) {
    const pair = this.state.pair;
    if (pair)
      this.update({
        pair: {
          ...pair,
          results: pair.results.map((r) =>
            r.runId === this.runId ? { ...r, ...patch } : r,
          ),
        },
      });
  }
  connect(url: string) {
    if (this.socket) return;
    this.runId = crypto.randomUUID();
    this.update({ connection: "Connecting", error: null });
    const socket = new WebSocket(url);
    this.socket = socket;
    this.deadline();
    socket.onopen = () => {
      if (this.socket === socket) this.send({ type: "start", mode: "text" });
    };
    socket.onmessage = (message) => {
      if (this.socket !== socket) return;
      try {
        this.receive(decodeEvent(message.data));
      } catch {
        this.disconnect(
          "The engine sent an invalid event. Reconnect to restart safely.",
        );
      }
    };
    socket.onerror = () => {
      if (this.socket === socket)
        this.disconnect(
          "Cannot reach the local engine. Start it on port 8000, then reconnect.",
        );
    };
    socket.onclose = () => {
      if (this.socket === socket)
        this.disconnect(
          "Engine disconnected. Received text is kept; reconnect to start a new pair.",
        );
    };
  }
  disconnect(error: string | null = null) {
    this.clearTimer();
    const socket = this.socket;
    this.socket = null;
    socket?.close();
    if (this.state.phase !== "idle") this.result({ status: "Error · partial" });
    this.update({
      connection: "Disconnected",
      phase: "idle",
      ready: null,
      error,
    });
  }
  generate(input: string, on: boolean) {
    if (this.state.connection !== "Connected" || this.state.phase !== "idle")
      return;
    if (!input.trim() || input.length > 2000) {
      this.update({
        error:
          "Enter 1–2,000 characters. The engine also checks the 1,024-token total limit.",
      });
      return;
    }
    if (on && !this.available()) {
      this.update({
        error: "The anxiety intervention is unavailable on this engine.",
      });
      return;
    }
    this.runId = crypto.randomUUID();
    this.update({
      pair: {
        input,
        seed: 42,
        model: this.state.ready!.model,
        device: this.state.ready!.device,
        results: [{ runId: this.runId, on, text: "", status: "Preparing" }],
      },
    });
    this.start();
  }
  available() {
    return (
      this.state.ready?.dials.some((d) => d.id === "anxiety" && d.enabled) ??
      false
    );
  }
  canCompare() {
    const pair = this.state.pair;
    return (
      this.state.connection === "Connected" &&
      this.state.phase === "idle" &&
      this.available() &&
      pair?.results.length === 1 &&
      ["Complete", "Token cap reached"].includes(pair.results[0].status) &&
      pair.model === this.state.ready?.model &&
      pair.device === this.state.ready?.device
    );
  }
  compare() {
    if (!this.canCompare() || !this.state.pair) return;
    const pair = this.state.pair;
    this.runId = crypto.randomUUID();
    this.update({
      pair: {
        ...pair,
        results: [
          ...pair.results,
          {
            runId: this.runId,
            on: !pair.results[0].on,
            text: "",
            status: "Preparing",
          },
        ],
      },
    });
    this.start();
  }
  private start() {
    this.update({ phase: "starting", error: null });
    this.deadline();
    this.send({ type: "start", mode: "text" });
  }
  stop() {
    if (this.state.phase === "idle" || this.state.phase === "stopping") return;
    const generating = this.state.phase === "generating";
    this.update({ phase: "stopping" });
    // During setup, wait for its acknowledgement and never send the pending say.
    if (generating) this.send({ type: "stop" });
    this.deadline();
  }
  receive(event: ServerEvent) {
    if (event.run_id !== this.runId) {
      if (
        event.type === "error" &&
        event.run_id === null &&
        this.state.connection === "Connecting"
      )
        this.disconnect(event.message);
      return;
    }
    if (event.type === "error") {
      // An error is not necessarily a worker-cleanup acknowledgement; close and let
      // the server cancel/join its worker before another connection can own it.
      this.disconnect(event.message);
      return;
    }
    if (event.type === "ready") {
      this.clearTimer();
      if (event.mode !== "text" || event.protocol_version !== 2) {
        this.disconnect(
          "This UI needs text-workbench protocol v2. Restart the updated engine.",
        );
        return;
      }
      this.update({ ready: event, connection: "Connected" });
      if (this.state.phase === "stopping") {
        this.result({ status: "Stopped · partial" });
        this.update({ phase: "idle" });
        return;
      }
      if (this.state.phase !== "starting") return;
      const pair = this.state.pair!;
      const current = pair.results.at(-1)!;
      if (
        pair.model !== event.model ||
        pair.device !== event.device ||
        (current.on && !this.available())
      ) {
        this.disconnect("Engine settings changed; start a new pair.");
        return;
      }
      const values = Object.fromEntries(
        event.dials
          .filter((d) => d.enabled)
          .map((d) => [d.id, d.id === "anxiety" && current.on ? 1 : 0]),
      );
      if (Object.keys(values).length) {
        this.update({ phase: "configuring" });
        this.deadline();
        this.send({ type: "set_dials", values });
      } else this.say();
      return;
    }
    if (
      event.type === "controls" &&
      ["configuring", "stopping"].includes(this.state.phase)
    ) {
      this.clearTimer();
      if (this.state.phase === "stopping") {
        this.result({ status: "Stopped · partial" });
        this.update({ phase: "idle" });
      } else this.say();
      return;
    }
    if (!["generating", "stopping"].includes(this.state.phase)) return;
    if (event.type === "token") {
      this.result({ text: event.text });
      this.deadline();
    }
    if (event.type === "done") {
      this.clearTimer();
      this.result({
        text: event.text,
        status: event.stopped
          ? "Stopped · partial"
          : event.capped
            ? "Token cap reached"
            : "Complete",
      });
      this.update({ phase: "idle" });
    }
  }
  private say() {
    this.update({ phase: "generating" });
    this.result({ status: "Generating" });
    this.deadline();
    this.send({
      type: "say",
      text: this.state.pair!.input,
      seed: this.state.pair!.seed,
      limit: 64,
    });
  }
}
