"use client";

import { useEffect, useState, useSyncExternalStore } from "react";
import { EXAMPLE, Workbench } from "../lib/workbench";

export default function TextWorkbench({ engineUrl }: { engineUrl: string }) {
  const [controller] = useState(() => new Workbench());
  const state = useSyncExternalStore(
    controller.subscribe,
    controller.snapshot,
    controller.snapshot,
  );
  const [input, setInput] = useState(EXAMPLE);
  const [on, setOn] = useState(false);
  useEffect(() => () => controller.disconnect(), [controller]);
  const busy = state.phase !== "idle";
  const changed =
    state.pair &&
    (input !== state.pair.input || on !== state.pair.results[0].on);
  return (
    <main>
      <header>
        <a href="/lab">Conversation lab</a>
        <p className="eyebrow">steer-lab / local text workbench</p>
        <h1>
          Change one setting.
          <br />
          Compare the text.
        </h1>
        <p>Try a short scene or request with experimental internal steering.</p>
      </header>
      <div className="connection">
        <span role="status">
          {state.connection}
          {busy
            ? ` · ${state.phase === "stopping" ? "Stopping; waiting for cleanup" : "Working"}`
            : ""}
        </span>
        {state.connection === "Disconnected" && (
          <button onClick={() => controller.connect(engineUrl)}>
            Connect engine
          </button>
        )}
      </div>
      {state.error && (
        <div role="alert" className="error">
          <p>{state.error}</p>
          {state.connection === "Disconnected" && (
            <p className="small">
              Local startup:{" "}
              <code>cd api && uv run steer-lab serve --port 8000</code>.
              Reconnect after the engine is ready.
            </p>
          )}
        </div>
      )}
      <label className="input-label" htmlFor="input">
        Your text <span className="small">Context, speaker and request</span>
      </label>
      <textarea
        id="input"
        value={input}
        rows={5}
        onChange={(e) => setInput(e.target.value)}
        aria-describedby="input-help"
        aria-invalid={input.length > 2000}
      />
      <p id="input-help" className="small">
        {input.length > 2000 &&
          `Input is ${input.length} characters. Shorten it to 2,000 before generating. `}
        Synthetic text only. Kept in this tab. Up to 2,000 characters; 1,024
        tokens including the reply. Replies stop at 64 tokens.
      </p>
      <div className="actions">
        <fieldset>
          <legend>Anxiety intervention</legend>
          <div className="choices">
            <label>
              <input
                type="radio"
                name="anxiety"
                checked={!on}
                onChange={() => setOn(false)}
              />{" "}
              Off
            </label>
            <label>
              <input
                type="radio"
                name="anxiety"
                checked={on}
                disabled={!controller.available()}
                onChange={() => setOn(true)}
              />{" "}
              Experimental on
            </label>
          </div>
        </fieldset>
        {busy ? (
          <button
            className="primary"
            disabled={state.phase === "stopping"}
            onClick={() => controller.stop()}
          >
            {state.phase === "stopping" ? "Stopping…" : "Stop"}
          </button>
        ) : (
          <button
            className="primary"
            disabled={
              state.connection !== "Connected" ||
              !input.trim() ||
              input.length > 2000 ||
              (on && !controller.available())
            }
            onClick={() => controller.generate(input, on)}
          >
            Generate
          </button>
        )}
      </div>
      <p className="small">
        An intervention, not measured anxiety.{" "}
        {state.ready && !controller.available()
          ? "Experimental on is unavailable on this engine."
          : "On uses the existing +0.288 setting; other interventions stay off."}
      </p>
      {state.pair ? (
        <section className="results" aria-label="Generated results">
          <div className="result-heading">
            <h2>
              {state.pair.results.length === 2
                ? "One input. Two settings."
                : "Your result"}
            </h2>
            {controller.canCompare() && (
              <button onClick={() => controller.compare()}>
                Compare {state.pair.results[0].on ? "off" : "on"}
              </button>
            )}
          </div>
          <p className="small">
            {changed
              ? "Draft changed. These results keep their original input and settings. Generate starts a new pair."
              : "Same frozen input and seed. Compare adds only the opposite setting."}
          </p>
          <div
            className={`outputs ${state.pair.results.length === 2 ? "paired" : ""}`}
          >
            {state.pair.results.map((result) => (
              <article
                key={result.runId}
                aria-label={`Anxiety ${result.on ? "on" : "off"} result`}
              >
                <h3>
                  Anxiety {result.on ? "on" : "off"}
                  <span className="small">
                    {result.on
                      ? "+0.288 · experimental"
                      : "0 · no intervention"}
                  </span>
                </h3>
                <p className="output-text">
                  {result.text ||
                    (busy ? "Waiting for text…" : "No text received.")}
                </p>
                <p className="small" role="status">
                  {result.status}
                </p>
              </article>
            ))}
          </div>
          <details>
            <summary>Original input and run settings</summary>
            <p className="frozen-input">{state.pair.input}</p>
            <p className="settings">
              {state.pair.model} / {state.pair.device}
              <br />
              Seed {state.pair.seed} · temperature 0.7 · top-p 0.9
              <br />
              64-token reply · 1,024-token total · fresh context per result
            </p>
          </details>
        </section>
      ) : (
        <section className="empty">
          <h2>Start with one reply.</h2>
          <p>
            Generate, then compare the opposite setting when you want to.
            <br />
            The second reply gets the same input, without the first answer.
          </p>
        </section>
      )}
      <details className="evidence">
        <summary>Experimental scope and engine details</summary>
        <p>
          No method qualified as a reliable practical controller in the
          completed comparison. Replies can invent facts, switch roles or
          repeat. This is a learning instrument, not a validated clinical tool.
        </p>
        <p>
          <a
            href="https://github.com/AbhinavNair7/steer-lab/blob/3a23150f439bcffff42cbc2140b012514a7af668/docs/results/control-comparison-v1/report.md"
            target="_blank"
            rel="noreferrer"
          >
            Read the M2.1 evidence
          </a>
        </p>
        <p>
          S2 coherence failed with an exact historical owner exception. S4
          emphasis and S5 sentence meters remain off; guardedness and literacy
          remain disabled.
        </p>
        {state.ready && (
          <>
            <p className="settings">
              {state.ready.model} / {state.ready.device} · protocol{" "}
              {state.ready.protocol_version}
            </p>
            {state.ready.limitations.map((limit) => (
              <p key={limit}>{limit}</p>
            ))}
            <p className="small">
              Anxiety:{" "}
              {state.ready.dials.find((dial) => dial.id === "anxiety")
                ?.status ?? "unavailable"}
            </p>
          </>
        )}
      </details>
      <noscript>
        JavaScript is required to connect to the local engine and generate text.
      </noscript>
    </main>
  );
}
