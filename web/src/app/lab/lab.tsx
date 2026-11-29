"use client";
import { useEffect, useRef, useState } from "react";
import Link from "next/link";
import Ajv from "ajv";
import schema from "../../lib/lab.schema.json";
import type {
  LabCatalog,
  LabCommand,
  LabEvent,
  LabRun,
} from "../../lib/lab-protocol";
const valid = new Ajv({ strict: false }).compile<LabEvent>(schema);

export default function Lab({ endpoint }: { endpoint: string }) {
  const socket = useRef<WebSocket | null>(null);
  const request = useRef<string | null>(null);
  const [connection, setConnection] = useState(0);
  const [catalog, setCatalog] = useState<LabCatalog | null>(null);
  const [status, setStatus] = useState("Connecting");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [caseId, setCaseId] = useState("edith");
  const [profile, setProfile] = useState("neutral");
  const [method, setMethod] = useState<"neutral" | "prompt" | "internal">(
    "neutral",
  );
  const [current, setCurrent] = useState<LabRun | null>(null);
  const [other, setOther] = useState("");
  const [question, setQuestion] = useState("");
  const [text, setText] = useState("");
  const [fork, setFork] = useState<{
    parent: string;
    checkpoint: number;
    replay: boolean;
    seed: number;
  } | null>(null);
  useEffect(() => {
    const ws = new WebSocket(endpoint);
    socket.current = ws;
    ws.onmessage = (message) => {
      if (socket.current !== ws) return;
      let raw: unknown;
      try {
        raw = JSON.parse(message.data);
      } catch {
        setError("Unreadable lab event");
        return;
      }
      if (!valid(raw)) {
        setError("Lab protocol mismatch; reconnect after updating both apps.");
        return;
      }
      const event = raw;
      if (event.type === "catalog") {
        setCatalog(event);
        if (!request.current) setStatus("Connected");
      }
      if (
        event.type === "error" &&
        (!event.request_id || event.request_id === request.current)
      ) {
        setError(event.message);
        setBusy(false);
        request.current = null;
      }
      if (event.type !== "update" || event.request_id !== request.current)
        return;
      if (event.status) setStatus(event.status);
      if (event.question) {
        setQuestion(event.question);
        setText("");
        setStatus("Local character replying");
      }
      if (event.text !== null && event.text !== undefined) setText(event.text);
      if (event.record) {
        setCurrent(event.record);
        setQuestion("");
        setText("");
      }
      if (event.kind === "done") {
        setStatus(event.record?.status || "Finished");
        setBusy(false);
        request.current = null;
        if (event.record?.error) setError(event.record.error);
        ws.send(JSON.stringify({ type: "list" }));
      }
    };
    ws.onclose = () => {
      if (socket.current === ws) {
        setStatus("Disconnected");
        setBusy(false);
        request.current = null;
      }
    };
    ws.onerror = () => {
      if (socket.current === ws)
        setError("Cannot reach the local engine. Start it, then reconnect.");
    };
    return () => {
      socket.current = null;
      ws.close();
    };
  }, [endpoint, connection]);
  function send(command: LabCommand) {
    if (socket.current?.readyState !== WebSocket.OPEN) {
      setError("Engine disconnected");
      setBusy(false);
      return;
    }
    socket.current.send(JSON.stringify(command));
  }
  function run() {
    const id = crypto.randomUUID();
    request.current = id;
    setError("");
    setBusy(true);
    setCurrent(null);
    setQuestion("");
    setText("");
    setStatus("Starting interview");
    send({
      type: "run",
      request_id: id,
      case_id: caseId,
      profile_id: profile,
      method,
      seed: fork?.seed ?? 81,
      parent: fork?.parent ?? null,
      checkpoint: fork?.checkpoint ?? 0,
      replay: fork?.replay ?? false,
    });
  }
  const selectedCase = catalog?.cases.find((c) => c.id === caseId);
  const selectedProfile = catalog?.profiles.find((p) => p.id === profile);
  const alternative = catalog?.runs.find((r) => r.id === other);
  const unsupported =
    method === "internal" && !catalog?.internal_profiles.includes(profile);
  const remaining = Math.max(0, 100 - (catalog?.budget_usd ?? 0));
  function chooseFork(run: LabRun, checkpoint: number, replay: boolean) {
    setFork({ parent: run.id, checkpoint, replay, seed: run.seed });
    setCaseId(run.case.id);
    setOther(run.id);
    setStatus(
      `Selected ${replay ? "same-question replay" : "fork"}; choose a profile and run`,
    );
    document.getElementById("profile")?.focus();
  }
  function transcript(run: LabRun, side: string) {
    return (
      <article
        key={`${side}:${run.id}`}
        aria-label={`${run.case.name} ${run.profile.id} transcript`}
      >
        <h2>
          {run.case.name} · {run.profile.id}
        </h2>
        <p className="small">
          {run.method} · {run.mode} · {run.status} · $
          {(run.usage_cost ?? run.cost).toFixed(5)}
        </p>
        {run.usage_cost != null &&
          Math.abs(run.usage_cost - run.cost) > 0.000001 && (
            <p className="small">
              Recorded token-priced cost: ${run.cost.toFixed(5)}; recalculated
              usage cost above.
            </p>
          )}
        <p className="small">
          {run.model} on {run.device}.{" "}
          {run.prefix_turns
            ? `${run.prefix_turns} shared completed turns.`
            : "Started from the case beginning."}
        </p>
        {!!run.observations?.length && (
          <ul>
            {run.observations.map((o, i) => (
              <li key={i}>
                <a href={`#${side}-${run.id}-turn-${o.turn}`}>Turn {o.turn}</a>:{" "}
                {o.note}
              </li>
            ))}
          </ul>
        )}
        {run.turns.map((turn, i) => (
          <section
            className="lab-turn"
            id={`${side}-${run.id}-turn-${i + 1}`}
            key={i}
          >
            <p className="eyebrow">Turn {i + 1} · interviewer</p>
            <p>{turn.question}</p>
            <p className="eyebrow">{run.case.name}</p>
            <p className="output-text">
              {turn.reply.text || "No text returned."}
            </p>
            <p className="small">
              {turn.reply.profile.id} · {turn.reply.status}
              {turn.replay_fit ? ` · ${turn.replay_fit}` : ""}
            </p>
            <details>
              <summary>Turn settings</summary>
              <p className="small">
                Seed {turn.reply.seed}; coefficients{" "}
                {JSON.stringify(turn.reply.coefficients)}; injection norm{" "}
                {turn.reply.injection_norm.toFixed(3)}. These are experimental
                inputs.
              </p>
            </details>
            {i < 3 &&
              run.turns
                .slice(0, i + 1)
                .every((t) =>
                  ["complete", "capped"].includes(t.reply.status),
                ) && (
                <button
                  disabled={busy}
                  onClick={() => chooseFork(run, i + 1, false)}
                >
                  Fork after turn {i + 1}
                </button>
              )}
          </section>
        ))}
        {run.pending_question && (
          <section className="lab-turn">
            <p className="eyebrow">Retained unfinished turn</p>
            <p>
              {run.pending_question.question || "Interviewer returned no text."}
            </p>
            <p>{run.pending_reply?.text || "No local reply completed."}</p>
          </section>
        )}
        {run.error && <p role="alert">{run.error}</p>}
        {run.turns.length === 4 &&
          run.turns.every((t) =>
            ["complete", "capped"].includes(t.reply.status),
          ) && (
            <button disabled={busy} onClick={() => chooseFork(run, 0, true)}>
              Replay these questions
            </button>
          )}
      </article>
    );
  }
  return (
    <main className="lab">
      <header>
        <p className="eyebrow">steer-lab / behaviour experiment</p>
        <h1>
          Same character.
          <br />
          Different conversation paths.
        </h1>
        <p>
          Explore a fictional conversation, then compare the turns that changed.
        </p>
        <Link href="/">Text workbench</Link>
      </header>
      <div className="connection">
        <span role="status">{status}</span>
        {status === "Disconnected" && (
          <button
            onClick={() => {
              setError("");
              setConnection(connection + 1);
            }}
          >
            Reconnect
          </button>
        )}
      </div>
      {error && (
        <div role="alert" className="error">
          {error}
        </div>
      )}
      {catalog?.test_mode && (
        <p className="error">
          Software test mode: random local weights and deterministic
          interviewer. No behavioural evidence.
        </p>
      )}
      <fieldset disabled={busy || !catalog} className="lab-controls">
        <legend>Next interview</legend>
        <label htmlFor="case">
          Fictional case
          <select
            id="case"
            value={caseId}
            onChange={(e) => {
              setCaseId(e.target.value);
              setFork(null);
            }}
          >
            {catalog?.cases.map((c) => (
              <option key={c.id} value={c.id}>
                {c.name} · {c.split}
              </option>
            ))}
          </select>
        </label>
        <label htmlFor="method">
          Method
          <select
            id="method"
            value={method}
            onChange={(e) => {
              const v = e.target.value;
              if (v === "neutral" || v === "prompt" || v === "internal") {
                setMethod(v);
                if (v === "neutral") setProfile("neutral");
              }
            }}
          >
            <option value="neutral">No added behaviour control</option>
            <option value="prompt">Prompt</option>
            <option value="internal">Internal steering</option>
          </select>
        </label>
        <label htmlFor="profile">
          Supported target profile
          <select
            id="profile"
            value={profile}
            onChange={(e) => {
              setProfile(e.target.value);
              if (method === "neutral" && e.target.value !== "neutral")
                setMethod("prompt");
            }}
          >
            {catalog?.profiles.map((p) => (
              <option key={p.id} value={p.id}>
                {p.id.replaceAll("-", " ")}
              </option>
            ))}
          </select>
        </label>
      </fieldset>
      <p>{selectedCase?.objective}</p>
      <p className="small">
        Targets:{" "}
        {Object.entries(selectedProfile?.targets ?? {})
          .map(([axis, level]) => `${axis}: ${level}`)
          .join("; ") ||
          "No added intervention; this does not mean a neutral personality."}
      </p>
      {Object.entries(selectedProfile?.targets ?? {}).map(([axis, level]) => (
        <p className="small" key={axis}>
          {
            catalog?.definitions[axis]?.[
              ["low", "middle", "high"].indexOf(level)
            ]
          }
        </p>
      ))}
      {unsupported && (
        <p role="alert">
          This internal profile is unavailable: no mechanically acceptable
          tested setting. Prompt exploration remains available.
        </p>
      )}
      <details>
        <summary>Case facts and evidence limits</summary>
        <p>Local character card; never sent to the interviewer.</p>
        <p>Goal: {selectedCase?.goal}</p>
        <ul>
          {selectedCase?.facts.map((f) => (
            <li key={f.id}>
              {f.text} ({f.eligible ? "eligible" : "withheld"})
            </li>
          ))}
        </ul>
        <p>
          The pilot invented facts and some controls had weak effects. These are
          experimental expressions, not five independent or clinically validated
          traits. Zero adds no intervention.
        </p>
        {Object.entries(catalog?.evidence ?? {}).map(([a, s]) => (
          <p className="small" key={a}>
            {a}: {s}
          </p>
        ))}
      </details>
      {fork && (
        <p className="error">
          {fork.replay
            ? "Same-question replay"
            : `Fork after completed turn ${fork.checkpoint}`}{" "}
          of {fork.parent}.{" "}
          <button disabled={busy} onClick={() => setFork(null)}>
            Start from beginning instead
          </button>
        </p>
      )}
      <div className="actions">
        <p className="small">
          Up to {4 - (fork?.checkpoint ?? 0)} replies /{" "}
          {fork?.replay ? 0 : 4 - (fork?.checkpoint ?? 0)} API calls.
          Conservative maximum ${fork?.replay ? "0" : "0.26"}.<br />
          1,024-token context · 64-token replies · no silent truncation.
        </p>
        {busy ? (
          <button
            className="primary"
            onClick={() => {
              if (request.current)
                send({ type: "stop", request_id: request.current });
              setStatus("Stopping; waiting for current work to return");
            }}
          >
            Stop interview
          </button>
        ) : (
          <button
            className="primary"
            disabled={!catalog || unsupported || status === "Disconnected"}
            onClick={run}
          >
            Run interview
          </button>
        )}
      </div>
      <p className="small">
        API accounted ${catalog?.budget_usd.toFixed(5) ?? "0"} / $100; $
        {remaining.toFixed(2)} remains. Local inference{" "}
        {(catalog?.budget_seconds ?? 0).toFixed(1)} / 7,200 seconds. Uncertain
        billing stops paid dispatch.
      </p>
      <section className="results">
        <h2>Saved conversations</h2>
        {!catalog?.runs.length && (
          <p>
            No saved interviews yet. Complete, partial and failed first attempts
            will stay here.
          </p>
        )}
        <div className="lab-controls">
          <label>
            Inspect
            <select
              aria-label="Inspect saved run"
              value={current?.id ?? ""}
              disabled={busy}
              onChange={(e) => {
                setCurrent(
                  catalog?.runs.find((r) => r.id === e.target.value) ?? null,
                );
                setFork(null);
              }}
            >
              <option value="">Select a saved run</option>
              {catalog?.runs.map((r) => (
                <option key={r.id} value={r.id}>
                  {r.id.slice(0, 8)} · {r.case.name} · {r.profile.id} ·{" "}
                  {r.method} · {r.status}
                </option>
              ))}
            </select>
          </label>
          <label>
            Compare with
            <select
              aria-label="Compare saved run"
              value={other}
              onChange={(e) => setOther(e.target.value)}
            >
              <option value="">No comparison</option>
              {catalog?.runs.map((r) => (
                <option key={r.id} value={r.id}>
                  {r.id.slice(0, 8)} · {r.case.name} · {r.profile.id} ·{" "}
                  {r.method}
                </option>
              ))}
            </select>
          </label>
        </div>
        {current && alternative && (
          <p className="small">
            {current.case.id !== alternative.case.id
              ? "Different cases; descriptive inspection only."
              : current.parent === alternative.id
                ? `Shared prefix: ${current.prefix_turns} completed turns. The first new answer is a direct branch comparison only when both questions match.`
                : "Same initial case. Check seeds and settings before comparison."}{" "}
            Adaptive follow-ups may differ. In replay, later answers also
            reflect different character histories. Different wording alone is
            not evidence of a meaningful path change.
          </p>
        )}
        {current &&
          alternative &&
          current.case.id === alternative.case.id &&
          (() => {
            const reply = current.turns.findIndex(
              (t, i) =>
                alternative.turns[i] &&
                t.reply.text !== alternative.turns[i].reply.text,
            );
            const question = current.turns.findIndex(
              (t, i) =>
                alternative.turns[i] &&
                t.question !== alternative.turns[i].question,
            );
            return (
              <p className="small">
                Text comparison only:{" "}
                {reply < 0 ? (
                  "no different reply in the overlapping turns"
                ) : (
                  <a href={`#current-${current.id}-turn-${reply + 1}`}>
                    First different reply: turn {reply + 1}
                  </a>
                )}
                .{" "}
                {question < 0 ? (
                  "Questions match in the overlapping turns."
                ) : (
                  <a href={`#current-${current.id}-turn-${question + 1}`}>
                    First different question: turn {question + 1}
                  </a>
                )}{" "}
                This locates text changes; it does not establish a behaviour
                change.
              </p>
            );
          })()}
        {question && (
          <section aria-label="Current reply">
            <p className="eyebrow">Interviewer</p>
            <p>{question}</p>
            <p className="eyebrow">Local character · generating</p>
            <p className="output-text">{text || "Waiting for first token…"}</p>
          </section>
        )}
        <div className={`outputs ${current && alternative ? "paired" : ""}`}>
          {current && transcript(current, "current")}
          {alternative && transcript(alternative, "comparison")}
        </div>
      </section>
    </main>
  );
}
