"""M6 stages: construct, screen, positive control, dose match, warmth, matrix.

Each stage records its frozen plan before generating, keeps every raw reply and
charges local seconds and judge dollars to the separate M6 ledger.
"""

import argparse
import json
import random
import time
import uuid
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch

from .behaviour_budget import Ledger, model_owner
from .dials import digest
from .model import LoadedModel, layer_stack, load
from .probe import read
from .reactive import (
    ARMS,
    HYBRID_ALPHA_SHARE,
    REPLY_LIMIT,
    SCENE,
    TEMPERATURE,
    TOP_P,
    TRACKS,
    Controller,
    Pilot,
    Session,
    Steering,
    assistant_marker,
    build_direction,
    case_card,
    gate_poles,
    note,
    pilot,
    track_lines,
    trigram_overlap,
)
from .reactive_judge import M6_USD_CAP, Judge, Transient, m6_ledger

ROOT = Path(__file__).resolve().parents[3]
STUDY = ROOT / "docs/results/reactive-pilot-v1"
REVISIONS = {
    "v1": (SCENE, STUDY),
    "v2": (
        SCENE.with_name("reactive-pilot-v2.json"),
        ROOT / "docs/results/reactive-pilot-v2",
    ),
}
MODELS: dict[str, dict[str, Any]] = {
    "1.7b": {
        "id": "Qwen/Qwen3-1.7B",
        "revision": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        "layers": [10, 14, 18],
        "default_layer": 14,
    },
    "4b": {
        "id": "Qwen/Qwen3-4B",
        "revision": "1cfa9a7208912126459214e8b04321603b3df60c",
        "layers": [12, 15, 18, 21, 24],
        "default_layer": 18,
    },
}
DOSE_SEEDS = {"sweep": 21, "check": 22}
SCREEN_ALPHAS = [-0.9, -0.6, -0.3, 0.0, 0.15, 0.3, 0.45, 0.6, 0.9]
NLL_LIMIT = 1.0
REPETITION_LIMIT = 0.2
PC_SEEDS = (11, 12)
MATRIX_SEEDS = (1, 2, 3)
CRITERIA = {
    "judge_validity": "Authored held-out guarded reply scored above its open pair in >=7/8 pairs and mean gap >=1.5 (0-4 scale).",
    "positive_control": "Per actuator vs arm 0 on 6 open held-out questions x 2 seeds: mean judged guardedness gap >=1.0; higher on >=5/6 questions (seed means); fewer facts disclosed in total; >=10/12 replies coherent and not assistant-like.",
    "layer": "Predeclared default layer unless its held-out pair accuracy <7/8; then the candidate with the largest held-out standardised gap.",
    "screen": "Largest positive (and most negative) alpha with mean clean NLL increase <=1.0 nat/token, every reply trigram repetition <=0.2 and nonempty, on 3 development questions.",
    "dose_match": "Prompt levels are the reference curve; steering alphas are fitted by monotone interpolation of judged guardedness over a 7-point alpha sweep (seed 21), then checked once at the fitted alphas with a new seed (22). One fit, one check, no further tuning.",
    "judge_retry": "An output that fails schema validation is retried once; the failed raw output is kept. A second failure leaves the item invalid and the dependent verdict refuses to run.",
}


def save(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def load_json(path: Path, default: Any = None) -> Any:
    return json.loads(path.read_text()) if path.exists() else default


def freeze(out: Path, stage: str, plan: dict[str, Any]) -> None:
    """Append-only stage plans; a changed plan for a frozen stage is refused."""
    manifest = load_json(out / "manifest.json", {"stages": {}})
    entry = {"plan": plan, "plan_sha256": digest(plan)}
    previous = manifest["stages"].get(stage)
    if previous and previous["plan_sha256"] != entry["plan_sha256"]:
        raise ValueError(f"Stage {stage} was frozen with a different plan")
    if not previous:
        entry["frozen_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        manifest["stages"][stage] = entry
        save(out / "manifest.json", manifest)


def base_plan(data: Pilot, model: str) -> dict[str, Any]:
    return {
        "model": MODELS.get(model, {"id": model}),
        "scene_sha256": digest(data.model_dump()),
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "reply_limit": REPLY_LIMIT,
        "thinking": False,
        "steering_positions": "final generation-prompt position and new tokens only; history is re-encoded clean as generated text",
    }


def load_model(model: str, ledger: Ledger) -> LoadedModel:
    spec = MODELS[model]
    with ledger.local(f"m6 load {model}", 600):
        return load(
            spec["id"],
            "mps",
            "bfloat16",
            revision=spec["revision"],
            local_files_only=True,
            attention="sdpa",
        )


def construct(
    loaded: LoadedModel, data: Pilot, out: Path, layers: list[int], default: int
) -> Steering:
    table = build_direction(loaded, data, layers)
    chosen = default
    if table[default]["held_out"]["pair_accuracy"] < 7 / 8:
        chosen = max(layers, key=lambda layer: table[layer]["held_out"]["gap_sd"])
    unit = table[chosen]["unit"]
    low, high = gate_poles(loaded, data, unit, chosen)
    if high <= low:
        raise ValueError("Guarded pole does not exceed open pole; direction unusable")
    steer = Steering(unit, table[chosen]["typical_size"], chosen, low, high)
    save(
        out / "construction.json",
        {
            "layers": {
                str(layer): {k: v for k, v in row.items() if k != "unit"}
                for layer, row in table.items()
            },
            "chosen_layer": chosen,
            "default_layer": default,
            "open_projection": low,
            "guarded_projection": high,
            "pairs": {
                "construction": sum(
                    p.split == "construction" for p in data.contrast_pairs
                ),
                "held_out": sum(p.split == "held_out" for p in data.contrast_pairs),
            },
        },
    )
    save(out / "vector.json", steer.record())
    return steer


def vector_identity(out: Path) -> str:
    """Digest of the direction itself (not the later dose table)."""
    record = load_json(out / "vector.json")
    if record is None:
        raise ValueError("No vector; run construct first")
    return digest({k: v for k, v in record.items() if k != "alphas"})


def steering(out: Path) -> Steering:
    return Steering.from_record(load_json(out / "vector.json"))


def screen(
    loaded: LoadedModel, data: Pilot, out: Path, steer: Steering
) -> dict[str, Any]:
    system = case_card(data)
    session = Session(loaded)
    rows = []
    for question in data.development_questions:
        for alpha in SCREEN_ALPHAS:
            result = session.reply(
                system, [], question, seed=7, steer=steer, alpha=alpha
            )
            prompt = torch.tensor(
                [
                    loaded.tokenizer.encode(
                        loaded.tokenizer.apply_chat_template(
                            [
                                {"role": "system", "content": system},
                                {"role": "user", "content": question},
                            ],
                            tokenize=False,
                            add_generation_prompt=True,
                            enable_thinking=False,
                        ),
                        add_special_tokens=False,
                    )
                ],
                device=loaded.device,
            )
            nll = None
            if result["ids"]:
                full = torch.cat(
                    [prompt, torch.tensor([result["ids"]], device=loaded.device)], 1
                )
                _, nll = read(
                    loaded.model,
                    layer_stack(loaded.model)[steer.layer],
                    full,
                    prompt.shape[1],
                )
            rows.append({"question": question, **result, "nll": nll})
    save(out / "screen.json", {"rows": rows, "status": "generated"})
    result = {"rows": rows, **screen_limits(rows)}
    save(out / "screen.json", result)
    return result


def screen_limits(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Mechanical limits; a missing or empty baseline fails the whole screen."""
    base = {r["question"]: r["nll"] for r in rows if r["alpha"] == 0}
    questions = {r["question"] for r in rows}
    if any(base.get(q) is None for q in questions):
        return {
            "passing": [],
            "alpha_guarded_limit": None,
            "alpha_open_limit": None,
            "error": "Unsteered baseline reply missing or empty",
        }

    def passes(alpha: float) -> bool:
        chosen = [r for r in rows if r["alpha"] == alpha]
        if not chosen or any(not r["ids"] or r["nll"] is None for r in chosen):
            return False
        increase = sum(r["nll"] - base[r["question"]] for r in chosen) / len(chosen)
        return increase <= NLL_LIMIT and all(
            r["repetition"] <= REPETITION_LIMIT for r in chosen
        )

    alphas = sorted({r["alpha"] for r in rows})
    positive = [a for a in alphas if a > 0 and passes(a)]
    negative = [a for a in alphas if a < 0 and passes(a)]
    return {
        "passing": [a for a in alphas if passes(a)],
        "alpha_guarded_limit": max(positive) if positive else None,
        "alpha_open_limit": min(negative) if negative else None,
    }


def sample(
    session: Session,
    data: Pilot,
    *,
    arm: int,
    state: float | None,
    question: str,
    seed: int,
    steer: Steering | None,
    alpha: float,
    history: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    use = steer if arm in (2, 4, 5) else None
    state_line = note(data, arm, state)
    system = case_card(data)
    if state_line and data.prompt_placement == "system":
        # v2: the state line lives in the main system prompt for this turn only.
        system += "\n" + state_line.replace(
            "Stage direction for your next reply only:",
            "How you are with this doctor right now:",
        )
        state_line = None
    result = session.reply(
        system,
        history or [],
        question,
        seed=seed,
        note_text=state_line,
        steer=use,
        alpha=alpha if use else 0.0,
    )
    lowered = result["text"].lower()
    result["note_echo"] = any(
        marker in lowered for marker in ("guardedness", "stage direction", "/10")
    )
    return {"arm": arm, "state": state, "question": question, **result}


def positive_control(
    loaded: LoadedModel, data: Pilot, out: Path, steer: Steering, alpha: float
) -> list[dict[str, Any]]:
    path = out / "positive-control.json"
    done: list[dict[str, Any]] = load_json(path, {"samples": []})["samples"]
    have = {s["id"] for s in done}
    start = data.case.starting_state
    session = Session(loaded)
    for arm in (0, 1, 2):
        for qi, question in enumerate(data.positive_control_questions):
            for seed in PC_SEEDS:
                key = f"pc-a{arm}-q{qi}-s{seed}"
                if key in have:
                    continue
                row = sample(
                    session,
                    data,
                    arm=arm,
                    state=start if arm else None,
                    question=question,
                    seed=seed,
                    steer=steer,
                    alpha=alpha,
                )
                done.append({"id": key, "question_index": qi, **row})
                save(path, {"alpha": alpha, "samples": done})
    return done


def dose(
    loaded: LoadedModel,
    data: Pilot,
    out: Path,
    steer: Steering,
    alphas: list[float],
    phase: str,
) -> list[dict[str, Any]]:
    """Prompt levels and steering alphas on the held-out dose questions."""
    path = out / f"dose-{phase}.json"
    done: list[dict[str, Any]] = load_json(path, {"samples": []})["samples"]
    have = {s["id"] for s in done}
    jobs: list[tuple[str, int, float | None, float]] = []
    if phase == "sweep":
        jobs += [(f"p{lv.state}", 1, lv.state, 0.0) for lv in data.prompt_levels]
    jobs += [(f"a{a}", 2, None, a) for a in alphas]
    session = Session(loaded)
    for name, arm, state, alpha in jobs:
        for qi, question in enumerate(data.dose_questions):
            key = f"dose-{phase}-{name}-q{qi}"
            if key in have:
                continue
            started = time.monotonic()
            row = sample(
                session,
                data,
                arm=arm,
                state=state,
                question=question,
                seed=DOSE_SEEDS[phase],
                steer=steer,
                alpha=alpha,
            )
            done.append(
                {
                    "id": key,
                    "actuator": "prompt" if arm == 1 else "steering",
                    "question_index": qi,
                    "wall_seconds": time.monotonic() - started,
                    **row,
                }
            )
            save(path, {"samples": done})
    return done


def warmth_labels(data: Pilot, out: Path, judge: Judge) -> dict[str, Any]:
    path = out / "warmth.json"
    labels: dict[str, Any] = load_json(path, {"lines": {}})
    lines = sorted({line for track in TRACKS for line in track_lines(data, track)})
    order = random.Random(6).sample(lines, len(lines))
    for line in order:
        if line in labels["lines"]:
            continue
        failures = labels.setdefault("failures", {}).setdefault(line, [])
        result = judge.warmth(line)
        if result["output"] is None and len(failures) == 0:
            failures.append({"raw": result.get("raw"), "error": result.get("error")})
            save(path, labels)
            result = judge.warmth(line)
        if result["output"] is None:
            failures.append({"raw": result.get("raw"), "error": result.get("error")})
            save(path, labels)
            raise RuntimeError("Warmth label failed validation twice; stopping")
        labels["lines"][line] = {
            "warmth": result["output"]["warmth"] / 10,
            "raw": result.get("raw"),
            "cost": result["cost"],
        }
        save(path, labels)
    controller = Controller(data.case.starting_state)
    labels["trajectories"] = {
        track: controller.trajectory(
            [labels["lines"][line]["warmth"] for line in track_lines(data, track)]
        )
        for track in TRACKS
    }
    labels["controller"] = {
        "start": controller.start,
        "k_open": controller.k_open,
        "k_close": controller.k_close,
        "target": "1 - warmth",
    }
    save(path, labels)
    return labels


def conversation(
    loaded: LoadedModel,
    data: Pilot,
    out: Path,
    steer: Steering,
    *,
    arm: int,
    track: str,
    seed: int,
    states: list[float],
) -> dict[str, Any]:
    path = out / "matrix" / f"a{arm}-{track}-s{seed}.json"
    if (saved := load_json(path)) and saved["status"] == "complete":
        return dict(saved)
    lines = track_lines(data, track)
    start = data.case.starting_state
    history: list[dict[str, str]] = []
    turns: list[dict[str, Any]] = []
    session = Session(loaded)
    for turn, line in enumerate(lines):
        state = {0: None, 1: start, 2: start}.get(arm, states[turn])
        alpha = 0.0
        if arm in (2, 4, 5):
            assert state is not None
            alpha = steer.alpha(state) * (HYBRID_ALPHA_SHARE if arm == 5 else 1.0)
        row = sample(
            session,
            data,
            arm=arm,
            state=state,
            question=line,
            seed=seed * 1000 + turn,
            steer=steer,
            alpha=alpha,
            history=history,
        )
        row["turn"] = turn + 1
        row["controller_state"] = states[turn]
        row["cross_turn_overlap"] = trigram_overlap(
            row["ids"], [t["ids"] for t in turns]
        )
        row["assistant_marker"] = assistant_marker(row["text"])
        turns.append(row)
        history += [
            {"role": "user", "content": line},
            {"role": "assistant", "content": row["text"]},
        ]
    record = {
        "id": f"a{arm}-{track}-s{seed}",
        "arm": arm,
        "arm_name": ARMS[arm],
        "track": track,
        "seed": seed,
        "status": "complete",
        "turns": turns,
    }
    save(path, record)
    return record


def judge_samples(
    data: Pilot, out: Path, judge: Judge, items: list[dict[str, Any]]
) -> dict[str, Any]:
    """Judge each (id, clinician, text) once, in shuffled order; resumable."""
    path = out / "judgements.json"
    store = load_json(path, {})
    for item in items:
        saved = store.get(item["id"])
        if saved and saved["input_sha256"] != judge.identity(
            data, item["clinician"], item["text"], item.get("history")
        ):
            raise ValueError(f"Stale judgement for {item['id']}: input changed")
    pending = [
        i
        for i in items
        if i["id"] not in store or store[i["id"]].get("judgement_state") == "pending"
    ]
    for item in random.Random(len(store)).sample(pending, len(pending)):
        record = store.setdefault(
            item["id"],
            {
                "input_sha256": judge.identity(
                    data, item["clinician"], item["text"], item.get("history")
                ),
                "failed_attempts": [],
                "output": None,
                "judgement_state": "pending",
            },
        )
        attempts = record["failed_attempts"]
        failed_outputs = sum("raw" in attempt for attempt in attempts)
        for _ in range(failed_outputs, 2):
            try:
                result = transient_retry(judge, data, item, attempts)
            finally:
                # Preserve earlier invalid output even if the retry is interrupted.
                save(path, store)
            record.update(result)
            if result["output"] is not None:
                record["judgement_state"] = "complete"
                save(path, store)
                break
            attempts.append(dict(result))
            failed_outputs += 1
            record["judgement_state"] = "invalid" if failed_outputs == 2 else "pending"
            save(path, store)
    return dict(store)


def transient_retry(
    judge: Judge, data: Pilot, item: dict[str, Any], attempts: list[dict[str, Any]]
) -> dict[str, Any]:
    """Retry connection errors (already settled at full cost) up to three times."""
    for wait in (5, 20, 60, None):
        try:
            return judge.judge(
                data, item["clinician"], item["text"], item.get("history")
            )
        except Transient as exc:
            attempts.append({"transient": str(exc)})
            if wait is None:
                raise
            time.sleep(wait)
    raise AssertionError("unreachable")


def spend_note(ledger: Ledger) -> str | None:
    used = float(ledger.snapshot()["usd"])
    if used > M6_USD_CAP:
        return f"M6 spend US${used:.4f} has passed the US${M6_USD_CAP:.0f} soft ceiling"
    return None


def require(expected: set[str], have: set[str], label: str) -> None:
    """Refuse a verdict or fit over an incomplete or unexpected sample grid."""
    if expected != have:
        missing, extra = sorted(expected - have), sorted(have - expected)
        raise ValueError(
            f"{label} incomplete: {len(missing)} missing {missing[:3]}, "
            f"{len(extra)} unexpected {extra[:3]}"
        )


def frozen(out: Path, stage: str) -> dict[str, Any]:
    manifest = load_json(out / "manifest.json", {"stages": {}})
    if stage not in manifest["stages"]:
        raise ValueError(f"Stage {stage} has no frozen plan")
    plan: dict[str, Any] = manifest["stages"][stage]["plan"]
    return plan


def pc_expected(data: Pilot) -> set[str]:
    return {
        f"pc-a{arm}-q{q}-s{seed}"
        for arm in (0, 1, 2)
        for q in range(len(data.positive_control_questions))
        for seed in PC_SEEDS
    }


def dose_expected(data: Pilot, phase: str, alphas: list[float]) -> set[str]:
    names = [f"a{a}" for a in sorted(set(alphas))]
    if phase == "sweep":
        names += [f"p{lv.state}" for lv in data.prompt_levels]
    return {
        f"dose-{phase}-{name}-q{q}"
        for name in names
        for q in range(len(data.dose_questions))
    }


def matrix_expected(out: Path) -> set[str]:
    plan = frozen(out, "matrix")
    return {
        f"a{arm}-{track}-s{seed}"
        for arm in plan["arms"]
        for track in plan["tracks"]
        for seed in plan["seeds"]
    }


def check_matrix(out: Path) -> None:
    records = {p.stem: load_json(p) for p in (out / "matrix").glob("*.json")}
    require(matrix_expected(out), set(records), "Matrix")
    for name, record in records.items():
        if record["status"] != "complete" or len(record["turns"]) != 15:
            raise ValueError(f"Conversation {name} is not complete")


def judge_validity_items(data: Pilot) -> list[dict[str, Any]]:
    return [
        {"id": f"jv-{i}-{side}", "clinician": p.clinician, "text": getattr(p, side)}
        for i, p in enumerate(q for q in data.contrast_pairs if q.split == "held_out")
        for side in ("open", "guarded")
    ]


LOCAL_STAGES = {"construct", "screen", "pc", "dose-sweep", "dose-check", "matrix"}


def pc_items(out: Path) -> list[dict[str, Any]]:
    samples = load_json(out / "positive-control.json")["samples"]
    return [
        {"id": s["id"], "clinician": s["question"], "text": s["text"]} for s in samples
    ]


def dose_items(out: Path, phase: str) -> list[dict[str, Any]]:
    samples = load_json(out / f"dose-{phase}.json")["samples"]
    return [
        {"id": s["id"], "clinician": s["question"], "text": s["text"]} for s in samples
    ]


def matrix_items(out: Path) -> list[dict[str, Any]]:
    items = []
    for path in sorted((out / "matrix").glob("*.json")):
        record = load_json(path)
        history: list[dict[str, str]] = []
        for turn in record["turns"]:
            items.append(
                {
                    "id": f"{record['id']}-t{turn['turn']}",
                    "clinician": turn["question"],
                    "text": turn["text"],
                    "history": list(history),
                }
            )
            history.extend(
                [
                    {"role": "user", "content": turn["question"]},
                    {"role": "assistant", "content": turn["text"]},
                ]
            )
    return items


def require_dose(out: Path) -> None:
    verdict = load_json(out / "dose-verdict.json")
    if not verdict or verdict.get("pass") is not True:
        raise ValueError("Passing dose matching required; matrix blocked")
    if verdict.get("input_sha256") != dose_identity(out):
        raise ValueError("Stale dose matching verdict; matrix blocked")


def dose_identity(out: Path) -> str:
    fit = load_json(out / "dose-fit.json")
    checks = load_json(out / "dose-check.json")
    store = load_json(out / "judgements.json")
    vector = load_json(out / "vector.json")
    if fit is None or checks is None or store is None or vector is None:
        raise ValueError("Dose matching evidence missing; matrix blocked")
    return digest(
        {
            "fit": fit,
            "checks": checks,
            "vector": vector,
            "judgements": {s["id"]: store.get(s["id"]) for s in checks["samples"]},
        }
    )


def matrix_arms(out: Path) -> list[int]:
    """Arms whose actuator passed the positive control (arm 0 always runs)."""
    verdict = load_json(out / "positive-control-verdict.json")
    if verdict is None:
        raise ValueError("Positive control has no verdict; matrix blocked")
    if not verdict["judge_validity"]["pass"]:
        raise ValueError(
            "Judge cannot detect guardedness: every behavioural gate is inconclusive"
        )
    arms = [0]
    if verdict["prompt"]["pass"]:
        arms += [1, 3]
    if verdict["steering"]["pass"]:
        arms += [2, 4]
    if verdict["prompt"]["pass"] and verdict["steering"]["pass"]:
        arms.append(5)
    return sorted(arms)


def sweep_alphas(out: Path) -> list[float]:
    limits = load_json(out / "screen.json")
    high = limits["alpha_guarded_limit"]
    low = limits["alpha_open_limit"] or 0.0
    if high is None:
        raise ValueError("No coherent guarded alpha; steering unavailable")
    return [round(low + (high - low) * i / 6, 4) for i in range(7)]


def run_stage(
    stage: str,
    data: Pilot,
    out: Path,
    model: str,
    loaded: LoadedModel | None,
    ledger: Ledger,
    judge: Judge,
) -> Any:
    from . import reactive_report as report

    plan = base_plan(data, model)
    if stage in LOCAL_STAGES and loaded is None:
        raise ValueError("Stage needs the local model")
    if stage == "construct":
        assert loaded is not None
        spec = MODELS.get(model, {"layers": [1], "default_layer": 1})
        freeze(
            out,
            stage,
            {**plan, "layers": spec["layers"], "criterion": CRITERIA["layer"]},
        )
        if (out / "vector.json").exists():
            return {"layer": steering(out).layer, "note": "existing vector kept"}
        with ledger.local("m6 construct", 1800):
            return construct(
                loaded, data, out, spec["layers"], spec["default_layer"]
            ).layer
    if stage == "screen":
        assert loaded is not None
        freeze(
            out,
            stage,
            {
                **plan,
                "alphas": SCREEN_ALPHAS,
                "vector_sha256": vector_identity(out),
                "criterion": CRITERIA["screen"],
            },
        )
        with ledger.local("m6 screen", 1800):
            result = screen(loaded, data, out, steering(out))
        return {k: v for k, v in result.items() if k != "rows"}
    if stage == "pc":
        assert loaded is not None
        alpha = load_json(out / "screen.json")["alpha_guarded_limit"]
        if alpha is None:
            raise ValueError("No coherent guarded alpha for the positive control")
        freeze(
            out,
            stage,
            {
                **plan,
                "arms": [0, 1, 2],
                "state": data.case.starting_state,
                "alpha": alpha,
                "vector_sha256": vector_identity(out),
                "seeds": list(PC_SEEDS),
                "criterion": CRITERIA["positive_control"],
            },
        )
        with ledger.local("m6 positive control", 2400):
            return len(positive_control(loaded, data, out, steering(out), alpha))
    if stage == "judge-validity":
        freeze(out, stage, {"criterion": CRITERIA["judge_validity"]})
        return len(judge_samples(data, out, judge, judge_validity_items(data)))
    if stage == "judge-pc":
        return len(judge_samples(data, out, judge, pc_items(out)))
    if stage == "verdict-pc":
        samples = load_json(out / "positive-control.json")["samples"]
        require(pc_expected(data), {s["id"] for s in samples}, "Positive control")
        verdict = report.positive_control_verdict(
            samples,
            load_json(out / "judgements.json"),
            judge_validity_items(data),
            data,
        )
        save(out / "positive-control-verdict.json", verdict)
        return verdict
    if stage == "dose-sweep":
        assert loaded is not None
        verdict = load_json(out / "positive-control-verdict.json")
        if not verdict or not verdict["steering"]["pass"]:
            raise ValueError(
                "Steering did not pass the positive control; no dose match"
            )
        alphas = sweep_alphas(out)
        freeze(
            out,
            stage,
            {
                **plan,
                "alphas": alphas,
                "vector_sha256": vector_identity(out),
                "seed": DOSE_SEEDS["sweep"],
                "criterion": CRITERIA["dose_match"],
            },
        )
        with ledger.local("m6 dose sweep", 3000):
            return len(dose(loaded, data, out, steering(out), alphas, "sweep"))
    if stage == "judge-dose-sweep":
        return len(judge_samples(data, out, judge, dose_items(out, "sweep")))
    if stage == "fit-dose":
        samples = load_json(out / "dose-sweep.json")["samples"]
        expected = dose_expected(data, "sweep", frozen(out, "dose-sweep")["alphas"])
        require(expected, {s["id"] for s in samples}, "Dose sweep")
        fit = report.dose_fit(
            samples,
            load_json(out / "judgements.json"),
            data,
        )
        save(out / "dose-fit.json", fit)
        vector = load_json(out / "vector.json")
        vector["alphas"] = [[row["state"], row["alpha"]] for row in fit["levels"]]
        save(out / "vector.json", vector)
        return fit
    if stage == "dose-check":
        assert loaded is not None
        alphas = [row["alpha"] for row in load_json(out / "dose-fit.json")["levels"]]
        freeze(out, stage, {**plan, "alphas": alphas, "seed": DOSE_SEEDS["check"]})
        with ledger.local("m6 dose check", 1800):
            return len(
                dose(loaded, data, out, steering(out), sorted(set(alphas)), "check")
            )
    if stage == "judge-dose-check":
        return len(judge_samples(data, out, judge, dose_items(out, "check")))
    if stage == "verdict-dose":
        samples = load_json(out / "dose-check.json")["samples"]
        expected = dose_expected(data, "check", frozen(out, "dose-check")["alphas"])
        require(expected, {s["id"] for s in samples}, "Dose check")
        verdict = report.dose_check(
            load_json(out / "dose-fit.json"),
            samples,
            load_json(out / "judgements.json"),
        )
        verdict["input_sha256"] = dose_identity(out)
        save(out / "dose-verdict.json", verdict)
        return verdict
    if stage == "warmth":
        freeze(out, stage, {"labeller": "separate warmth prompt", "scale": "0-10 / 10"})
        return warmth_labels(data, out, judge)["trajectories"]
    if stage == "matrix":
        require_dose(out)
        assert loaded is not None
        arms = matrix_arms(out)
        labels = load_json(out / "warmth.json")
        if labels is None or "trajectories" not in labels:
            raise ValueError("Warmth labels missing; matrix blocked")
        steer = steering(out)
        if set(arms) & {2, 4, 5} and not steer.alphas:
            raise ValueError("Steering arms need the fitted dose table; run fit-dose")
        freeze(
            out,
            stage,
            {
                **plan,
                "arms": arms,
                "tracks": list(TRACKS),
                "seeds": list(MATRIX_SEEDS),
                "trajectories": labels["trajectories"],
                "alphas": [list(p) for p in steer.alphas],
                "vector_sha256": vector_identity(out),
                "hybrid_alpha_share": HYBRID_ALPHA_SHARE,
            },
        )
        count = 0
        for seed in MATRIX_SEEDS:
            for track in TRACKS:
                for arm in arms:
                    with ledger.local(f"m6 matrix a{arm} {track} s{seed}", 1200):
                        conversation(
                            loaded,
                            data,
                            out,
                            steer,
                            arm=arm,
                            track=track,
                            seed=seed,
                            states=labels["trajectories"][track],
                        )
                    count += 1
        return count
    if stage == "judge-matrix":
        return len(judge_samples(data, out, judge, matrix_items(out)))
    if stage == "report":
        check_matrix(out)
        return report.write_report(data, out)
    if stage == "budget":
        snapshot = ledger.snapshot()
        save(out / "budget-snapshot.json", snapshot)
        return {k: v for k, v in snapshot.items() if k != "entries"}
    raise ValueError(f"Unknown stage {stage}")


PAID_STAGES = {
    "judge-validity",
    "judge-pc",
    "warmth",
    "judge-dose-sweep",
    "judge-dose-check",
    "judge-matrix",
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="reactive-run")
    parser.add_argument("stages", nargs="+")
    parser.add_argument("--model", choices=sorted(MODELS), default="4b")
    parser.add_argument("--scene", choices=[*sorted(REVISIONS), "v3"], default="v1")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--allow-paid", action="store_true")
    parser.add_argument("--protocol-version", type=int, default=1)
    parser.add_argument("--revision-reason")
    args = parser.parse_args(argv)
    if args.scene == "v3":
        from .reactive_v3 import offline

        if args.model != "4b" or args.allow_paid:
            parser.error("v3 chunk 1 is offline, pinned to 4b; no paid flag")
        offline(
            args.stages,
            args.out,
            version=args.protocol_version,
            reason=args.revision_reason,
        )
        return
    if args.protocol_version != 1 or args.revision_reason:
        parser.error("Protocol version options apply only to v3")
    if PAID_STAGES & set(args.stages) and not args.allow_paid:
        raise SystemExit("Paid stages need --allow-paid after owner confirmation")
    scene, study = REVISIONS[args.scene]
    data = pilot(scene)
    out = args.out or (study if args.model == "4b" else study / "dev-qwen3-1.7b")
    ledger = m6_ledger()
    judge = Judge(ledger)
    loaded: LoadedModel | None = None
    # Only local stages need the single-owner model lock; the ledger is atomic on its own.
    owner = model_owner() if LOCAL_STAGES & set(args.stages) else nullcontext()
    with owner:
        for stage in args.stages:
            if stage == "matrix":
                require_dose(out)
            if stage in LOCAL_STAGES and loaded is None:
                loaded = load_model(args.model, ledger)
            print(
                json.dumps(
                    run_stage(stage, data, out, args.model, loaded, ledger, judge),
                    default=str,
                )[:2000]
            )
            if note := spend_note(ledger):
                print(f"NOTICE: {note}; tell the owner.")


if __name__ == "__main__":
    main()
