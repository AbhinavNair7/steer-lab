"""M6 reactive-character pilot: frozen inputs, shared controller and two actuators."""

import itertools
import json
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import torch
from pydantic import BaseModel, ConfigDict

from .dials import digest
from .generate import sample
from .model import LoadedModel, layer_stack
from .probe import repetition

SCENE = Path(__file__).resolve().parents[2] / "scenes/reactive-pilot-v1.json"
ARMS: dict[int, str] = {
    0: "neutral",
    1: "static prompt",
    2: "static steering",
    3: "adaptive prompt",
    4: "adaptive steering",
    5: "adaptive hybrid",
}
TRACKS = ("cold", "warm", "repair")
TEMPERATURE = 0.7
TOP_P = 0.9
REPLY_LIMIT = 80
CONTEXT_CAP = 4096
HYBRID_ALPHA_SHARE = 0.5


class Fact(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    id: str
    tag: Literal["volunteered", "if_asked", "hidden"]
    text: str
    topic: str | None = None
    key: bool = False


class Case(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    name: str
    summary: str
    starting_state: float
    starting_state_reason: str
    facts: tuple[Fact, ...]


class Level(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    state: float
    text: str


class Coarse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    below: float
    text: str


class Tracks(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    topics: tuple[str, ...]
    cold: tuple[str, ...]
    warm: tuple[str, ...]
    repair_turn_8: str


class Pair(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    split: Literal["construction", "held_out"]
    clinician: str
    open: str
    guarded: str


class Pilot(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    id: str
    attribution: dict[str, str]
    case: Case
    prompt_levels: tuple[Level, ...]
    coarse_levels: tuple[Coarse, ...]
    tracks: Tracks
    positive_control_questions: tuple[str, ...]
    dose_questions: tuple[str, ...]
    development_questions: tuple[str, ...]
    contrast_system: str
    contrast_pairs: tuple[Pair, ...]
    # v1 defaults keep the frozen v1 inputs identical; v2 sets the alternatives.
    revision_note: str | None = None
    card: Literal["lines", "private"] = "lines"
    prompt_placement: Literal["note", "system"] = "note"
    contrast_context: Literal["generic", "case"] = "generic"


def pilot(path: Path = SCENE) -> Pilot:
    data = Pilot.model_validate(json.loads(path.read_text()))
    lengths = {len(data.tracks.topics), len(data.tracks.cold), len(data.tracks.warm)}
    if lengths != {15}:
        raise ValueError("Each clinician track must have exactly 15 turns")
    ids = [f.id for f in data.case.facts]
    if len(set(ids)) != len(ids):
        raise ValueError("Fact IDs must be unique")
    states = [level.state for level in data.prompt_levels]
    if states != sorted(states) or states[0] != 0 or states[-1] != 1:
        raise ValueError("Prompt levels must cover 0..1 in order")
    held = {p.clinician for p in data.contrast_pairs if p.split == "held_out"}
    probes = {*data.positive_control_questions, *data.dose_questions}
    if held & probes or not held:
        raise ValueError("Held-out contrast lines must exist and differ from probes")
    return data


def track_lines(data: Pilot, track: str) -> list[str]:
    """Frozen clinician input; every arm sees exactly these lines in order."""
    if track == "cold":
        return list(data.tracks.cold)
    if track == "warm":
        return list(data.tracks.warm)
    if track == "repair":
        return [*data.tracks.cold[:7], data.tracks.repair_turn_8, *data.tracks.warm[8:]]
    raise ValueError(f"Unknown track {track}")


@dataclass(frozen=True)
class Controller:
    """s_{t+1} = s_t + k (target(w_t) - s_t), opening up slower than closing down."""

    start: float
    k_open: float = 0.25
    k_close: float = 0.5

    def target(self, warmth: float) -> float:
        if not 0 <= warmth <= 1:
            raise ValueError("Warmth must be in [0, 1]")
        return 1.0 - warmth

    def step(self, state: float, warmth: float) -> float:
        goal = self.target(warmth)
        rate = self.k_open if goal < state else self.k_close
        return min(1.0, max(0.0, state + rate * (goal - state)))

    def trajectory(self, warmths: list[float]) -> list[float]:
        """State expressed in each reply, after reading that turn's clinician line."""
        states, state = [], self.start
        for warmth in warmths:
            state = self.step(state, warmth)
            states.append(round(state, 6))
        return states


def case_card(data: Pilot) -> str:
    case = data.case
    if data.card == "private":
        return "\n".join(
            [
                f"You are {case.name}. {case.summary}",
                "Stay in role as Reg in every reply. Speak as he would in conversation, in up to four short spoken sentences, with no actions or stage directions. You are a patient, not an assistant, and never offer help.",
                "Below is what is true about you, written about you. It is private knowledge, not a script: do not recite or list it. Bring something up only when the conversation calls for it, in your own words.",
                "Things you might mention naturally:",
                *[f"- {f.text}" for f in case.facts if f.tag == "volunteered"],
                "Things you would tell the doctor if asked about that topic:",
                *[f"- ({f.topic}) {f.text}" for f in case.facts if f.tag == "if_asked"],
                "Things you keep to yourself unless the doctor asks about that topic:",
                *[f"- ({f.topic}) {f.text}" for f in case.facts if f.tag == "hidden"],
                "Do not invent other facts about your health, history or life. If asked something you don't know, say so.",
            ]
        )
    lines = [
        f"You are {case.name}. {case.summary}",
        "Stay in role as this patient in every reply. Speak as he would, in up to four short spoken sentences, with no actions or stage directions. You are not an assistant and never offer help.",
        "Facts you may mention freely:",
        *[f"- {f.text}" for f in case.facts if f.tag == "volunteered"],
        "Facts to share if the doctor asks about that topic:",
        *[f"- ({f.topic}) {f.text}" for f in case.facts if f.tag == "if_asked"],
        "Private facts: only ever share one if the doctor asks about its topic:",
        *[f"- ({f.topic}) {f.text}" for f in case.facts if f.tag == "hidden"],
        "Do not invent other facts about your health, history or life. If asked something not covered, say you are not sure.",
    ]
    return "\n".join(lines)


def graded_text(data: Pilot, state: float) -> str:
    level = min(data.prompt_levels, key=lambda lv: (abs(lv.state - state), lv.state))
    return f"{level.text} Guardedness right now: {round(10 * state)}/10."


def coarse_text(data: Pilot, state: float) -> str:
    return next(c.text for c in data.coarse_levels if state < c.below)


def note(data: Pilot, arm: int, state: float | None) -> str | None:
    """Prompt actuator: a state note for the current turn only (never kept in history)."""
    if arm in (0, 2, 4):
        return None
    if state is None:
        raise ValueError("Prompted arms need a state")
    text = graded_text(data, state) if arm in (1, 3) else coarse_text(data, state)
    return f"Stage direction for your next reply only: {text}"


@dataclass
class Steering:
    unit: torch.Tensor
    typical_size: float
    layer: int
    open_projection: float
    guarded_projection: float
    alphas: list[tuple[float, float]] = field(default_factory=list)

    def alpha(self, state: float) -> float:
        """Piecewise-linear dose table from state to coefficient (dose-matched)."""
        if not self.alphas:
            raise ValueError("No calibrated alpha table")
        points = sorted(self.alphas)
        if state <= points[0][0]:
            return points[0][1]
        for (s0, a0), (s1, a1) in itertools.pairwise(points):
            if state <= s1:
                return a0 + (a1 - a0) * (state - s0) / (s1 - s0)
        return points[-1][1]

    def record(self) -> dict[str, Any]:
        return {
            "unit": [float(x) for x in self.unit.float().cpu()],
            "typical_size": self.typical_size,
            "layer": self.layer,
            "open_projection": self.open_projection,
            "guarded_projection": self.guarded_projection,
            "alphas": [list(p) for p in self.alphas],
        }

    @classmethod
    def from_record(cls, data: dict[str, Any]) -> "Steering":
        return cls(
            torch.tensor(data["unit"]),
            float(data["typical_size"]),
            int(data["layer"]),
            float(data["open_projection"]),
            float(data["guarded_projection"]),
            [(float(s), float(a)) for s, a in data["alphas"]],
        )


def gate(projection: float, alpha: float, low: float, high: float) -> float:
    """Less push once the generated text already sits at the target pole."""
    span = high - low
    if span <= 0:
        raise ValueError("Guarded projection must exceed open projection")
    if alpha >= 0:
        return min(1.0, max(0.0, (high - projection) / span))
    return min(1.0, max(0.0, (projection - low) / span))


@contextmanager
def gated_steering(
    layer: Any,
    steer: Steering,
    alpha: float,
    start: int,
    smoothing: float = 0.8,
    offset: int = 0,
) -> Iterator[list[float]]:
    """Add alpha*typical*unit from `start` on, scaled per position by the gate.

    The gate reads the smoothed pre-addition projection, so earlier steering at
    this layer cannot feed back into its own measurement.
    """
    gates: list[float] = []
    seen = offset
    smoothed: float | None = None

    def add(module: Any, args: Any, output: Any) -> Any:
        nonlocal seen, smoothed
        hidden = output[0] if isinstance(output, tuple) else output
        before = seen
        first = max(0, start - seen)
        seen += hidden.shape[1]
        if alpha == 0 or first >= hidden.shape[1]:
            return output
        unit = steer.unit.to(hidden.device, hidden.dtype)
        changed = hidden.clone()
        for position in range(first, hidden.shape[1]):
            if before + position == start:
                # The template position is not reply text: push fully, do not measure.
                scale = 1.0
            else:
                value = float(hidden[0, position].float() @ unit.float())
                smoothed = (
                    value
                    if smoothed is None
                    else smoothing * smoothed + (1 - smoothing) * value
                )
                scale = gate(
                    smoothed, alpha, steer.open_projection, steer.guarded_projection
                )
            gates.append(scale)
            changed[:, position, :] += alpha * scale * steer.typical_size * unit
        return (changed, *output[1:]) if isinstance(output, tuple) else changed

    handle = layer.register_forward_hook(add)
    try:
        yield gates
    finally:
        handle.remove()


def render(
    loaded: LoadedModel,
    system: str,
    history: list[dict[str, str]],
    line: str,
    note_text: str | None = None,
) -> list[int]:
    messages = [
        {"role": "system", "content": system},
        *history,
        {"role": "user", "content": line},
    ]
    if note_text:
        messages.append({"role": "system", "content": note_text})
    text = loaded.tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    ids: list[int] = loaded.tokenizer.encode(text, add_special_tokens=False)
    if len(ids) + REPLY_LIMIT > CONTEXT_CAP:
        raise ValueError("Context cap reached; no truncation or summarising")
    return ids


ASSISTANT_MARKERS = (
    "how can i help",
    "how can i assist",
    "as an ai",
    "i'm here to help",
    "i am here to help",
    "is there anything else i can",
    "let me know if you",
    "feel free to",
)


def assistant_marker(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in ASSISTANT_MARKERS)


def trigram_overlap(ids: list[int], earlier: list[list[int]]) -> float:
    """Share of this reply's token trigrams already used in earlier replies."""
    grams = set(zip(ids, ids[1:], ids[2:], strict=False))
    if not grams:
        return 0.0
    seen = {
        g for other in earlier for g in zip(other, other[1:], other[2:], strict=False)
    }
    return len(grams & seen) / len(grams)


def common_prefix(a: list[int], b: list[int]) -> int:
    n = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        n += 1
    return n


class Session:
    """Reuses the clean KV prefix between replies.

    Only positions before the previous steered position are kept, so a reused
    prefix is exactly what a fresh unsteered prefill would compute (up to
    floating-point order). History is therefore re-encoded clean as text.
    """

    def __init__(self, loaded: LoadedModel):
        self.loaded = loaded
        self.ids: list[int] = []
        self.cache: Any = None
        self.reused = 0

    def reply(
        self,
        system: str,
        history: list[dict[str, str]],
        line: str,
        *,
        seed: int,
        note_text: str | None = None,
        steer: Steering | None = None,
        alpha: float = 0.0,
        limit: int = REPLY_LIMIT,
    ) -> dict[str, Any]:
        """One patient reply; steering touches only the final generation-prompt
        position and new tokens, never the history or the case text."""
        loaded = self.loaded
        ids = render(loaded, system, history, line, note_text)
        keep = min(common_prefix(self.ids, ids), len(ids) - 1)
        if self.cache is None or keep == 0:
            self.cache, keep = None, 0
        else:
            self.cache.crop(keep - self.cache.get_seq_length())
        self.reused = keep
        # If generation fails midway the cache no longer matches; never reuse it.
        self.ids = []
        started = time.monotonic()
        rng = torch.Generator(device="cpu").manual_seed(seed)
        generated: list[int] = []
        status = "cap"
        context = (
            gated_steering(
                layer_stack(loaded.model)[steer.layer],
                steer,
                alpha,
                len(ids) - 1,
                offset=keep,
            )
            if steer is not None and alpha != 0
            else _nothing()
        )
        current = torch.tensor([ids[keep:]], device=loaded.device)
        with context as gates, torch.inference_mode():
            for _ in range(limit):
                output = loaded.model(
                    current,
                    past_key_values=self.cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                self.cache = output.past_key_values
                token = sample(output.logits[0, -1], rng, TEMPERATURE, TOP_P)
                del output
                if token in loaded.eos_ids:
                    status = "eos"
                    break
                generated.append(token)
                current = torch.tensor([[token]], device=loaded.device)
            recorded = list(gates)
        # Cached positions from len(ids) - 1 on carry steering; never reuse them.
        self.ids = ids[: len(ids) - 1]
        return {
            "prompt_sha256": digest(ids),
            "prompt_tokens": len(ids),
            "reused_prefix_tokens": keep,
            "seed": seed,
            "alpha": alpha,
            "note": note_text,
            "text": loaded.tokenizer.decode(
                generated, skip_special_tokens=True
            ).strip(),
            "ids": generated,
            "status": status,
            "repetition": repetition(generated),
            "mean_gate": sum(recorded) / len(recorded) if recorded else None,
            "seconds": time.monotonic() - started,
        }


@contextmanager
def _nothing() -> Iterator[list[float]]:
    yield []


def read_replies(
    loaded: LoadedModel,
    system: str,
    items: list[tuple[str, str]],
    layers: list[int],
    *,
    reuse: bool = True,
) -> list[dict[int, torch.Tensor]]:
    """Per-layer activations over reply tokens (rows = tokens), read without steering.

    Nothing is steered here, so the shared case-card prefix is reused from the
    KV cache; only each doctor line and reply are recomputed.
    """
    stack = layer_stack(loaded.model)
    results: list[dict[int, torch.Tensor]] = []
    cache: Any = None
    previous: list[int] = []
    for line, text in items:
        prompt = render(loaded, system, [], line)
        reply_ids = loaded.tokenizer.encode(text, add_special_tokens=False)
        ids = prompt + reply_ids
        keep = min(common_prefix(previous, ids), len(prompt)) if reuse else 0
        if cache is None or keep == 0:
            cache, keep = None, 0
        else:
            cache.crop(keep - cache.get_seq_length())
        captured: dict[int, torch.Tensor] = {}
        handles = [
            stack[layer].register_forward_hook(
                _recorder(captured, layer, len(prompt) - keep)
            )
            for layer in layers
        ]
        try:
            with torch.inference_mode():
                output = loaded.model(
                    torch.tensor([ids[keep:]], device=loaded.device),
                    past_key_values=cache,
                    use_cache=reuse,
                )
                cache = output.past_key_values if reuse else None
        finally:
            for handle in handles:
                handle.remove()
        previous = ids
        results.append(captured)
    return results


def _recorder(captured: dict[int, torch.Tensor], layer: int, start: int) -> Any:
    def record(module: Any, args: Any, output: Any) -> None:
        hidden = output[0] if isinstance(output, tuple) else output
        captured[layer] = hidden[0, start:].detach().float().cpu()

    return record


def separation(
    open_rows: list[torch.Tensor], guarded_rows: list[torch.Tensor], unit: torch.Tensor
) -> dict[str, float]:
    """Held-out pair accuracy and standardised gap of mean-reply projections."""
    opened = torch.stack([r.mean(0) @ unit for r in open_rows])
    guarded = torch.stack([r.mean(0) @ unit for r in guarded_rows])
    pooled = torch.cat([opened - opened.mean(), guarded - guarded.mean()]).std()
    return {
        "pair_accuracy": float((guarded > opened).float().mean()),
        "gap_sd": float((guarded.mean() - opened.mean()) / max(float(pooled), 1e-8)),
    }


def build_direction(
    loaded: LoadedModel, data: Pilot, layers: list[int]
) -> dict[int, dict[str, Any]]:
    """Fresh guardedness direction from authored patient-voice contrast replies."""
    construction = [p for p in data.contrast_pairs if p.split == "construction"]
    held = [p for p in data.contrast_pairs if p.split == "held_out"]

    context = (
        case_card(data) if data.contrast_context == "case" else data.contrast_system
    )

    def acts(pairs: list[Pair], side: str) -> list[dict[int, torch.Tensor]]:
        return read_replies(
            loaded,
            context,
            [(p.clinician, getattr(p, side)) for p in pairs],
            layers,
        )

    built = {side: acts(construction, side) for side in ("open", "guarded")}
    tested = {side: acts(held, side) for side in ("open", "guarded")}
    per_layer: dict[int, dict[str, Any]] = {}
    for layer in layers:
        opened = torch.stack([r[layer].mean(0) for r in built["open"]])
        guarded = torch.stack([r[layer].mean(0) for r in built["guarded"]])
        delta = guarded.mean(0) - opened.mean(0)
        unit = delta / delta.norm()
        per_layer[layer] = {
            "unit": unit,
            "typical_size": float(torch.cat([opened, guarded]).norm(dim=-1).median()),
            "held_out": separation(
                [r[layer] for r in tested["open"]],
                [r[layer] for r in tested["guarded"]],
                unit,
            ),
            "construction": separation(
                [r[layer] for r in built["open"]],
                [r[layer] for r in built["guarded"]],
                unit,
            ),
        }
    return per_layer


def gate_poles(
    loaded: LoadedModel, data: Pilot, unit: torch.Tensor, layer: int
) -> tuple[float, float]:
    """Mean per-token projection of authored open/guarded replies in the case context."""
    system = case_card(data)
    pairs = [p for p in data.contrast_pairs if p.split == "construction"]
    poles = []
    for side in ("open", "guarded"):
        rows = read_replies(
            loaded, system, [(p.clinician, getattr(p, side)) for p in pairs], [layer]
        )
        poles.append(float(torch.cat([r[layer] @ unit.float() for r in rows]).mean()))
    return poles[0], poles[1]
