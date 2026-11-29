"""Single-owner engine session with scoped interventions and clean reply measurements."""

import threading
import time
from collections import deque
from collections.abc import Callable, Generator
from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import Any, Literal

import torch

from .attention import emphasis, line_shares
from .conversation import Context, Turn, render_context, sentences
from .dials import CalibratedDial
from .generate import tokens
from .model import LoadedModel, layer_stack
from .probe import read, repetition
from .protocol import (
    ContextEvent,
    Controls,
    DialState,
    Done,
    FactRevealed,
    Line,
    Message,
    Rail,
    Reading,
    Ready,
    ReplyMetrics,
    Rewind,
    Say,
    SentenceRail,
    Stats,
    TokenEvent,
)
from .scenes import Scene, reveals
from .steer import steering


class SessionError(ValueError):
    """Safe, user-facing validation failure before model execution."""


@dataclass
class Reply:
    id: str
    command: Say
    context: Context
    ids: list[int]
    attention: list[dict[str, float]] = field(default_factory=list)


class Session:
    def __init__(
        self,
        loaded: LoadedModel,
        scene: Scene,
        dials: dict[str, CalibratedDial],
        gates: dict[str, Any],
        limitations: list[str] | None = None,
    ) -> None:
        self.loaded, self.scene, self.dials, self.gates = loaded, scene, dials, gates
        self.limitations = limitations or []
        self.case = scene.cases[0]
        self.history: list[Turn] = []
        self.values: dict[str, float] = {}
        self.weights: dict[str, float] = {}
        self.last_reply: Reply | None = None
        self.replies: dict[str, Reply] = {}
        self.next_id = 0
        self.active = False
        self.mode: Literal["case", "text"] = "case"

    @property
    def capabilities(self) -> list[str]:
        names = ["generation", "rewind", "reply_metrics"]
        if any(d.enabled for d in self.dials.values()):
            names.append("dials")
        if self.gates.get("S3", {}).get("pass"):
            names.append("rail")
        if self.gates.get("S4", {}).get("pass"):
            names.append("emphasis")
        reading_gate = self.gates.get("S5", {})
        if reading_gate.get("pass") and reading_gate.get("dial_id") in self.dials:
            names.append("sentence_readings:" + reading_gate["dial_id"])
        return names

    def dial_states(self) -> list[DialState]:
        return [
            DialState(
                id=d.id,
                negative=d.negative,
                positive=d.positive,
                value=self.values.get(d.id, 0),
                enabled=d.enabled,
                status=d.status,
            )
            for d in self.dials.values()
        ]

    def start(
        self,
        scene_id: str | None,
        case_id: str | None,
        mode: Literal["case", "text"] = "case",
    ) -> Ready:
        if mode == "text" and (scene_id is not None or case_id is not None):
            raise SessionError("Text mode does not accept a case or scene")
        if scene_id is not None and scene_id != self.scene.id:
            raise SessionError("Unknown scene")
        case = next(
            (c for c in self.scene.cases if case_id is None or c.id == case_id), None
        )
        if case is None:
            raise SessionError("Unknown case")
        self.case = case
        self.mode = mode
        self.history.clear()
        self.weights.clear()
        self.last_reply = None
        self.replies.clear()
        self.next_id = 0
        self.values = {
            name: case.starting_dials.get(name, 0)
            if dial.enabled and mode == "case"
            else 0.0
            for name, dial in self.dials.items()
        }
        self.active = True
        return Ready(
            model=self.loaded.model_id,
            device=self.loaded.device,
            mode=mode,
            case_id=case.id if mode == "case" else "text",
            lines=[
                Line(id=f"sheet:{f.id}", text=f.text, disclosure=f.disclosure)
                for f in (case.facts if mode == "case" else [])
            ],
            dials=self.dial_states(),
            capabilities=self.capabilities,
            limitations=self.limitations,
        )

    def controls(self) -> Controls:
        return Controls(dials=self.dial_states(), emphasis=dict(self.weights))

    def set_dials(self, values: dict[str, float]) -> Controls:
        if (
            not self.active
            or not values
            or any(
                name not in self.dials or not self.dials[name].enabled
                for name in values
            )
        ):
            raise SessionError("Unknown or unavailable dial")
        if self.mode == "text" and any(
            value != 0 and (name != "anxiety" or value != 1)
            for name, value in values.items()
        ):
            raise SessionError("Text mode permits only anxiety off or experimental on")
        if any(not -1 <= value <= 1 for value in values.values()):
            raise SessionError("Dial values must be finite and in [-1, 1]")
        self.values.update(values)
        return self.controls()

    def set_emphasis(self, line: str, weight: float) -> Controls:
        if not self.active or "emphasis" not in self.capabilities:
            raise SessionError("Emphasis has not passed its gate")
        context = render_context(
            self.loaded,
            self.scene,
            self.case,
            self.history,
            text_mode=self.mode == "text",
        )
        if line not in context.spans or not 0.25 <= weight <= 4:
            raise SessionError("Unknown line or invalid weight")
        if weight == 1:
            self.weights.pop(line, None)
        else:
            self.weights[line] = weight
        return self.controls()

    def _generated_lines(self, reply: Reply) -> tuple[list[Line], dict[str, list[int]]]:
        text = self.loaded.tokenizer.decode(reply.ids, skip_special_tokens=True)
        ends = [
            len(
                self.loaded.tokenizer.decode(
                    reply.ids[: i + 1], skip_special_tokens=True
                )
            )
            for i in range(len(reply.ids))
        ]
        lines, spans = [], {}
        previous = 0
        offset = reply.context.ids.shape[1]
        for number, (a, b) in enumerate(sentences(text)):
            first = max(
                previous, next((i for i, end in enumerate(ends) if end > a), len(ends))
            )
            last = next((i + 1 for i, end in enumerate(ends) if end >= b), len(ends))
            if last <= first:
                continue
            previous = last
            line = Line(
                id=f"{reply.id}:s{number}",
                text=text[a:b].strip(),
                speaker="assistant",
                token_start=offset + first,
                token_end=offset + last,
            )
            lines.append(line)
            spans[line.id] = list(range(offset + first, offset + last))
        return lines, spans

    def _rewind_target(self, command: Rewind) -> Reply:
        if not self.replies:
            raise SessionError("No reply to rewind")
        candidates = [
            reply
            for reply in self.replies.values()
            if reply.context.ids.shape[1]
            <= command.token
            <= reply.context.ids.shape[1] + len(reply.ids)
        ]
        if command.reply_id is not None:
            selected = self.replies.get(command.reply_id)
            if selected is None:
                raise SessionError("Unknown or discarded reply")
        elif self.last_reply is not None and any(
            reply.id == self.last_reply.id for reply in candidates
        ):
            # Preserve token-only rerolls when template transformations make ranges overlap.
            selected = self.last_reply
        elif len(candidates) == 1:
            selected = candidates[0]
        elif len(candidates) > 1:
            raise SessionError("Ambiguous token position; specify reply_id")
        else:
            raise SessionError("Rewind must stay within a recorded reply")
        if not any(reply.id == selected.id for reply in candidates):
            raise SessionError("Token position is outside the selected reply")
        return selected

    def generate(
        self,
        command: Say | Rewind,
        stop: threading.Event,
        emit: Callable[[Message], None],
    ) -> Done:
        if not self.active:
            raise SessionError("Start a session first")
        if isinstance(command, Say):
            if not command.text.strip():
                raise SessionError("Enter some text before generating")
            user = Turn(f"turn{self.next_id}", "user", command.text, [])
            context = render_context(
                self.loaded,
                self.scene,
                self.case,
                [*self.history, user],
                text_mode=self.mode == "text",
            )
            current = Reply(f"turn{self.next_id + 1}", command, context, [])
            history = [*self.history, user]
            next_id = self.next_id + 2
        else:
            old = self._rewind_target(command)
            keep = command.token - old.context.ids.shape[1]
            current = Reply(
                old.id, old.command, old.context, old.ids[:keep], old.attention[:keep]
            )
            context = current.context
            position = next(
                i for i, turn in enumerate(self.history) if turn.id == old.id
            )
            history = self.history[:position]
            next_id = self.next_id
        if context.ids.shape[1] + current.command.limit > 1024:
            raise SessionError(
                "Input plus reply exceeds 1024 tokens; shorten the input or start a new session"
            )
        started = time.perf_counter()
        first: float | None = None
        initial = len(current.ids)
        prompt = context.ids
        if current.ids:
            prompt = torch.cat(
                [prompt, torch.tensor([current.ids], device=self.loaded.device)], dim=1
            )
        retained_lines, retained_spans = self._generated_lines(current)
        intervention_spans = {**context.spans, **retained_spans}
        retained_weights = {
            line: weight
            for line, weight in self.weights.items()
            if line in intervention_spans
        }
        emit(
            ContextEvent(
                lines=[*context.lines, *retained_lines], context_tokens=prompt.shape[1]
            )
        )
        layers = layer_stack(self.loaded.model)
        rail_enabled = "rail" in self.capabilities
        raw_band = (
            self.gates.get("S3", {}).get("selected_band") if rail_enabled else None
        )
        band = tuple(raw_band) if raw_band else None
        window: deque[dict[str, float]] = deque(maxlen=8)
        with ExitStack() as stack:
            for name, dial in self.dials.items():
                if dial.enabled and self.values.get(name, 0):
                    stack.enter_context(
                        steering(
                            layers[dial.direction.layer],
                            dial.direction.unit,
                            dial.amount(self.values[name]),
                            context.ids.shape[1],
                        )
                    )
            emphasis_band = self.gates.get("S4", {}).get("band", (0, len(layers)))
            for line_id, weight in self.weights.items():
                if line_id in intervention_spans:
                    stack.enter_context(
                        emphasis(
                            list(layers)[emphasis_band[0] : emphasis_band[1]],
                            intervention_spans[line_id],
                            weight,
                        )
                    )
            iterator = tokens(
                self.loaded.model,
                prompt,
                seed=current.command.seed,
                limit=current.command.limit - initial,
                eos=self.loaded.eos_ids,
                capture=rail_enabled,
                band=band,
            )
            try:
                while not stop.is_set():
                    token = next(iterator, None)
                    if token is None or stop.is_set():
                        break
                    current.ids.append(token.id)
                    if first is None:
                        first = time.perf_counter()
                    text = self.loaded.tokenizer.decode(
                        current.ids, skip_special_tokens=True
                    )
                    emit(
                        TokenEvent(
                            text=text,
                            index=len(current.ids),
                            position=context.ids.shape[1] + len(current.ids) - 1,
                            reply_id=current.id,
                        )
                    )
                    if token.attention is not None:
                        _, generated_spans = self._generated_lines(current)
                        special = context.special | {
                            context.ids.shape[1] + i
                            for i, token_id in enumerate(current.ids)
                            if token_id in self.loaded.tokenizer.all_special_ids
                        }
                        window.append(
                            line_shares(
                                token.attention,
                                {**context.spans, **generated_spans},
                                special,
                            )
                        )
                        current.attention.append(window[-1])
                        keys = {key for row in window for key in row}
                        emit(
                            Rail(
                                shares={
                                    key: sum(row.get(key, 0) for row in window)
                                    / len(window)
                                    for key in keys
                                }
                            )
                        )
            finally:
                if isinstance(iterator, Generator):
                    iterator.close()
        elapsed = time.perf_counter() - started
        text = self.loaded.tokenizer.decode(current.ids, skip_special_tokens=True)
        lines, _ = self._generated_lines(current)
        emit(
            ContextEvent(
                lines=[*context.lines, *lines],
                context_tokens=context.ids.shape[1] + len(current.ids),
            )
        )
        for line in lines:
            assert line.token_start is not None and line.token_end is not None
            samples = current.attention[
                line.token_start - context.ids.shape[1] : line.token_end
                - context.ids.shape[1]
            ]
            if samples:
                keys = {key for sample in samples for key in sample}
                emit(
                    SentenceRail(
                        line_id=line.id,
                        measured_tokens=len(samples),
                        shares={
                            key: sum(sample.get(key, 0) for sample in samples)
                            / len(samples)
                            for key in keys
                        },
                    )
                )
        nll = None
        if current.ids:
            full = torch.cat(
                [context.ids, torch.tensor([current.ids], device=self.loaded.device)],
                dim=1,
            )
            _, nll = read(
                self.loaded.model, layers[len(layers) // 2], full, context.ids.shape[1]
            )
            reading_dial = self.gates.get("S5", {}).get("dial_id")
            if (
                reading_dial
                and "sentence_readings:" + reading_dial in self.capabilities
            ):
                direction = self.dials[reading_dial].direction
                for line in lines:
                    assert line.token_start is not None and line.token_end is not None
                    activation, _ = read(
                        self.loaded.model,
                        layers[direction.layer],
                        full[:, : line.token_end],
                        line.token_start,
                    )
                    emit(
                        Reading(
                            speaker="assistant",
                            sentence=line.text,
                            line_id=line.id,
                            values={reading_dial: direction.zscore(activation)},
                        )
                    )
        repeated = repetition(current.ids)
        emit(
            ReplyMetrics(
                reply_id=current.id,
                nll=nll,
                repetition=repeated,
                repetition_exceeded=repeated > 0.2,
                measured_tokens=len(current.ids),
            )
        )
        for fact in self.case.facts if self.mode == "case" else []:
            if reveals(text, fact):
                emit(FactRevealed(id=f"sheet:{fact.id}"))
        emit(
            Stats(
                tokens_per_second=(len(current.ids) - initial) / max(elapsed, 1e-9),
                first_token_ms=(first - started) * 1000 if first is not None else None,
                context_tokens=prompt.shape[1],
                generated_tokens=len(current.ids) - initial,
                model=self.loaded.model_id,
                device=self.loaded.device,
            )
        )
        self.history = [
            *history,
            Turn(current.id, "assistant", text, list(current.ids)),
        ]
        retained_reply_ids = {turn.id for turn in history if turn.role == "assistant"}
        discarded = [
            reply_id
            for reply_id in self.replies
            if reply_id not in retained_reply_ids and reply_id != current.id
        ]
        self.replies = {
            reply_id: reply
            for reply_id, reply in self.replies.items()
            if reply_id in retained_reply_ids
        }
        self.replies[current.id] = current
        weights_changed = self.weights != retained_weights
        self.weights = retained_weights
        self.last_reply, self.next_id = current, next_id
        if weights_changed:
            emit(self.controls())
        return Done(
            text=text,
            stopped=stop.is_set(),
            capped=not stop.is_set() and len(current.ids) >= current.command.limit,
            reply_id=current.id,
            reply_start=context.ids.shape[1],
            reply_tokens=len(current.ids),
            discarded_reply_ids=discarded,
        )
