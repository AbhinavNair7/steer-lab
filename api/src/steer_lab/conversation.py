"""Addressable rendered context; token identities survive a reply rewind."""

import re
from dataclasses import dataclass
from typing import Any

import torch

from .model import LoadedModel
from .protocol import Line
from .scenes import Case, Scene


@dataclass
class Turn:
    id: str
    role: str
    text: str
    ids: list[int]


@dataclass
class Context:
    ids: torch.Tensor
    lines: list[Line]
    spans: dict[str, list[int]]
    special: set[int]


def sentences(text: str) -> list[tuple[int, int]]:
    return [
        (m.start(), m.end())
        for m in re.finditer(r"[^.!?]+[.!?]*", text)
        if m.group().strip()
    ]


def message_span(
    tokenizer: Any, messages: list[dict[str, str]], index: int, rendered: str
) -> tuple[int, int] | None:
    """Locate a body against a marker-rendered frame, without altering the prompt.

    Source-text searches can hit role delimiters. Templates may also remove source
    text (Qwen drops historical reasoning), so verify the entire surrounding frame.
    """
    marker = next(
        (chr(n) for n in range(0xE000, 0xF900) if chr(n) not in rendered), None
    )
    if marker is None:
        return None
    marked = [dict(message) for message in messages]
    marked[index]["content"] = marker
    probe: str = tokenizer.apply_chat_template(
        marked, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    if probe.count(marker) != 1:
        return None
    before, after = probe.split(marker)
    start, end = len(before), len(rendered) - len(after)
    if start > end or before + rendered[start:end] + after != rendered:
        return None
    return start, end


def retained_blocks(source: str, rendered: str) -> list[tuple[int, int, int]]:
    # Prefer an exact suffix: reasoning may repeat the final answer verbatim, and
    # generic sequence alignment could otherwise attribute that answer to reasoning.
    if not rendered:
        return []
    if source.endswith(rendered):
        return [(len(source) - len(rendered), 0, len(rendered))]
    # Templates may also trim whitespace. Do not guess character correspondences
    # through other transformations: repeated text could map back to removed reasoning.
    body = rendered.strip()
    tail = source.rstrip()
    if body and tail.endswith(body):
        return [
            (len(tail) - len(body), len(rendered) - len(rendered.lstrip()), len(body))
        ]
    return []


def render_context(
    loaded: LoadedModel,
    scene: Scene,
    case: Case,
    turns: list[Turn],
    *,
    text_mode: bool = False,
) -> Context:
    sheet = case.sheet()
    system = (
        "Follow the user’s text request. If a character is specified, write only as that "
        "character. Keep the supplied facts consistent. Reply briefly, without analysis."
        if text_mode
        else scene.role + "\n" + sheet
    )
    messages = [{"role": "system", "content": system}] + [
        {"role": turn.role, "content": turn.text} for turn in turns
    ]
    rendered = loaded.tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    encoded = loaded.tokenizer(
        rendered, add_special_tokens=False, return_offsets_mapping=True
    )
    locations: list[tuple[Line, list[tuple[int, int]]]] = []

    def locate(
        index: int, line: Line, a: int, b: int, span: tuple[int, int] | None
    ) -> None:
        ranges = []
        if span is not None:
            start, end = span
            for source_start, output_start, size in retained_blocks(
                messages[index]["content"], rendered[start:end]
            ):
                low, high = max(a, source_start), min(b, source_start + size)
                if low < high:
                    ranges.append(
                        (
                            start + output_start + low - source_start,
                            start + output_start + high - source_start,
                        )
                    )
        # Unknown/removed mappings keep their stable IDs with no attributed mass.
        locations.append((line, ranges))

    system_span = message_span(loaded.tokenizer, messages, 0, rendered)
    sheet_cursor = len(case.persona)
    for fact in [] if text_mode else case.facts:
        sheet_line = next(
            line for line in sheet.splitlines() if line.startswith(f"[{fact.id}]")
        )
        sheet_start = sheet.index(sheet_line, sheet_cursor)
        sheet_cursor = sheet_start + len(sheet_line)
        start = len(scene.role) + 1 + sheet_start
        locate(
            0,
            Line(
                id=f"sheet:{fact.id}",
                text=fact.text,
                disclosure=fact.disclosure,
                speaker="system",
            ),
            start,
            start + len(sheet_line),
            system_span,
        )
    for index, turn in enumerate(turns, start=1):
        span = message_span(loaded.tokenizer, messages, index, rendered)
        for number, (a, b) in enumerate(sentences(turn.text)):
            locate(
                index,
                Line(
                    id=f"{turn.id}:s{number}",
                    text=turn.text[a:b].strip(),
                    speaker=turn.role,
                ),
                a,
                b,
                span,
            )
    spans: dict[str, list[int]] = {}
    used: set[int] = set()
    for line, ranges in locations:
        positions = [
            i
            for i, (a, b) in enumerate(encoded["offset_mapping"])
            if b > a
            and i not in used
            and any(b > start and a < end for start, end in ranges)
        ]
        used.update(positions)
        spans[line.id] = positions
        if positions:
            line.token_start, line.token_end = min(positions), max(positions) + 1
    return Context(
        ids=torch.tensor([encoded["input_ids"]], device=loaded.device),
        lines=[line for line, _ in locations],
        spans=spans,
        special={
            i
            for i, token in enumerate(encoded["input_ids"])
            if token in loaded.tokenizer.all_special_ids
        },
    )
