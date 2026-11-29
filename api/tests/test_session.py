import threading
from typing import Any

import pytest
import torch

from steer_lab.conversation import Turn, render_context
from steer_lab.dials import CalibratedDial
from steer_lab.generate import tokens
from steer_lab.model import LoadedModel, layer_stack
from steer_lab.probe import read, repetition
from steer_lab.protocol import ContextEvent, Message, Rail, ReplyMetrics, Rewind, Say
from steer_lab.scenes import Scene, load_scene
from steer_lab.session import Session, SessionError
from steer_lab.settings import API_ROOT
from steer_lab.tiny import tiny_model
from steer_lab.vectors import Direction


@pytest.fixture
def loaded() -> LoadedModel:
    result = tiny_model()
    result.model.generation_config.eos_token_id = []
    return result


@pytest.fixture
def scene() -> Scene:
    return load_scene(API_ROOT / "scenes/patient.json")


def measured_dials(loaded: LoadedModel) -> dict[str, CalibratedDial]:
    result = {}
    for index, name in enumerate(("anxiety", "guardedness", "literacy", "minimising")):
        unit = torch.zeros(loaded.model.config.hidden_size)
        unit[index] = 1
        result[name] = CalibratedDial(
            id=name,
            negative="low",
            positive="high",
            direction=Direction(unit, 0.5, 0.0, 1.0, 1),
            negative_scale=0.1,
            positive_scale=0.2,
            enabled=True,
            status="synthetic test direction",
        )
    return result


def test_zero_dials_match_unmodified_generation_and_metrics_are_clean(
    loaded: LoadedModel,
    scene: Scene,
) -> None:
    session = Session(loaded, scene, measured_dials(loaded), {})
    session.start(None, None)
    session.set_dials({name: 0 for name in session.dials})
    events: list[Message] = []
    done = session.generate(
        Say(type="say", text="hello", seed=18, limit=8),
        threading.Event(),
        events.append,
    )
    assert session.last_reply is not None
    reply = session.last_reply
    fresh = [
        t.id
        for t in tokens(
            loaded.model,
            reply.context.ids,
            seed=18,
            limit=8,
            eos=loaded.eos_ids,
            capture=False,
        )
    ]
    assert reply.ids == fresh
    full = torch.cat([reply.context.ids, torch.tensor([fresh])], dim=1)
    _, expected = read(
        loaded.model, layer_stack(loaded.model)[1], full, reply.context.ids.shape[1]
    )
    metrics = next(e for e in events if isinstance(e, ReplyMetrics))
    assert metrics.nll == pytest.approx(expected)
    assert metrics.repetition == repetition(fresh)
    assert metrics.nll_increase is None and metrics.neutral_baseline_nll is None
    assert done.reply_tokens == 8 and done.reply_start == reply.context.ids.shape[1]


def test_combined_dials_add_actual_vectors_and_clean_read_removes_hooks(
    loaded: LoadedModel,
    scene: Scene,
) -> None:
    session = Session(loaded, scene, measured_dials(loaded), {})
    session.start(None, None)
    session.set_dials({name: 0 for name in session.dials})
    session.set_dials({"anxiety": 0.5, "guardedness": -1})
    observed: list[torch.Tensor] = []
    handle = layer_stack(loaded.model)[2].register_forward_pre_hook(
        lambda module, args: observed.append(args[0].detach().clone())
    )
    try:
        events: list[Message] = []
        session.generate(
            Say(type="say", text="hello", seed=4, limit=3),
            threading.Event(),
            events.append,
        )
    finally:
        handle.remove()
    reply = session.last_reply
    assert reply is not None
    actual_decode = observed[1][0, -1]
    clean: list[torch.Tensor] = []
    handle = layer_stack(loaded.model)[2].register_forward_pre_hook(
        lambda module, args: clean.append(args[0].detach().clone())
    )
    try:
        with torch.inference_mode():
            loaded.model(
                torch.cat([reply.context.ids, torch.tensor([reply.ids[:1]])], dim=1)
            )
    finally:
        handle.remove()
    expected_add = sum(
        (
            d.direction.unit * d.amount(session.values[name])
            for name, d in session.dials.items()
        ),
        torch.zeros(32),
    )
    torch.testing.assert_close(
        actual_decode - clean[0][0, -1], expected_add, atol=1e-6, rtol=1e-5
    )
    metrics = next(e for e in events if isinstance(e, ReplyMetrics))
    full = torch.cat([reply.context.ids, torch.tensor([reply.ids])], dim=1)
    _, expected_nll = read(
        loaded.model, layer_stack(loaded.model)[1], full, reply.context.ids.shape[1]
    )
    assert metrics.nll == pytest.approx(expected_nll)


def test_rewind_preserves_exact_prefix_and_reroll_is_reproducible(
    loaded: LoadedModel,
    scene: Scene,
) -> None:
    session = Session(loaded, scene, {}, {})
    session.start(None, None)
    events: list[Message] = []
    first = session.generate(
        Say(type="say", text="hello", seed=15, limit=8),
        threading.Event(),
        events.append,
    )
    assert session.last_reply is not None
    original = list(session.last_reply.ids)
    rerolled = session.generate(
        Rewind(type="rewind", token=first.reply_start), threading.Event(), events.append
    )
    assert session.last_reply.ids == original
    assert rerolled.text == first.text and len(session.history) == 2
    events.clear()
    session.generate(
        Rewind(type="rewind", token=first.reply_start + 3),
        threading.Event(),
        events.append,
    )
    assert session.last_reply.ids[:3] == original[:3]
    context_event = next(e for e in events if isinstance(e, ContextEvent))
    assert context_event.context_tokens == first.reply_start + 3
    assert any(line.id.startswith(first.reply_id + ":") for line in context_event.lines)
    prompt = torch.cat(
        [session.last_reply.context.ids, torch.tensor([original[:3]])], dim=1
    )
    expected_tail = [
        t.id
        for t in tokens(
            loaded.model, prompt, seed=15, limit=5, eos=loaded.eos_ids, capture=False
        )
    ]
    assert session.last_reply.ids[3:] == expected_tail
    with pytest.raises(SessionError, match="recorded reply"):
        session.generate(
            Rewind(type="rewind", token=first.reply_start - 1),
            threading.Event(),
            events.append,
        )


def test_empty_stopped_reply_has_no_invented_surprise(
    loaded: LoadedModel, scene: Scene
) -> None:
    session = Session(loaded, scene, {}, {})
    session.start(None, None)
    stop = threading.Event()
    stop.set()
    events: list[Message] = []
    done = session.generate(Say(type="say", text="hello", limit=5), stop, events.append)
    metrics = next(e for e in events if isinstance(e, ReplyMetrics))
    assert done.stopped and done.reply_tokens == 0
    assert metrics.nll is None and metrics.measured_tokens == 0


def test_context_handles_identical_turns_and_stable_sentence_ids(
    loaded: LoadedModel,
    scene: Scene,
) -> None:
    turns = [
        Turn("turn0", "user", "hello. how are you?", []),
        Turn("turn1", "assistant", "hello. how are you?", []),
    ]
    one = render_context(loaded, scene, scene.cases[0], turns)
    two = render_context(
        loaded, scene, scene.cases[0], turns + [Turn("turn2", "user", "hello", [])]
    )
    assert one.spans["turn0:s0"] != one.spans["turn1:s0"]
    assert {key: two.spans[key] for key in one.spans} == one.spans
    positions = [position for values in one.spans.values() for position in values]
    assert len(positions) == len(set(positions))
    assert all(line.token_start is not None for line in one.lines)


def test_failed_gates_omit_controls_and_rail_pass_streams_measured_shares(
    loaded: LoadedModel,
    scene: Scene,
) -> None:
    gates: dict[str, Any] = {
        "S3": {"pass": True, "selected_band": [0, 3]},
        "S4": {"pass": False},
        "S5": {"pass": False},
    }
    session = Session(loaded, scene, {}, gates)
    session.start(None, None)
    assert "rail" in session.capabilities
    assert "emphasis" not in session.capabilities
    with pytest.raises(SessionError, match="gate"):
        session.set_emphasis("sheet:visit", 4)
    events: list[Message] = []
    session.generate(
        Say(type="say", text="hello", limit=4), threading.Event(), events.append
    )
    rail = [e for e in events if isinstance(e, Rail)]
    assert len(rail) == 4
    for event in rail:
        assert sum(event.shares.values()) == pytest.approx(1)
        assert all(value >= 0 for value in event.shares.values())


def test_context_limit_rejects_before_model_execution(
    loaded: LoadedModel, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = Session(loaded, scene, {}, {})
    session.start(None, None)

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("over-limit context reached the model")

    monkeypatch.setattr(loaded.model, "forward", forbidden)
    session.history = [Turn("old", "user", "hello " * 1000, [])]
    with pytest.raises(SessionError, match="1024 tokens"):
        session.generate(
            Say(type="say", text="hello"), threading.Event(), lambda e: None
        )
    assert session.last_reply is None


def test_sentence_attention_and_readings_are_real_and_gate_named(
    loaded: LoadedModel, scene: Scene
) -> None:
    from steer_lab.protocol import Reading, SentenceRail

    session = Session(
        loaded,
        scene,
        measured_dials(loaded),
        {
            "S3": {"pass": True, "selected_band": [0, 3]},
            "S5": {"pass": True, "dial_id": "literacy"},
        },
    )
    session.start(None, None)
    events: list[Message] = []
    session.generate(
        Say(type="say", text="hello", seed=18, limit=8),
        threading.Event(),
        events.append,
    )
    rows = [e for e in events if isinstance(e, Reading)]
    assert rows and all(set(row.values) == {"literacy"} for row in rows)
    attention = [e for e in events if isinstance(e, SentenceRail)]
    assert attention and all(
        sum(row.shares.values()) == pytest.approx(1) for row in attention
    )
    assert sum(row.measured_tokens for row in attention) <= 8
    assert session.last_reply is not None
    assert len(session.last_reply.attention) == 8


def test_failed_stream_removes_hooks_and_keeps_previous_history(
    loaded: LoadedModel,
    scene: Scene,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from collections.abc import Iterator

    from steer_lab.generate import Token

    session = Session(loaded, scene, measured_dials(loaded), {})
    session.start(None, None)
    session.set_dials({"anxiety": 1, "guardedness": 1})
    layers = layer_stack(loaded.model)
    hook_counts = [len(layer._forward_hooks) for layer in layers]

    def fail(*args: object, **kwargs: object) -> Iterator[Token]:
        yield Token(3, None)
        raise LookupError("synthetic interrupted model")

    monkeypatch.setattr("steer_lab.session.tokens", fail)
    with pytest.raises(LookupError, match="synthetic"):
        session.generate(
            Say(type="say", text="hello"), threading.Event(), lambda e: None
        )
    assert [len(layer._forward_hooks) for layer in layers] == hook_counts
    assert session.last_reply is None and session.history == []


QWEN_LIKE_TEMPLATE = """{% for m in messages %}{% set content = m['content'] %}{% if m['role'] == 'assistant' and '</think>' in content %}{% set content = content.split('</think>')[-1].lstrip('\\n') %}{% endif %}{{ '<|im_start|>' + m['role'] + '\\n' + content + '<|im_end|>\\n' }}{% endfor %}{{ '<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n' }}"""


def test_role_names_map_to_content_and_prompt_tokens_are_unchanged(
    loaded: LoadedModel,
    scene: Scene,
) -> None:
    loaded.tokenizer.chat_template = QWEN_LIKE_TEMPLATE
    turns = [
        Turn("turn0", "user", "user", []),
        Turn("turn1", "assistant", "assistant", []),
        Turn("turn2", "user", "system", []),
    ]
    context = render_context(loaded, scene, scene.cases[0], turns)
    system = scene.role + "\n" + scene.cases[0].sheet()
    rendered = loaded.tokenizer.apply_chat_template(
        [{"role": "system", "content": system}]
        + [{"role": turn.role, "content": turn.text} for turn in turns],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    encoded = loaded.tokenizer(
        rendered, add_special_tokens=False, return_offsets_mapping=True
    )
    assert context.ids[0].tolist() == encoded["input_ids"]
    for turn in turns:
        expected = rendered.index(
            f"<|im_start|>{turn.role}\n{turn.text}<|im_end|>"
        ) + len(f"<|im_start|>{turn.role}\n")
        actual = [
            i
            for i, (a, b) in enumerate(encoded["offset_mapping"])
            if b > expected and a < expected + len(turn.text)
        ]
        assert context.spans[f"{turn.id}:s0"] == actual


@pytest.mark.parametrize("strip_trailing", [False, True])
def test_transformed_history_keeps_source_sentence_ids_and_next_turn_works(
    loaded: LoadedModel,
    scene: Scene,
    strip_trailing: bool,
) -> None:
    loaded.tokenizer.chat_template = QWEN_LIKE_TEMPLATE
    if strip_trailing:
        loaded.tokenizer.chat_template = QWEN_LIKE_TEMPLATE.replace(
            ".lstrip('\\n')", ".strip()"
        )
        assert loaded.tokenizer.chat_template != QWEN_LIKE_TEMPLATE
    session = Session(loaded, scene, {}, {})
    session.start(None, None)
    session.history = [
        Turn("turn0", "user", "hello", []),
        Turn("turn1", "assistant", "hello. </think>\n\nhello.\n", []),
    ]
    session.next_id = 2
    events: list[Message] = []
    done = session.generate(
        Say(type="say", text="user", limit=2), threading.Event(), events.append
    )
    assert done.reply_tokens == 2
    context = next(e for e in events if isinstance(e, ContextEvent))
    omitted = next(line for line in context.lines if line.id == "turn1:s0")
    retained = next(line for line in context.lines if line.id == "turn1:s1")
    assert omitted.token_start is None and omitted.token_end is None
    assert retained.token_start is not None and retained.token_end is not None
    assert session.last_reply is not None
    ids = session.last_reply.context.ids[
        0, retained.token_start : retained.token_end
    ].tolist()
    # The tiny word tokenizer merges a period with the following control marker
    # when the template trims the intervening newline.
    assert loaded.tokenizer.decode(ids, skip_special_tokens=True) == (
        "hello" if strip_trailing else "hello ."
    )


def test_unprovable_template_mapping_stays_unassigned(
    loaded: LoadedModel, scene: Scene
) -> None:
    loaded.tokenizer.chat_template = """{% for m in messages %}{% if m.content == 'hello' %}changed-header{% endif %}{{ m.role + ': ' + m.content + '\\n' }}{% endfor %}assistant: """
    context = render_context(
        loaded, scene, scene.cases[0], [Turn("turn0", "user", "hello", [])]
    )
    assert context.spans["turn0:s0"] == []
    line = next(line for line in context.lines if line.id == "turn0:s0")
    assert line.token_start is None and line.token_end is None


def test_sheet_span_ignores_same_text_in_role_instruction(
    loaded: LoadedModel, scene: Scene
) -> None:
    loaded.tokenizer.chat_template = QWEN_LIKE_TEMPLATE
    case = scene.cases[0]
    sheet_line = next(
        line for line in case.sheet().splitlines() if line.startswith("[visit]")
    )
    changed_scene = scene.model_copy(update={"role": scene.role + "\n" + sheet_line})
    context = render_context(
        loaded, changed_scene, case, [Turn("turn0", "user", "hello", [])]
    )
    rendered = loaded.tokenizer.apply_chat_template(
        [
            {"role": "system", "content": changed_scene.role + "\n" + case.sheet()},
            {"role": "user", "content": "hello"},
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    encoded = loaded.tokenizer(
        rendered, add_special_tokens=False, return_offsets_mapping=True
    )
    expected_start = rendered.rindex(sheet_line)
    assert all(
        encoded["offset_mapping"][p][1] > expected_start
        for p in context.spans["sheet:visit"]
    )
    assert context.spans["sheet:visit"]


@pytest.mark.parametrize("kept", [0, 3])
def test_rewind_earlier_reply_keeps_exact_prefix_and_discards_later_turns(
    loaded: LoadedModel,
    scene: Scene,
    kept: int,
) -> None:
    session = Session(loaded, scene, {}, {"S4": {"pass": True, "band": [0, 3]}})
    session.start(None, None)
    events: list[Message] = []
    first = session.generate(
        Say(type="say", text="hello", seed=15, limit=8),
        threading.Event(),
        events.append,
    )
    original = session.replies[first.reply_id]
    original_ids = list(original.ids)
    second = session.generate(
        Say(type="say", text="how are you", seed=21, limit=4),
        threading.Event(),
        events.append,
    )
    session.set_emphasis("turn2:s0", 4)
    assert len(session.replies) == 2
    events.clear()
    rewound = session.generate(
        Rewind(
            type="rewind",
            token=first.reply_start + kept,
            reply_id=first.reply_id if kept else None,
        ),
        threading.Event(),
        events.append,
    )
    assert rewound.reply_id == first.reply_id
    assert rewound.discarded_reply_ids == [second.reply_id]
    assert session.last_reply is not None
    assert session.last_reply.ids[:kept] == original_ids[:kept]
    prompt = original.context.ids
    if kept:
        prompt = torch.cat([prompt, torch.tensor([original_ids[:kept]])], dim=1)
    expected = [
        token.id
        for token in tokens(
            loaded.model,
            prompt,
            seed=15,
            limit=8 - kept,
            eos=loaded.eos_ids,
            capture=False,
        )
    ]
    assert session.last_reply.ids[kept:] == expected
    if not kept:
        assert session.last_reply.ids == original_ids and rewound.text == first.text
    assert [turn.id for turn in session.history] == ["turn0", "turn1"]
    assert set(session.replies) == {first.reply_id}
    assert session.weights == {}
    assert not any(
        line.id.startswith("turn2:") or line.id.startswith("turn3:")
        for event in events
        if isinstance(event, ContextEvent)
        for line in event.lines
    )
    assert session.next_id == 4
    next_reply = session.generate(
        Say(type="say", text="hello again", seed=9, limit=2),
        threading.Event(),
        events.append,
    )
    assert next_reply.reply_id == "turn5"
    assert session.history[-2].id == "turn4"
    with pytest.raises(SessionError, match="discarded"):
        session.generate(
            Rewind(type="rewind", token=second.reply_start, reply_id=second.reply_id),
            threading.Event(),
            events.append,
        )


def test_failed_earlier_rewind_is_atomic_and_reset_forgets_snapshots(
    loaded: LoadedModel,
    scene: Scene,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from collections.abc import Iterator

    from steer_lab.generate import Token

    session = Session(loaded, scene, {}, {"S4": {"pass": True, "band": [0, 3]}})
    session.start(None, None)
    events: list[Message] = []
    first = session.generate(
        Say(type="say", text="hello", limit=5), threading.Event(), events.append
    )
    session.generate(
        Say(type="say", text="hello again", limit=5), threading.Event(), events.append
    )
    session.set_emphasis("turn2:s0", 4)
    old_history, old_replies = list(session.history), dict(session.replies)
    old_last, old_next = session.last_reply, session.next_id
    old_ids = {name: list(reply.ids) for name, reply in session.replies.items()}

    def fail(*args: object, **kwargs: object) -> Iterator[Token]:
        yield Token(3, None)
        raise RuntimeError("synthetic rewind failure")

    monkeypatch.setattr("steer_lab.session.tokens", fail)
    with pytest.raises(RuntimeError, match="rewind failure"):
        session.generate(
            Rewind(type="rewind", token=first.reply_start, reply_id=first.reply_id),
            threading.Event(),
            events.append,
        )
    assert session.history == old_history
    assert set(session.replies) == set(old_replies)
    assert all(session.replies[name] is reply for name, reply in old_replies.items())
    assert {name: reply.ids for name, reply in session.replies.items()} == old_ids
    assert session.last_reply is old_last and session.next_id == old_next
    assert session.weights == {"turn2:s0": 4}
    session.start(None, None)
    assert session.replies == {} and session.history == [] and session.weights == {}
    assert session.last_reply is None
    with pytest.raises(SessionError, match="No reply"):
        session.generate(
            Rewind(type="rewind", token=first.reply_start, reply_id=first.reply_id),
            threading.Event(),
            events.append,
        )


def test_reply_id_disambiguates_overlapping_original_ranges(
    loaded: LoadedModel, scene: Scene
) -> None:
    from dataclasses import replace

    session = Session(loaded, scene, {}, {})
    session.start(None, None)
    done = session.generate(
        Say(type="say", text="hello", limit=4), threading.Event(), lambda e: None
    )
    first = session.replies[done.reply_id]
    # Templates can remove past reasoning, so a later reply can reuse absolute positions.
    overlapping = replace(first, id="turn3")
    session.replies[overlapping.id] = overlapping
    session.last_reply = overlapping
    assert (
        session._rewind_target(Rewind(type="rewind", token=done.reply_start))
        is overlapping
    )
    assert (
        session._rewind_target(
            Rewind(type="rewind", token=done.reply_start, reply_id=first.id)
        )
        is first
    )
    with pytest.raises(SessionError, match="outside the selected"):
        session._rewind_target(
            Rewind(type="rewind", token=done.reply_start - 1, reply_id=first.id)
        )
    later_context = replace(
        first.context, ids=torch.zeros((1, done.reply_start + 20), dtype=torch.long)
    )
    latest = replace(first, id="turn5", context=later_context)
    session.replies[latest.id] = latest
    session.last_reply = latest
    with pytest.raises(SessionError, match="Ambiguous"):
        session._rewind_target(Rewind(type="rewind", token=done.reply_start))
