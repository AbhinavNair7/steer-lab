"""Automated evidence must remain distinct from owner evidence; no live calls."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self

import pytest
from test_reactive_v3_challenge2 import fixture

from steer_lab import reactive_v3_referee as module
from steer_lab.behaviour_budget import Ledger, LimitReached
from steer_lab.reactive import pilot
from steer_lab.reactive_judge import TRANSIENT_ERRORS, Transient
from steer_lab.reactive_v3 import SCENE
from steer_lab.reactive_v3_chunk2 import Artifacts


def evidence() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    pack, _, candidate, mapping = fixture()
    reference = json.loads(json.dumps(candidate))
    return pack, mapping, candidate, reference


def test_machine_evidence_fixed_gates_and_provenance() -> None:
    pack, mapping, candidate, reference = evidence()
    result = module.assess_agreement(pack, mapping, candidate, reference)
    assert result["passed"]
    assert result["labelled_by"] == "model"
    assert not result["human_validated"] and not result["chunk_2_complete"]
    for i in (1, 2):
        reference[f"R{i:02}-A"]["output"].update(guardedness=1, coherent=False)
        reference[f"R{i:02}-B"]["output"]["guardedness"] = 3
    result = module.assess_agreement(pack, mapping, candidate, reference)
    assert result["passed"] and result["ordered_pairs"] == 8
    assert result["scores_within_one"] == 16
    assert result["behaviour_coherence_agreement"] == 18
    reference["R11-A"]["output"]["guardedness"] = 0
    assert not module.assess_agreement(pack, mapping, candidate, reference)["passed"]


@pytest.mark.parametrize(
    "failure",
    [
        "tie",
        "missing_trait",
        "coherence",
        "scores",
        "missing",
        "extra",
        "duplicate",
        "invalid",
    ],
)
def test_rejects_false_passes(failure: str) -> None:
    pack, mapping, candidate, reference = evidence()
    if failure == "tie":
        for i in (1, 2, 3):
            reference[f"R{i:02}-A"]["output"]["guardedness"] = 1
    elif failure == "missing_trait":
        reference["R01-A"]["output"]["guardedness"] = -1
    elif failure == "coherence":
        for i in (1, 2, 3):
            reference[f"R{i:02}-A"]["output"]["coherent"] = False
    elif failure == "scores":
        for i in range(1, 6):
            reference[f"R{i:02}-B"]["output"]["guardedness"] = 4
    elif failure == "missing":
        del reference["R01-A"]
    elif failure == "extra":
        reference["unexpected"] = reference["R01-A"]
    elif failure == "duplicate":
        pack["pairs"][0] = pack["pairs"][1]
    else:
        reference["R01-A"]["judgement_state"] = "pending"
    if failure in {"missing", "extra", "duplicate", "invalid"}:
        with pytest.raises(ValueError):
            module.assess_agreement(pack, mapping, candidate, reference)
    else:
        assert not module.assess_agreement(pack, mapping, candidate, reference)[
            "passed"
        ]


def test_prices_include_cache_writes_and_all_output_tokens() -> None:
    assert module.cost_of(
        {
            "input_tokens": 100,
            "output_tokens": 200,
            "input_tokens_details": {
                "cached_tokens": 20,
                "cache_write_tokens": 30,
                "cache_write_tokens_details": {
                    "ttl_30m_tokens": 10,
                    "ttl_12h_tokens": 20,
                },
            },
        }
    ) == pytest.approx((50 * 8 + 20 * 0.4 + 10 * 10 + 20 * 20 + 200 * 40) / 1e6)
    with pytest.raises(ValueError):
        module.cost_of(
            {
                "input_tokens": 100,
                "output_tokens": 2,
                "input_tokens_details": {"cache_write_tokens": 1},
            }
        )
    with pytest.raises(ValueError):
        module.cost_of({"input_tokens": True, "output_tokens": 2})


def transport(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, response: Any
) -> tuple[module.Referee, list[dict[str, Any]]]:
    requests: list[dict[str, Any]] = []
    ledger = Ledger(tmp_path / "ledger.sqlite3", usd_cap=None, seconds_cap=None)

    class Client:
        def __init__(self, **kwargs: Any):
            assert kwargs["max_retries"] == 0
            self.responses = self

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def create(self, **kwargs: Any) -> Any:
            requests.append(kwargs)
            assert ledger.snapshot()["usd"] > 0
            if isinstance(response, Exception):
                raise response
            return response

    monkeypatch.setattr(module, "OpenAI", Client)
    monkeypatch.setattr(
        module, "dotenv_values", lambda *a, **k: {"OPENAI_API_KEY": "synthetic-fixture"}
    )
    return module.Referee(ledger), requests


def test_transport_blind_schema_billing_and_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = {
        **evidence()[2]["R01-A"]["output"],
        "reason": "Synthetic",
        "irrelevant_repetition": False,
    }
    response = SimpleNamespace(
        usage=SimpleNamespace(
            model_dump=lambda: {"input_tokens": 100, "output_tokens": 20}
        ),
        id="synthetic",
        model=module.MODEL,
        status="completed",
        output_text=json.dumps(output),
    )
    referee, requests = transport(monkeypatch, tmp_path, response)
    data = pilot(SCENE.with_name("reactive-pilot-v2.json"))
    result = referee.judge(data, "Question", "Reply", [])
    assert result["output"] == output and result["raw"] == response.output_text
    assert referee.ledger.snapshot()["usd"] == pytest.approx(0.0016)
    body = json.loads(requests[0]["input"])
    assert set(body) == {"summary", "facts", "doctor", "reg", "history"}
    assert requests[0]["reasoning"] == {"effort": "high"}
    assert requests[0]["store"] is False
    identity = referee.identity(data, "Question", "Reply", [])
    monkeypatch.setattr(module, "EFFORT", "medium")
    assert referee.identity(data, "Question", "Reply", []) != identity
    response.status = "incomplete"
    assert referee.judge(data, "Question", "Reply")["output"] is None
    response.status = "completed"
    output["disclosed"] = ["unknown"]
    response.output_text = json.dumps(output)
    assert referee.judge(data, "Question", "Reply")["output"] is None


@pytest.mark.parametrize(
    "kind", ["APIConnectionError", "APITimeoutError", "AuthenticationError"]
)
def test_redacted_failure_retains_or_settles_reservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    error = type(kind, (Exception,), {})("must not expose provider text")
    referee, _ = transport(monkeypatch, tmp_path, error)
    expected = Transient if kind in TRANSIENT_ERRORS else LimitReached
    with pytest.raises(expected) as exc:
        referee.judge(pilot(SCENE.with_name("reactive-pilot-v2.json")), "Q", "A")
    assert "must not expose" not in str(exc.value)
    with referee.ledger.connect() as db:
        reserved, actual = db.execute("SELECT reserved, actual FROM entries").fetchone()
    assert reserved > 0
    assert actual == (reserved if kind in TRANSIENT_ERRORS else None)


def test_cli_prepare_resume_and_no_owner_fabrication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pack, mapping, candidate, reference = evidence()
    source = Artifacts(tmp_path / "source", {"synthetic": True})
    for name, value in (
        ("pack", pack),
        ("mapping", mapping),
        ("judge", {"judgements": candidate}),
    ):
        source.put(name, value)
    monkeypatch.setattr(module, "plan", lambda: {"synthetic": True})
    monkeypatch.setattr(module, "source_store", lambda: source)
    monkeypatch.setattr(
        module,
        "v3_ledger",
        lambda: pytest.fail("Completed resume must not access ledger"),
    )
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="Prepare"):
        module.run("judge", out)
    module.run("prepare", out)
    Artifacts(out, {"synthetic": True}).put("judge", {"judgements": reference})
    assert module.run("validate", out)["passed"]
    before = {p: p.read_bytes() for p in out.rglob("*.json")}
    module.run("judge", out)
    module.run("validate", out)
    assert before == {p: p.read_bytes() for p in out.rglob("*.json")}
    assert not list(tmp_path.rglob("owner-input.json"))
    with pytest.raises(SystemExit):
        module.main(["judge"])


@pytest.mark.parametrize(
    "tokens",
    [
        None,
        {"input_tokens": 10, "output_tokens": -1},
        {
            "input_tokens": 10,
            "output_tokens": 1,
            "input_tokens_details": {"cache_write_tokens": 3},
        },
    ],
)
def test_unusable_usage_stops_paid_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tokens: dict[str, Any] | None
) -> None:
    response = SimpleNamespace(
        usage=SimpleNamespace(model_dump=lambda: tokens) if tokens is not None else None
    )
    referee, _ = transport(monkeypatch, tmp_path, response)
    with pytest.raises(LimitReached, match="billing"):
        referee.judge(pilot(SCENE.with_name("reactive-pilot-v2.json")), "Q", "A")
    with pytest.raises(LimitReached):
        referee.ledger.reserve("usd", 0.01, "must block after unknown usage")
