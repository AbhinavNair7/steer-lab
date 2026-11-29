"""The single definition of the localhost WebSocket protocol."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter


class Message(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
        json_schema_serialization_defaults_required=True,
    )


class WireMessage(Message):
    run_id: str | None = Field(default=None, min_length=1, max_length=80)


class Start(WireMessage):
    type: Literal["start"]
    mode: Literal["case", "text"] = "case"
    scene_id: str | None = None
    case_id: str | None = None


class Say(WireMessage):
    type: Literal["say"]
    text: str = Field(min_length=1, max_length=2000)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    limit: int = Field(default=64, ge=1, le=64)


class SetDials(WireMessage):
    type: Literal["set_dials"]
    values: dict[str, Annotated[float, Field(ge=-1, le=1)]]


class Stop(WireMessage):
    type: Literal["stop"]


class Rewind(WireMessage):
    type: Literal["rewind"]
    token: int = Field(ge=0)
    reply_id: str | None = Field(default=None, min_length=1, max_length=80)


class Fan(WireMessage):
    type: Literal["fan"]
    dial: str


class SetEmphasis(WireMessage):
    type: Literal["set_emphasis"]
    line: str
    weight: float = Field(ge=0.25, le=4)


class MakeDial(WireMessage):
    type: Literal["make_dial"]
    negative: str = Field(min_length=2, max_length=60)
    positive: str = Field(min_length=2, max_length=60)


class Mystery(WireMessage):
    type: Literal["start_mystery", "reveal_mystery"]
    guesses: dict[str, Annotated[float, Field(ge=-1, le=1)]] = Field(
        default_factory=dict
    )


ClientMessage = Annotated[
    Start | Say | SetDials | Stop | Rewind | Fan | SetEmphasis | MakeDial | Mystery,
    Field(discriminator="type"),
]
CLIENT = TypeAdapter(ClientMessage)


class Line(Message):
    id: str
    text: str
    disclosure: str = ""
    speaker: str = "system"
    token_start: int | None = None
    token_end: int | None = None


class DialState(Message):
    id: str
    negative: str
    positive: str
    value: float
    enabled: bool = True
    status: str = "measured"


class Ready(WireMessage):
    type: Literal["ready"] = "ready"
    protocol_version: Literal[2] = 2
    mode: Literal["case", "text"] = "case"
    model: str
    device: str
    case_id: str
    lines: list[Line]
    dials: list[DialState]
    capabilities: list[str]
    limitations: list[str] = Field(default_factory=list)
    context_limit: Literal[1024] = 1024
    reply_limit: Literal[64] = 64


class TokenEvent(WireMessage):
    type: Literal["token"] = "token"
    text: str
    index: int
    position: int
    reply_id: str


class Rail(WireMessage):
    type: Literal["rail"] = "rail"
    shares: dict[str, float]


class SentenceRail(WireMessage):
    type: Literal["sentence_rail"] = "sentence_rail"
    line_id: str
    shares: dict[str, float]
    measured_tokens: int


class Reading(WireMessage):
    type: Literal["reading"] = "reading"
    speaker: Literal["user", "assistant"]
    sentence: str
    line_id: str
    values: dict[str, float]


class FactRevealed(WireMessage):
    type: Literal["fact_revealed"] = "fact_revealed"
    id: str


class Stats(WireMessage):
    type: Literal["stats"] = "stats"
    tokens_per_second: float
    first_token_ms: float | None
    context_tokens: int
    generated_tokens: int
    model: str
    device: str


class Done(WireMessage):
    type: Literal["done"] = "done"
    text: str
    stopped: bool = False
    capped: bool = False
    reply_id: str
    reply_start: int
    reply_tokens: int
    discarded_reply_ids: list[str] = Field(default_factory=list)


class ContextEvent(WireMessage):
    type: Literal["context"] = "context"
    lines: list[Line]
    context_tokens: int


class Controls(WireMessage):
    type: Literal["controls"] = "controls"
    dials: list[DialState]
    emphasis: dict[str, float]


class ReplyMetrics(WireMessage):
    type: Literal["reply_metrics"] = "reply_metrics"
    reply_id: str
    nll: float | None
    nll_units: Literal["nats/token"] = "nats/token"
    repetition: float = Field(ge=0, le=1)
    repetition_limit: float = 0.2
    repetition_exceeded: bool
    measured_tokens: int
    # Absolute surprise is not a coherence verdict without matched neutral replies.
    neutral_baseline_nll: float | None = None
    nll_increase: float | None = None


class Error(WireMessage):
    type: Literal["error"] = "error"
    message: str


class DialReady(WireMessage):
    type: Literal["dial_ready"] = "dial_ready"
    dial: DialState
    elapsed_seconds: float


class FanResult(WireMessage):
    type: Literal["fan_result"] = "fan_result"
    dial: str
    texts: list[str]
    settings: list[float]
    seed: int


class MysteryResult(WireMessage):
    type: Literal["mystery"] = "mystery"
    hidden: bool
    values: dict[str, float]


ServerEvent = Annotated[
    Ready
    | TokenEvent
    | Rail
    | SentenceRail
    | Reading
    | FactRevealed
    | Stats
    | Done
    | ContextEvent
    | Controls
    | ReplyMetrics
    | Error
    | DialReady
    | FanResult
    | MysteryResult,
    Field(discriminator="type"),
]
SERVER = TypeAdapter(ServerEvent)
