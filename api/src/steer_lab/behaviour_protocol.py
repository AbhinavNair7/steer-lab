"""Typed experiment-only protocol; legacy dials and their evidence stay unchanged."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from .behaviour_spec import Case, Profile


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class LabStart(Strict):
    type: Literal["run"]
    request_id: str = Field(pattern=r"^[a-zA-Z0-9-]{1,80}$")
    case_id: str
    profile_id: str
    method: Literal["neutral", "prompt", "internal"]
    seed: int = Field(default=81, ge=0, le=1000000)
    parent: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9-]{1,100}$")
    checkpoint: int = Field(default=0, ge=0, le=3)
    replay: bool = False


class LabStop(Strict):
    type: Literal["stop"]
    request_id: str


class LabList(Strict):
    type: Literal["list"]


class LabReply(BaseModel):
    text: str
    status: str
    seed: int
    method: str
    profile: Profile
    coefficients: dict[str, float]
    injection_norm: float


class LabTurn(BaseModel):
    question: str
    reply: LabReply
    replay_fit: str | None = None


class PendingQuestion(BaseModel):
    question: str
    cost: float
    model: str


class PendingReply(BaseModel):
    text: str | None = None


class Observation(BaseModel):
    turn: int = Field(ge=1, le=4)
    note: str


class LabRun(BaseModel):
    id: str
    case: Case
    profile: Profile
    method: str
    seed: int
    mode: str
    parent: str | None
    prefix_sha256: str
    prefix_turns: int
    observations: list[Observation] = Field(default_factory=list)
    turns: list[LabTurn]
    status: str
    cost: float
    usage_cost: float | None = None
    error: str | None = None
    model: str
    pending_question: PendingQuestion | None = None
    pending_reply: PendingReply | None = None
    device: str


class LabCatalog(BaseModel):
    type: Literal["catalog"] = "catalog"
    cases: list[Case]
    profiles: list[Profile]
    internal_profiles: list[str]
    evidence: dict[str, str]
    definitions: dict[str, list[str]]
    budget_usd: float
    budget_seconds: float
    test_mode: bool
    runs: list[LabRun]


class LabUpdate(BaseModel):
    type: Literal["update"] = "update"
    request_id: str
    kind: str
    status: str | None = None
    question: str | None = None
    text: str | None = None
    record: LabRun | None = None


class LabError(BaseModel):
    type: Literal["error"] = "error"
    request_id: str | None = None
    message: str


LAB_CLIENT = TypeAdapter(
    Annotated[LabStart | LabStop | LabList, Field(discriminator="type")]
)
LAB_SERVER = TypeAdapter(
    Annotated[LabCatalog | LabUpdate | LabError, Field(discriminator="type")]
)


def artifacts() -> dict[str, str]:
    import json

    from .export_protocol import ts_type

    client = LAB_CLIENT.json_schema()
    server = LAB_SERVER.json_schema(mode="serialization")
    definitions = {**client.get("$defs", {}), **server.get("$defs", {})}
    types = "// Generated from behaviour_protocol; do not edit.\n"
    types += "\n".join(
        f"export type {key} = {ts_type(value)};" for key, value in definitions.items()
    )
    types += f"\nexport type LabCommand = {ts_type(client)};\nexport type LabEvent = {ts_type(server)};\n"
    return {
        "lab-protocol.ts": types,
        "lab.schema.json": json.dumps(server, indent=2) + "\n",
    }


if __name__ == "__main__":
    from .behaviour import ROOT

    for name, content in artifacts().items():
        (ROOT / "web/src/lib" / name).write_text(content)
