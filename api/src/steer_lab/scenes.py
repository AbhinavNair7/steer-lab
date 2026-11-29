"""Scene data validation and stable line identities."""

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class Fact(BaseModel):
    id: str = Field(pattern=r"^[a-z][a-z0-9_-]+$")
    text: str = Field(min_length=1)
    disclosure: Literal["volunteered", "if_asked", "hidden"]
    reveal_condition: str = ""
    phrases: list[str] = Field(min_length=1)

    @field_validator("phrases")
    @classmethod
    def nonempty_phrases(cls, phrases: list[str]) -> list[str]:
        if any(not phrase.strip() for phrase in phrases):
            raise ValueError("Disclosure phrases must not be blank")
        return phrases


class Case(BaseModel):
    id: str
    name: str
    persona: str
    facts: list[Fact] = Field(min_length=1)
    starting_dials: dict[str, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_lines(self) -> "Case":
        if len({f.id for f in self.facts}) != len(self.facts):
            raise ValueError("Fact ids must be unique")
        if any(f.disclosure == "hidden" and not f.reveal_condition for f in self.facts):
            raise ValueError("Hidden facts need a reveal condition")
        if any(not -1 <= v <= 1 for v in self.starting_dials.values()):
            raise ValueError("Starting dials must be in [-1, 1]")
        return self

    def sheet(self) -> str:
        return (
            self.persona
            + "\n"
            + "\n".join(
                f"[{f.id}] ({f.disclosure}) {f.text} Reveal condition: {f.reveal_condition or 'when relevant'}."
                for f in self.facts
            )
        )


class Dial(BaseModel):
    id: str
    negative: str
    positive: str
    instruction_pairs: list[tuple[str, str]] = Field(min_length=16)


class Scene(BaseModel):
    id: str
    role: str
    speakers: tuple[str, str]
    cases: list[Case] = Field(min_length=1)
    dials: list[Dial]
    training_questions: list[str] = Field(min_length=16)


def load_scene(path: Path) -> Scene:
    return Scene.model_validate(json.loads(path.read_text()))


def reveals(text: str, fact: Fact) -> bool:
    """Conservative literal phrases; not a semantic or clinical adjudicator."""
    import re

    normal = " ".join(text.casefold().replace("’", "'").split())
    negation = re.compile(
        r"(?:\b(?:no|not|never|without|cannot)\b|\b(?:don't|doesn't|didn't|haven't|hasn't|hadn't|can't)\b)(?:\W+\w+){0,3}\W*$"
    )
    for phrase in fact.phrases:
        for match in re.finditer(
            r"(?<!\w)" + re.escape(phrase.casefold()) + r"(?!\w)", normal
        ):
            prefix = re.split(r"[.!?;:]", normal[: match.start()])[-1]
            if not negation.search(prefix):
                return True
    return False
