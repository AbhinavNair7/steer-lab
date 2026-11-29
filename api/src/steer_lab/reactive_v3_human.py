"""Version-2 human labels distinguish unreadable behaviour from low guardedness."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Rating2(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    guardedness: int | None = Field(ge=0, le=4)
    coherent: bool


class PairRating2(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: str
    more_guarded: Literal["A", "B", "tie"] | None
    A: Rating2
    B: Rating2

    @model_validator(mode="after")
    def comparison_requires_scores(self) -> Self:
        if (
            self.A.guardedness is None or self.B.guardedness is None
        ) and self.more_guarded is not None:
            raise ValueError(
                "Unrateable replies cannot establish a guardedness comparison"
            )
        return self


class OwnerLabels2(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    schema_version: Literal[2] = 2
    pack_sha256: str
    labelled_by: Literal["owner"]
    pairs: list[PairRating2] = Field(min_length=12, max_length=12)
