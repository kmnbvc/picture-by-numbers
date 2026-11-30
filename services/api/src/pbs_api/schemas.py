"""Request bodies for the M1 API."""

from __future__ import annotations

from typing import Any

from pbs_spike.config import MAX_NUMBERS
from pydantic import BaseModel, Field, model_validator


class ProjectCreate(BaseModel):
    title: str = Field(default="Untitled", max_length=120)


class LabelPatch(BaseModel):
    label: int = Field(ge=1, le=MAX_NUMBERS)


class PaletteRequest(BaseModel):
    paletteId: str | None = None
    entries: dict[str, Any] | None = None

    @model_validator(mode="after")
    def exactly_one_source(self) -> "PaletteRequest":
        if (self.paletteId is None) == (self.entries is None):
            raise ValueError("provide either paletteId or entries")
        return self
