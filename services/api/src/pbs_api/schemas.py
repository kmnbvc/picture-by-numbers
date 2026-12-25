"""Request bodies for the API."""

from __future__ import annotations

import re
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


class FillDelta(BaseModel):
    region_id: int = Field(ge=1)
    color_hex: str | None

    @model_validator(mode="after")
    def valid_hex(self) -> "FillDelta":
        if self.color_hex is None:
            return self
        if not re.match(r"^#[0-9a-fA-F]{6}$", self.color_hex):
            raise ValueError("color_hex must be #RRGGBB or null")
        self.color_hex = self.color_hex.upper()
        return self


class FillBatchRequest(BaseModel):
    fills: list[FillDelta] = Field(default_factory=list, max_length=10000)


class TemplateColorRequest(BaseModel):
    color_hex: str

    @model_validator(mode="after")
    def valid_hex(self) -> "TemplateColorRequest":
        if not re.match(r"^#[0-9a-fA-F]{6}$", self.color_hex):
            raise ValueError("color_hex must be #RRGGBB")
        self.color_hex = self.color_hex.upper()
        return self
