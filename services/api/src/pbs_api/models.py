"""SQLAlchemy ORM models for the Picture by Numbers API.

The schema is shared by the local SQLite slice and the Postgres production port.
Keep column names/types aligned with the existing API/service layer.
"""

from __future__ import annotations

from sqlalchemy import (
    BigInteger,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class Project(Base):
    __tablename__ = "projects"

    id: Mapped[int] = mapped_column(Integer().with_variant(BigInteger, "postgresql"), primary_key=True, autoincrement=True)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[str] = mapped_column(Text, nullable=False)


class Scan(Base):
    __tablename__ = "scans"

    id: Mapped[int] = mapped_column(Integer().with_variant(BigInteger, "postgresql"), primary_key=True, autoincrement=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id"), nullable=False)
    source_key: Mapped[str] = mapped_column(Text, nullable=False)
    source_name: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False, default="queued")
    quad_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    requested_quad_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    rectified_key: Mapped[str | None] = mapped_column(Text, nullable=True)
    label_key: Mapped[str | None] = mapped_column(Text, nullable=True)
    outline_key: Mapped[str | None] = mapped_column(Text, nullable=True)
    width: Mapped[int | None] = mapped_column(Integer, nullable=True)
    height: Mapped[int | None] = mapped_column(Integer, nullable=True)
    quality_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[str] = mapped_column(Text, nullable=False)


class Job(Base):
    __tablename__ = "jobs"
    __table_args__ = (Index("jobs_claim_idx", "status", "run_at", "id"),)

    id: Mapped[int] = mapped_column(Integer().with_variant(BigInteger, "postgresql"), primary_key=True, autoincrement=True)
    kind: Mapped[str] = mapped_column(Text, nullable=False)
    ref_id: Mapped[int] = mapped_column(Integer().with_variant(BigInteger, "postgresql"), nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False, default="queued")
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    run_at: Mapped[str] = mapped_column(Text, nullable=False)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[str] = mapped_column(Text, nullable=False)


class Token(Base):
    __tablename__ = "tokens"
    __table_args__ = (UniqueConstraint("scan_id", "token_no"),)

    id: Mapped[int] = mapped_column(Integer().with_variant(BigInteger, "postgresql"), primary_key=True, autoincrement=True)
    scan_id: Mapped[int] = mapped_column(ForeignKey("scans.id", ondelete="CASCADE"), nullable=False)
    token_no: Mapped[int] = mapped_column(Integer, nullable=False)
    bbox_json: Mapped[str] = mapped_column(Text, nullable=False)
    crop_key: Mapped[str] = mapped_column(Text, nullable=False)
    raster_id: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    suggestion: Mapped[int | None] = mapped_column(Integer, nullable=True)
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0)
    label_source: Mapped[str] = mapped_column(Text, nullable=False, default="")
    label: Mapped[int | None] = mapped_column(Integer, nullable=True)
    label_manual: Mapped[int] = mapped_column(Integer, nullable=False, default=0)


class Region(Base):
    __tablename__ = "regions"
    __table_args__ = (UniqueConstraint("scan_id", "raster_id"),)

    id: Mapped[int] = mapped_column(Integer().with_variant(BigInteger, "postgresql"), primary_key=True, autoincrement=True)
    scan_id: Mapped[int] = mapped_column(ForeignKey("scans.id", ondelete="CASCADE"), nullable=False)
    raster_id: Mapped[int] = mapped_column(Integer, nullable=False)
    number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    polygon_json: Mapped[str] = mapped_column(Text, nullable=False)
    centroid_json: Mapped[str] = mapped_column(Text, nullable=False)
    bbox_json: Mapped[str] = mapped_column(Text, nullable=False)
    area_px: Mapped[float] = mapped_column(Float, nullable=False)
    needs_review: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    manual: Mapped[int] = mapped_column(Integer, nullable=False, default=0)


class Palette(Base):
    __tablename__ = "palettes"

    id: Mapped[int] = mapped_column(Integer().with_variant(BigInteger, "postgresql"), primary_key=True, autoincrement=True)
    scan_id: Mapped[int] = mapped_column(ForeignKey("scans.id", ondelete="CASCADE"), nullable=False)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    entries_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[str] = mapped_column(Text, nullable=False)


class Template(Base):
    __tablename__ = "templates"

    id: Mapped[int] = mapped_column(Integer().with_variant(BigInteger, "postgresql"), primary_key=True, autoincrement=True)
    scan_id: Mapped[int] = mapped_column(ForeignKey("scans.id", ondelete="CASCADE"), nullable=False)
    palette_id: Mapped[int | None] = mapped_column(ForeignKey("palettes.id"), nullable=True)
    label_key: Mapped[str] = mapped_column(Text, nullable=False)
    outline_key: Mapped[str] = mapped_column(Text, nullable=False)
    export_key: Mapped[str | None] = mapped_column(Text, nullable=True)
    width: Mapped[int] = mapped_column(Integer, nullable=False)
    height: Mapped[int] = mapped_column(Integer, nullable=False)
    number_to_color_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[str] = mapped_column(Text, nullable=False)


class Fill(Base):
    __tablename__ = "fills"
    __table_args__ = (UniqueConstraint("template_id", "region_id"),)

    id: Mapped[int] = mapped_column(Integer().with_variant(BigInteger, "postgresql"), primary_key=True, autoincrement=True)
    template_id: Mapped[int] = mapped_column(ForeignKey("templates.id", ondelete="CASCADE"), nullable=False)
    region_id: Mapped[int] = mapped_column(Integer().with_variant(BigInteger, "postgresql"), nullable=False)
    color_hex: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[str] = mapped_column(Text, nullable=False)


class Correction(Base):
    __tablename__ = "corrections"

    id: Mapped[int] = mapped_column(Integer().with_variant(BigInteger, "postgresql"), primary_key=True, autoincrement=True)
    region_id: Mapped[int] = mapped_column(ForeignKey("regions.id", ondelete="CASCADE"), nullable=False)
    old_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    new_number: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[str] = mapped_column(Text, nullable=False)
