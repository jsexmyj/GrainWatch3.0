from datetime import datetime
from typing import Any

from sqlalchemy import CheckConstraint, DateTime, ForeignKey, String, Text, func, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from backend.infrastructure.database.models.base import Base, utc_now

AssetPayload = dict[str, Any] | list[Any] | str | int | float | bool


class DataAsset(Base):
    __tablename__ = "data_assets"
    __table_args__ = (
        CheckConstraint(
            "source_type IN ('upload', 'external', 'generated')", name="source_type"
        ),
        CheckConstraint("status IN ('available', 'partial', 'invalid')", name="status"),
        CheckConstraint(
            "source_type <> 'generated' OR producer_execution_id IS NOT NULL",
            name="generated_producer",
        ),
        CheckConstraint(
            "(storage_uri IS NULL) <> (inline_payload IS NULL) "
            "AND (storage_uri IS NULL OR btrim(storage_uri) <> '') "
            "AND inline_payload IS DISTINCT FROM 'null'::jsonb",
            name="resource_location",
        ),
    )

    data_id: Mapped[str] = mapped_column(String, primary_key=True)
    producer_execution_id: Mapped[str | None] = mapped_column(
        String, ForeignKey("executions.execution_id"), index=True
    )
    name: Mapped[str] = mapped_column(String(255))
    data_type: Mapped[str] = mapped_column(String(24))
    source_type: Mapped[str] = mapped_column(String(16))
    storage_uri: Mapped[str | None] = mapped_column(Text)
    inline_payload: Mapped[AssetPayload | None] = mapped_column(
        JSONB(none_as_null=True)
    )
    status: Mapped[str] = mapped_column(String(16))
    asset_metadata: Mapped[dict[str, Any]] = mapped_column(
        JSONB(none_as_null=True), default=dict, server_default=text("'{}'::jsonb")
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, server_default=func.now()
    )
