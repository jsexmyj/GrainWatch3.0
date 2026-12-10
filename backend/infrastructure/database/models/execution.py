from datetime import datetime
from typing import Any

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    String,
    and_,
    func,
    or_,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import Mapped, mapped_column

from backend.infrastructure.database.models.base import Base, utc_now

EXECUTION_ACTIVE_STATUSES = ("running", "waiting_input")
EXECUTION_TERMINAL_STATUSES = ("succeeded", "partial", "failed", "blocked", "cancelled")


class Execution(Base):
    __tablename__ = "executions"

    execution_id: Mapped[str] = mapped_column(String, primary_key=True)
    task_id: Mapped[str] = mapped_column(
        String, ForeignKey("tasks.task_id"), index=True
    )
    parent_execution_id: Mapped[str | None] = mapped_column(
        String, ForeignKey("executions.execution_id"), index=True
    )
    retry_of_execution_id: Mapped[str | None] = mapped_column(
        String, ForeignKey("executions.execution_id"), index=True
    )
    depends_on_execution_ids: Mapped[list[str]] = mapped_column(
        ARRAY(String), default=list, server_default=text("'{}'::varchar[]")
    )
    component_type: Mapped[str] = mapped_column(String(16))
    component_name: Mapped[str] = mapped_column(String(128))
    input_data_ids: Mapped[list[str]] = mapped_column(
        ARRAY(String), default=list, server_default=text("'{}'::varchar[]")
    )
    input_parameters: Mapped[dict[str, Any]] = mapped_column(
        JSONB(none_as_null=True), default=dict, server_default=text("'{}'::jsonb")
    )
    status: Mapped[str] = mapped_column(String(24))
    details: Mapped[dict[str, Any]] = mapped_column(
        JSONB(none_as_null=True), default=dict, server_default=text("'{}'::jsonb")
    )
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, server_default=func.now()
    )
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    __table_args__ = (
        CheckConstraint(
            "component_type IN ('supervisor', 'agent', 'skill', 'tool')",
            name="component_type",
        ),
        CheckConstraint("parent_execution_id <> execution_id", name="parent_not_self"),
        CheckConstraint("retry_of_execution_id <> execution_id", name="retry_not_self"),
        CheckConstraint(
            or_(
                and_(status.in_(EXECUTION_ACTIVE_STATUSES), finished_at.is_(None)),
                and_(status.in_(EXECUTION_TERMINAL_STATUSES), finished_at.is_not(None)),
            ),
            name="status_finished_at",
        ),
    )
