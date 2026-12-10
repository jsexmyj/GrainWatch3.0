from datetime import datetime
from typing import Any

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    String,
    Text,
    and_,
    func,
    or_,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from backend.infrastructure.database.models.base import Base, new_id, utc_now

TASK_ACTIVE_STATUSES = ("pending", "running", "waiting_input")
TASK_TERMINAL_STATUSES = ("completed", "failed", "cancelled")


class Task(Base):
    __tablename__ = "tasks"

    task_id: Mapped[str] = mapped_column(String, primary_key=True, default=new_id)
    conversation_id: Mapped[str] = mapped_column(
        String, ForeignKey("conversations.conversation_id"), index=True
    )
    parent_task_id: Mapped[str | None] = mapped_column(
        String, ForeignKey("tasks.task_id"), index=True
    )
    assigned_agent: Mapped[str] = mapped_column(String(64))
    objective: Mapped[str] = mapped_column(Text)
    task_spec: Mapped[dict[str, Any]] = mapped_column(
        JSONB(none_as_null=True), default=dict, server_default=text("'{}'::jsonb")
    )
    status: Mapped[str] = mapped_column(String(24))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, server_default=func.now()
    )
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    __table_args__ = (
        CheckConstraint(
            "assigned_agent IN ('supervisor', 'spatial_agent', 'policy_agent')",
            name="assigned_agent",
        ),
        CheckConstraint("parent_task_id <> task_id", name="parent_not_self"),
        CheckConstraint(
            or_(
                and_(status.in_(TASK_ACTIVE_STATUSES), finished_at.is_(None)),
                and_(status.in_(TASK_TERMINAL_STATUSES), finished_at.is_not(None)),
            ),
            name="status_finished_at",
        ),
    )
