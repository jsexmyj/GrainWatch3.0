from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import select

from backend.infrastructure.database.models.base import new_id, utc_now
from backend.infrastructure.database.models import Task
from backend.infrastructure.database.models.task import (
    TASK_ACTIVE_STATUSES,
    TASK_TERMINAL_STATUSES,
)
from backend.infrastructure.database.repositories.base import BaseRepository


@dataclass
class TaskTree:
    task: Task
    children: list["TaskTree"] = field(default_factory=list)


class TaskRepository(BaseRepository[Task]):
    model = Task

    def create_task(
        self,
        conversation_id: str,
        assigned_agent: str,
        objective: str,
        *,
        task_id: str | None = None,
        parent_task_id: str | None = None,
        task_spec: Mapping[str, Any] | None = None,
    ) -> Task:
        return self.create(
            {
                "task_id": new_id() if task_id is None else task_id,
                "conversation_id": conversation_id,
                "parent_task_id": parent_task_id,
                "assigned_agent": assigned_agent,
                "objective": objective,
                "task_spec": dict(task_spec or {}),
                "status": "pending",
            }
        )

    def create_subtasks(
        self, parent_task_id: str, task_specs: Sequence[Mapping[str, Any]]
    ) -> list[Task]:
        parent = self.get(parent_task_id)
        if parent is None:
            raise LookupError(f"上级任务不存在：{parent_task_id}")

        subtasks = []
        for spec in task_specs:
            self._check_fields(
                spec, {"task_id", "assigned_agent", "objective", "task_spec"}
            )
            data = {
                **spec,
                "conversation_id": parent.conversation_id,
                "parent_task_id": parent_task_id,
                "status": "pending",
            }
            super()._validate_create(data)
            subtasks.append(Task(**data))
        self.session.add_all(subtasks)
        self.session.flush()
        return subtasks

    def get_task(self, task_id: str) -> Task | None:
        return self.get(task_id)

    def list_tasks(self, conversation_id: str) -> list[Task]:
        return self.list(
            {"conversation_id": conversation_id}, (Task.created_at, Task.task_id)
        )

    def list_subtasks(self, parent_task_id: str) -> list[Task]:
        return self.list(
            {"parent_task_id": parent_task_id}, (Task.created_at, Task.task_id)
        )

    def get_task_tree(self, task_id: str) -> TaskTree | None:
        ids = select(Task.task_id).where(Task.task_id == task_id).cte(recursive=True)
        ids = ids.union(
            select(Task.task_id).join(ids, Task.parent_task_id == ids.c.task_id)
        )
        tasks = self.session.scalars(
            select(Task)
            .join(ids, Task.task_id == ids.c.task_id)
            .order_by(Task.created_at, Task.task_id)
        ).all()
        nodes = {task.task_id: TaskTree(task) for task in tasks}
        for task in tasks:
            if task.task_id != task_id and task.parent_task_id is not None:
                nodes[task.parent_task_id].children.append(nodes[task.task_id])
        return nodes.get(task_id)

    def update_task_status(self, task_id: str, status: str) -> Task | None:
        if status not in TASK_ACTIVE_STATUSES + TASK_TERMINAL_STATUSES:
            raise ValueError(f"未知任务状态：{status}")
        task = self._get_for_update(task_id)
        if task is None or task.status == status:
            return task
        now = utc_now()
        return self._apply_changes(
            task,
            {
                "status": status,
                "updated_at": now,
                "finished_at": now if status in TASK_TERMINAL_STATUSES else None,
            },
        )

    def _validate_create(self, data: Mapping[str, Any]) -> None:
        super()._validate_create(data)
        parent_task_id = data.get("parent_task_id")
        if parent_task_id is None:
            return
        parent = self.get(parent_task_id)
        if parent is None:
            raise LookupError(f"上级任务不存在：{parent_task_id}")
        if parent.conversation_id != data["conversation_id"]:
            raise ValueError("上下级任务必须属于同一会话。")
