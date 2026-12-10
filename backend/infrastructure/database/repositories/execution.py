from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from sqlalchemy import any_, extract, func, or_, select
from sqlalchemy.orm import aliased

from backend.infrastructure.database.models.base import utc_now
from backend.infrastructure.database.models import DataAsset, Evidence, Execution
from backend.infrastructure.database.models.execution import (
    EXECUTION_ACTIVE_STATUSES,
    EXECUTION_TERMINAL_STATUSES,
)
from backend.infrastructure.database.repositories.base import BaseRepository


@dataclass(frozen=True)
class ExecutionTrace:
    execution_id: str
    executions: list[Execution]
    assets: list[DataAsset]
    evidences: list[Evidence]


@dataclass(frozen=True)
class ExecutionMetrics:
    total: int
    finished: int
    succeeded: int
    retries: int
    success_rate: float | None
    average_duration_seconds: float | None


class ExecutionRepository(BaseRepository[Execution]):
    model = Execution
    reuse_on_conflict = True
    replay_mutable_fields = frozenset({"status", "details", "finished_at"})

    def start_execution(
        self,
        execution_id: str,
        task_id: str,
        component_type: str,
        component_name: str,
        *,
        parent_execution_id: str | None = None,
        retry_of_execution_id: str | None = None,
        depends_on_execution_ids: Sequence[str] = (),
        input_data_ids: Sequence[str] = (),
        input_parameters: Mapping[str, Any] | None = None,
    ) -> Execution:
        return self.create(
            {
                "execution_id": execution_id,
                "task_id": task_id,
                "parent_execution_id": parent_execution_id,
                "retry_of_execution_id": retry_of_execution_id,
                "depends_on_execution_ids": list(depends_on_execution_ids),
                "component_type": component_type,
                "component_name": component_name,
                "input_data_ids": list(input_data_ids),
                "input_parameters": dict(input_parameters or {}),
                "status": "running",
            }
        )

    def finish_execution(
        self, execution_id: str, status: str, details: Mapping[str, Any]
    ) -> Execution | None:
        if status not in EXECUTION_TERMINAL_STATUSES:
            raise ValueError(f"状态 {status} 不是执行终态。")
        return self._set_status(execution_id, status, details)

    def update_execution_status(
        self, execution_id: str, status: str, details: Mapping[str, Any] | None = None
    ) -> Execution | None:
        if status not in EXECUTION_ACTIVE_STATUSES:
            raise ValueError(f"状态 {status} 不是执行非终态。")
        return self._set_status(execution_id, status, details)

    def list_executions(self, task_id: str) -> list[Execution]:
        return self.list(
            {"task_id": task_id}, (Execution.started_at, Execution.execution_id)
        )

    def list_child_executions(self, execution_id: str) -> list[Execution]:
        return self.list(
            {"parent_execution_id": execution_id},
            (Execution.started_at, Execution.execution_id),
        )

    def list_failed_executions(self, task_id: str) -> list[Execution]:
        statement = (
            select(Execution)
            .where(
                Execution.task_id == task_id,
                Execution.status.in_(("failed", "blocked")),
            )
            .order_by(Execution.started_at, Execution.execution_id)
        )
        return list(self.session.scalars(statement))

    def trace_execution(self, execution_id: str) -> ExecutionTrace | None:
        ids = (
            select(Execution.execution_id)
            .where(Execution.execution_id == execution_id)
            .cte(recursive=True)
        )
        preceding = aliased(Execution)
        # 使用 UNION 去重，同一个前序执行可能通过多条链路被引用。
        ids = ids.union(
            select(preceding.execution_id)
            .select_from(ids)
            .join(Execution, Execution.execution_id == ids.c.execution_id)
            .join(
                preceding,
                or_(
                    preceding.execution_id == Execution.parent_execution_id,
                    preceding.execution_id == Execution.retry_of_execution_id,
                    preceding.execution_id == any_(Execution.depends_on_execution_ids),
                ),
            )
        )
        executions = list(
            self.session.scalars(
                select(Execution)
                .join(ids, Execution.execution_id == ids.c.execution_id)
                .order_by(Execution.started_at, Execution.execution_id)
            )
        )
        if not executions:
            return None

        execution_ids = [execution.execution_id for execution in executions]
        input_data_ids = {
            data_id for execution in executions for data_id in execution.input_data_ids
        }
        assets = list(
            self.session.scalars(
                select(DataAsset)
                .where(
                    or_(
                        DataAsset.data_id.in_(input_data_ids),
                        DataAsset.producer_execution_id.in_(execution_ids),
                    )
                )
                .order_by(DataAsset.created_at, DataAsset.data_id)
            )
        )
        evidences = list(
            self.session.scalars(
                select(Evidence)
                .where(Evidence.execution_id.in_(execution_ids))
                .order_by(Evidence.created_at, Evidence.evidence_id)
            )
        )
        return ExecutionTrace(execution_id, executions, assets, evidences)

    def get_execution_metrics(
        self,
        task_id: str | None = None,
        *,
        component_type: str | None = None,
        component_name: str | None = None,
    ) -> ExecutionMetrics:
        """成功率按已结束的执行计算，耗时以秒计。"""
        statement = select(
            func.count(Execution.execution_id),
            func.count(Execution.finished_at),
            func.count().filter(Execution.status == "succeeded"),
            func.count(Execution.retry_of_execution_id),
            func.avg(extract("epoch", Execution.finished_at - Execution.started_at)),
        )
        if task_id is not None:
            statement = statement.where(Execution.task_id == task_id)
        if component_type is not None:
            statement = statement.where(Execution.component_type == component_type)
        if component_name is not None:
            statement = statement.where(Execution.component_name == component_name)

        total, finished, succeeded, retries, average_seconds = self.session.execute(
            statement
        ).one()
        return ExecutionMetrics(
            total=total,
            finished=finished,
            succeeded=succeeded,
            retries=retries,
            success_rate=succeeded / finished if finished else None,
            average_duration_seconds=(
                float(average_seconds) if average_seconds is not None else None
            ),
        )

    def _set_status(
        self, execution_id: str, status: str, details: Mapping[str, Any] | None
    ) -> Execution | None:
        execution = self._get_for_update(execution_id)
        if execution is None:
            return None

        next_details = execution.details if details is None else dict(details)
        if execution.status == status and execution.details == next_details:
            return execution
        if execution.finished_at is not None:
            raise ValueError("已结束的执行记录不可修改，重试需要新建执行记录。")

        return self._apply_changes(
            execution,
            {
                "status": status,
                "details": next_details,
                "finished_at": (
                    utc_now() if status in EXECUTION_TERMINAL_STATUSES else None
                ),
            },
        )
