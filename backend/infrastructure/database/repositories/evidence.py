from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy import any_, select
from sqlalchemy.orm import aliased

from backend.infrastructure.database.models import (
    DataAsset,
    Evidence,
    Execution,
    Message,
)
from backend.infrastructure.database.repositories.base import BaseRepository
from backend.infrastructure.database.repositories.data_asset import DataAssetRepository


@dataclass(frozen=True)
class EvidenceTrace:
    root_evidence_ids: list[str]
    evidences: list[Evidence]
    assets: list[DataAsset]
    executions: list[Execution]


class EvidenceRepository(BaseRepository[Evidence]):
    model = Evidence
    reuse_on_conflict = True

    def create_evidence(
        self,
        evidence_id: str,
        execution_id: str,
        facts: list[str],
        data_ids: Sequence[str] = (),
        source_evidence_ids: Sequence[str] = (),
    ) -> Evidence:
        return self.create(
            {
                "evidence_id": evidence_id,
                "execution_id": execution_id,
                "facts": list(facts),
                "data_ids": list(data_ids),
                "source_evidence_ids": list(source_evidence_ids),
            }
        )

    def get_evidence(self, evidence_id: str) -> Evidence | None:
        return self.get(evidence_id)

    def list_evidences(self, execution_id: str) -> list[Evidence]:
        return self.list(
            {"execution_id": execution_id}, (Evidence.created_at, Evidence.evidence_id)
        )

    def list_task_evidences(self, task_id: str) -> list[Evidence]:
        statement = (
            select(Evidence)
            .join(Execution, Evidence.execution_id == Execution.execution_id)
            .where(Execution.task_id == task_id)
            .order_by(Evidence.created_at, Evidence.evidence_id)
        )
        return list(self.session.scalars(statement))

    def trace_evidence(self, evidence_id: str) -> EvidenceTrace | None:
        trace = self._trace_evidences([evidence_id])
        return trace if trace.evidences else None

    def get_report_evidence(self, message_id: str) -> EvidenceTrace | None:
        message = self.session.get(Message, message_id)
        if message is None:
            return None
        return self._trace_evidences(message.evidence_ids)

    def _trace_evidences(self, evidence_ids: list[str]) -> EvidenceTrace:
        if not evidence_ids:
            return EvidenceTrace([], [], [], [])

        ids = (
            select(Evidence.evidence_id)
            .where(Evidence.evidence_id.in_(evidence_ids))
            .cte(recursive=True)
        )
        source = aliased(Evidence)
        ids = ids.union(
            select(source.evidence_id)
            .select_from(ids)
            .join(Evidence, Evidence.evidence_id == ids.c.evidence_id)
            .join(source, source.evidence_id == any_(Evidence.source_evidence_ids))
        )
        evidences = list(
            self.session.scalars(
                select(Evidence)
                .join(ids, Evidence.evidence_id == ids.c.evidence_id)
                .order_by(Evidence.created_at, Evidence.evidence_id)
            )
        )
        data_ids = list(
            dict.fromkeys(
                data_id for evidence in evidences for data_id in evidence.data_ids
            )
        )
        execution_ids = {evidence.execution_id for evidence in evidences}
        executions = list(
            self.session.scalars(
                select(Execution)
                .where(Execution.execution_id.in_(execution_ids))
                .order_by(Execution.started_at, Execution.execution_id)
            )
        )
        return EvidenceTrace(
            list(evidence_ids),
            evidences,
            DataAssetRepository(self.session).get_assets(data_ids),
            executions,
        )
