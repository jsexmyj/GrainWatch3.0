from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, TypedDict

if TYPE_CHECKING:
    from backend.agent.base_schemas import BaseAgentEvidence, DataRef
    from backend.agent.spatial_agent.state import ExecutionIssue
    from backend.infrastructure.tool_manager.base import ToolResult
    from backend.skills.base_schemas import BaseSkillEvidence


class EvidenceFields(TypedDict):
    facts: list[str]
    data_ids: list[str]
    source_evidence_ids: list[str]


def execution_details(
    *,
    tool_result: ToolResult | None = None,
    issues: Sequence[ExecutionIssue] = (),
    action: str | None = None,
) -> dict[str, Any]:
    """提取可写入 executions.details 的运行结果与问题。"""
    details: dict[str, Any] = {}
    if tool_result is not None:
        result = tool_result.model_dump(mode="json", include={"metadata", "error"})
        details["tool_result_metadata"] = result["metadata"]
        if result["error"] is not None:
            details["error"] = {"message": result["error"]}
    if issues:
        details["issues"] = [issue.model_dump(mode="json") for issue in issues]
    if action is not None:
        details["action"] = action
    return details


def evidence_fields(
    evidence: BaseSkillEvidence | BaseAgentEvidence,
    *,
    data_refs: Sequence[DataRef] = (),
    source_evidence_ids: Sequence[str] = (),
) -> EvidenceFields:
    """提取事实和调用方确认采用的来源，可传给 create_evidence。"""
    return {
        "facts": list(evidence.facts),
        "data_ids": [ref.data_id for ref in data_refs],
        "source_evidence_ids": list(source_evidence_ids),
    }
