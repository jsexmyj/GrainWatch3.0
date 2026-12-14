from typing import Any, Literal
from pydantic import BaseModel, Field, SerializeAsAny

from backend.agent.base_schemas import BaseAgentEvidence, DataRef


class UserRequest(BaseModel):
    """本次用户请求。"""

    text: str = Field(description="用户本轮提出的需求")
    input_refs: list[DataRef] = Field(
        default_factory=list,
        description="用户提供的数据引用",
    )
    constraints: dict[str, Any] = Field(
        default_factory=dict,
        description="用户明确提出的业务约束",
    )


# 待定，有state管理
class PlanningContext(BaseModel):
    """提供给 Supervisor Planner 的规划上下文。"""

    current_request: UserRequest

    conversation_summary: str = Field(
        default="",
        description="此前对话中与当前任务有关的摘要，对话变长时使用",
    )

    confirmed_requirements: dict[str, Any] = Field(
        default_factory=dict,
        description="此前已经确认、当前仍然有效的条件",
    )

    relevant_history: list[str] = Field(
        default_factory=list,
        description="与本轮任务有关的近期对话信息",
    )


class EvidenceIssue(BaseModel):
    """Supervisor 核验中发现的缺失项或冲突项。"""

    requirement: str = Field(description="缺失要求或冲突项描述。")
    evidence_ids: list[str] = Field(
        default_factory=list,
        description="关联证据标识，如 data_id、evidence_id。",
    )


class EvidenceBundle(BaseModel):
    """Supervisor 汇总后的证据集合与核验结论。"""

    items: list[SerializeAsAny[BaseAgentEvidence]] = Field(
        default_factory=list,
        description="空间与政策子智能体返回的原始证据。",
    )
    validation_status: Literal["passed", "partial", "blocked"] = Field(
        description="核验状态：通过、部分通过或阻断。"
    )
    missing_requirements: list[EvidenceIssue] = Field(
        default_factory=list,
        description="未满足的需求项及其关联证据标识。",
    )
    conflicts: list[EvidenceIssue] = Field(
        default_factory=list,
        description="冲突项及其关联证据标识。",
    )
