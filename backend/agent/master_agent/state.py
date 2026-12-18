"""Supervisor状态定义。"""

from datetime import datetime
from typing import List, Literal

from pydantic import BaseModel, Field

from backend.agent.knowledge_agent.schemas import (
    PolicyAgentEvidence,
    PolicyItem,
    PolicyAgentTask,
)
from backend.agent.master_agent.schemas import (
    EvidenceBundle,
    MessageContext,
    UserRequest,
)
from backend.agent.spatial_agent.schemas import (
    SpatialAgentEvidence,
    SpatialAgentTask,
)
from backend.agent.base_schemas import DataRef


class SupervisorIssue(BaseModel):
    """Supervisor 在规划、核验或出报告阶段发现的问题。"""

    stage: Literal[
        "planning",
        "dispatch",
        "evidence_review",
        "reporting",
        "human_review",
    ] = "planning"
    message: str = Field(description="问题描述。")
    evidence_ids: list[str] = Field(
        default_factory=list,
        description="关联证据标识，如 data_id、evidence_id。",
    )
    retryable: bool = Field(default=False, description="是否允许自动重规划。")


class HumanFeedback(BaseModel):
    """等待人工补充或确认时使用的状态。"""

    status: Literal["not_required", "waiting", "answered"] = "not_required"
    question: str | None = Field(default=None, description="需要人工回答的问题。")
    feedback: str | None = Field(default=None, description="人工回复内容。")
    decision: Literal["replan", "continue", "abort"] | None = Field(
        default=None,
        description="人工决策：重规划、继续或终止。",
    )


class DelegatedTasks(BaseModel):
    """Supervisor 为子智能体分配的任务快照。"""

    clarification_question: str | None = Field(
        default=None,
        description="若关键信息不足，返回需要人工补充或确认的问题。",
    )

    spatial_task: SpatialAgentTask | None = Field(
        default=None,
        description="分配给空间子智能体的任务。",
    )
    policy_task: PolicyAgentTask | None = Field(
        default=None,
        description="分配给政策子智能体的任务。",
    )


class SupervisorState(BaseModel):
    """一次用户消息在 Supervisor 图中的完整运行状态。"""

    session_id: str = Field(min_length=1, description="会话标识。")
    message_id: str = Field(min_length=1, description="本轮消息标识。")
    run_id: str = Field(min_length=1, description="本轮 Supervisor 运行标识。")

    user_request: UserRequest
    planning_context: MessageContext

    status: Literal[
        "pending",
        "planning",
        "dispatching",
        "waiting_agents",
        "reviewing_evidence",
        "waiting_human",
        "reporting",
        "success",
        "partial",
        "failed",
    ] = "pending"
    next_step: Literal[
        "plan_tasks",
        "run_spatial_agent",
        "run_policy",
        "review_evidence",
        "request_human_feedback",
        "generate_report",
        "finish",
    ] = "plan_tasks"

    delegated_tasks: DelegatedTasks = Field(default_factory=DelegatedTasks)

    spatial_evidence: SpatialAgentEvidence | None = Field(
        default=None,
        description="空间子智能体返回证据。",
    )
    policy_evidence: PolicyAgentEvidence | None = Field(
        default=None,
        description="政策子智能体返回证据。",
    )
    evidence_bundle: EvidenceBundle | None = Field(
        default=None,
        description="Supervisor 对原始证据核验后的状态与异常项记录。",
    )

    merged_facts: List[str] = Field(
        default_factory=list,
        description="用于报告生成的最终事实集合。",
    )
    output_refs: List[DataRef] = Field(
        default_factory=list,
        description="空间分析结果等可视化文件索引。",
    )
    policy_items: List[PolicyItem] = Field(
        default_factory=list,
        description="用于报告引用的政策条款明细（文件名、条款、原文等）。",
    )
    report_ref: DataRef | None = Field(
        default=None,
        description="最终监管报告文件索引。",
    )

    human_feedback: HumanFeedback = Field(default_factory=HumanFeedback)

    max_replans: int = Field(default=2, ge=0, description="最大重规划次数。")
    replan_count: int = Field(default=0, ge=0, description="已执行的重规划次数。")
    replan_feedback: List[SupervisorIssue] = Field(
        default_factory=list,
        description="触发重规划的原因记录。",
    )

    issues: List[SupervisorIssue] = Field(
        default_factory=list,
        description="当前待处理问题。",
    )
    created_at: datetime | None = Field(default=None)
    updated_at: datetime | None = Field(default=None)
