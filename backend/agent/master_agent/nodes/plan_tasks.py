"""Supervisor 的任务分解与委托节点。"""

from collections.abc import Sequence
from datetime import datetime
from typing import Any

from backend.agent.master_agent.nodes.planner_prompt import (
    build_supervisor_planning_prompt,
)
from backend.agent.master_agent.schemas import MessageContext, UserRequest
from backend.agent.master_agent.state import (
    DelegatedTasks,
    HumanFeedback,
    SupervisorIssue,
    SupervisorState,
)
from backend.skills.planner_llm_strategy import PlanLLMStrategy
from backend.utils.logger import get_logger

logger = get_logger("master_agent.plan_tasks")


def _has_delegated_tasks(tasks: DelegatedTasks | None) -> bool:
    return tasks is not None and (
        tasks.spatial_task is not None or tasks.policy_task is not None
    )


class SupervisorPlanner:
    """调用 LLM 生成 DelegatedTasks，并返回 LangGraph 状态更新。"""

    def __init__(self, llm_strategy: PlanLLMStrategy):
        self.llm_strategy = llm_strategy

    async def plan(
        self,
        user_request: UserRequest,
        message_context: MessageContext | None = None,
        human_feedback: HumanFeedback | None = None,
        replan_feedback: Sequence[SupervisorIssue] = (),
        previous_plan: DelegatedTasks | None = None,
    ) -> DelegatedTasks:
        """根据上下文生成对子 Agent 的委托任务。"""

        prompt = build_supervisor_planning_prompt(
            user_request=user_request,
            message_context=message_context,
            human_feedback=human_feedback,
            replan_feedback=replan_feedback,
            previous_plan=previous_plan,
        )
        return await self.llm_strategy.generate_structured_plan(prompt, DelegatedTasks)

    async def plan_tasks(self, state: SupervisorState) -> dict[str, Any]:
        """LangGraph 节点：规划并写入 delegated_tasks。"""

        if state.human_feedback.status == "waiting":
            return {
                "status": "waiting_human",
                "next_step": "request_human_feedback",
                "updated_at": datetime.now(),
            }

        if state.human_feedback.decision == "abort":
            issue = SupervisorIssue(
                stage="human_review",
                message="人工终止本轮任务，停止规划。",
                retryable=False,
            )
            return {
                "status": "failed",
                "next_step": "finish",
                "issues": [*state.issues, issue],
                "updated_at": datetime.now(),
            }

        if state.replan_feedback and state.replan_count >= state.max_replans:
            issue = SupervisorIssue(
                stage="planning",
                message=(
                    "已达到最大重规划次数，无法继续根据 replan_feedback 自动重规划。"
                ),
                retryable=False,
            )
            return {
                "status": "failed",
                "next_step": "finish",
                "issues": [*state.issues, issue],
                "updated_at": datetime.now(),
            }

        previous_plan = (
            state.delegated_tasks
            if _has_delegated_tasks(state.delegated_tasks)
            else None
        )
        replan_feedback = tuple(state.replan_feedback)

        try:
            delegated_tasks = await self.plan(
                user_request=state.user_request,
                message_context=state.planning_context,
                human_feedback=state.human_feedback,
                replan_feedback=replan_feedback,
                previous_plan=previous_plan,
            )
            logger.info(
                "Supervisor 节点：规划任务成功，message_id=%s,任务delegated_tasks=%s",
                state.message_id,
                delegated_tasks.model_dump_json(indent=2),
            )
        except Exception as exc:
            logger.exception("Supervisor 任务规划失败，message_id=%s", state.message_id)
            issue = SupervisorIssue(
                stage="planning",
                message=f"任务规划失败：{exc}",
                retryable=state.replan_count < state.max_replans,
            )
            return {
                "status": "failed",
                "next_step": "finish",
                "issues": [*state.issues, issue],
                "updated_at": datetime.now(),
            }

        if delegated_tasks.clarification_question:
            issue = SupervisorIssue(
                stage="planning",
                message=delegated_tasks.clarification_question,
                retryable=True,
            )
            return {
                "delegated_tasks": delegated_tasks,
                "status": "waiting_human",
                "next_step": "request_human_feedback",
                "issues": [*state.issues, issue],
                "human_feedback": HumanFeedback(
                    status="waiting",
                    question=delegated_tasks.clarification_question,
                ),
                "updated_at": datetime.now(),
            }

        if not _has_delegated_tasks(delegated_tasks):
            issue = SupervisorIssue(
                stage="planning",
                message="当前信息不足以分配子 Agent 任务，请补充研究对象、范围或预期输出。",
                retryable=True,
            )
            return {
                "status": "waiting_human",
                "next_step": "request_human_feedback",
                "issues": [*state.issues, issue],
                "human_feedback": HumanFeedback(
                    status="waiting",
                    question=issue.message,
                ),
                "updated_at": datetime.now(),
            }

        is_replan = previous_plan is not None and (
            bool(replan_feedback) or state.human_feedback.status == "answered"
        )
        next_step = "review_evidence"
        if delegated_tasks.spatial_task is not None:
            next_step = "run_spatial_agent"
        elif delegated_tasks.policy_task is not None:
            next_step = "run_policy"

        updates: dict[str, Any] = {
            "delegated_tasks": delegated_tasks,
            "status": "dispatching",
            "next_step": next_step,
            "issues": [issue for issue in state.issues if issue.stage != "planning"],
            "replan_feedback": [],
            "updated_at": datetime.now(),
        }
        if is_replan:
            updates["replan_count"] = state.replan_count + 1
        if state.human_feedback.status == "answered":
            updates["human_feedback"] = HumanFeedback()

        return updates
