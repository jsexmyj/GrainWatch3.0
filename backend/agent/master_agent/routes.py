"""Supervisor 主图路由规则。"""

from typing import Literal

from backend.agent.master_agent.state import SupervisorState


def _has_spatial_task(state: SupervisorState) -> bool:
    return state.delegated_tasks.spatial_task is not None


def _has_policy_task(state: SupervisorState) -> bool:
    return state.delegated_tasks.policy_task is not None


def route_after_plan(
    state: SupervisorState,
) -> Literal["run_spatial", "run_policy", "human", "end"]:
    """根据规划结果决定下一步：先空间，再政策，最后核验。"""

    if state.status == "failed" or state.next_step == "finish":
        return "end"
    if state.status == "waiting_human" or state.next_step == "request_human_feedback":
        return "human"

    if _has_spatial_task(state):
        return "run_spatial"
    if _has_policy_task(state):
        return "run_policy"
    return "end"


def route_after_spatial(
    state: SupervisorState,
) -> Literal["run_policy", "review", "human", "end"]:
    """空间节点之后：若有政策任务继续派发，否则进入核验。"""

    if state.status == "failed" or state.next_step == "finish":
        return "end"
    if (
        state.status == "waiting_human"
        or state.next_step == "request_human_feedback"
        or state.human_feedback.status == "waiting"
    ):
        return "human"
    if _has_policy_task(state):
        return "run_policy"
    return "review"


def route_after_policy(
    state: SupervisorState,
) -> Literal["review", "human", "end"]:
    """政策节点之后：可根据子图结果进入人工补充或证据核验。"""

    if state.status == "failed" or state.next_step == "finish":
        return "end"
    if (
        state.status == "waiting_human"
        or state.next_step == "request_human_feedback"
        or state.human_feedback.status == "waiting"
    ):
        return "human"
    return "review"


def route_after_review(
    state: SupervisorState,
) -> Literal["plan", "human", "report", "end"]:
    """根据核验结论决定重规划、人工确认、出报告或结束。"""

    bundle = state.evidence_bundle
    if bundle is None:
        return "end"

    if bundle.validation_status == "blocked":
        return "human"
    if bundle.validation_status == "partial":
        return "plan"
    if bundle.validation_status == "passed":
        return "report"
    return "end"


def route_after_human_feedback(
    state: SupervisorState,
) -> Literal["plan", "end"]:
    """人工反馈后：continue/replan 回到 plan，abort 结束。"""

    decision = state.human_feedback.decision
    if decision in {"continue", "replan"}:
        return "plan"
    return "end"
