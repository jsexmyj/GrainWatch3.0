"""根据规划和核验的状态更新选择子图下一条边。"""

from typing import Literal

from backend.agent.spatial_agent.state import SpatialAgentState


def route_after_plan(state: SpatialAgentState) -> Literal["run", "review"]:
    """有可执行计划时调用 Skill，缺输入或规划异常则交给核验。"""
    return "run" if state.current_plan is not None else "review"


def route_after_review(state: SpatialAgentState) -> Literal["plan", "evidence", "end"]:
    """正常完成或执行后需人工时汇总证据；其他终止情形直接结束。"""
    if state.review.action in {"retry", "replan"}:
        return "plan"
    if state.review.status == "passed" or (
        state.review.action == "human" and state.current_plan is not None
    ):
        return "evidence"
    return "end"
