"""Supervisor 派发空间子智能体任务节点（占位实现）。"""

from datetime import datetime
from typing import Any

from backend.agent.master_agent.state import SupervisorState
from backend.utils.logger import get_logger

logger = get_logger("master_agent.run_spatial_agent")


async def run_spatial_agent(state: SupervisorState) -> dict[str, Any]:
    """预留节点：先模拟进入并推进主流程状态。"""

    task = state.delegated_tasks.spatial_task
    if task is None:
        logger.info("未分配 spatial_task，跳过空间子智能体派发。")
        return {"updated_at": datetime.now()}

    logger.info(
        "占位派发 spatial_task task_id=%s run_id=%s", task.task_id, state.run_id
    )
    next_step = (
        "run_policy"
        if state.delegated_tasks.policy_task is not None
        else "review_evidence"
    )
    return {
        "status": "waiting_agents",
        "current_step": next_step,
        "updated_at": datetime.now(),
    }
