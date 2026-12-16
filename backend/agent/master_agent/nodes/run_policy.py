"""Supervisor 派发政策子智能体任务节点（占位实现）。"""

from datetime import datetime
from typing import Any

from backend.agent.master_agent.state import SupervisorState
from backend.utils.logger import get_logger

logger = get_logger("master_agent.run_policy")


async def run_policy(state: SupervisorState) -> dict[str, Any]:
    """预留节点：先模拟进入并推进主流程状态。"""

    task = state.delegated_tasks.policy_task
    if task is None:
        logger.info("未分配 policy_task，跳过政策子智能体派发。")
        return {"updated_at": datetime.now()}

    logger.info("占位派发 policy_task task_id=%s run_id=%s", task.task_id, state.run_id)
    return {
        "status": "waiting_agents",
        "current_step": "review_evidence",
        "updated_at": datetime.now(),
    }
