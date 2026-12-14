"""组装技能任务，按依赖顺序完成本轮调用并记录每一步的结果。"""

from datetime import datetime, timezone
from graphlib import TopologicalSorter
from typing import TYPE_CHECKING, Any

from backend.agent.base_schemas import build_spatial_coverage_from_scope
from backend.agent.spatial_agent.schemas import SkillStep
from backend.agent.spatial_agent.state import (
    ExecutionIssue,
    SkillExecutionState,
    SpatialAgentState,
)
from backend.skills.quantitative_skill.errors import QuantitativeDataError
from backend.skills.quantitative_skill.schemas import QuantitativeSkillTask
from backend.skills.spatial_skill.schemas import SpatialSkillTask
from backend.utils.logger import get_logger

if TYPE_CHECKING:
    from backend.skills.quantitative_skill.quantitative_skill import QuantitativeSkill
    from backend.skills.spatial_skill.spatial_skill import SpatialSkill


logger = get_logger("spatial_agent.run_skill")


def _task_arguments(
    state: SpatialAgentState,
    step: SkillStep,
    results: dict[str, SkillExecutionState],
) -> dict[str, Any]:
    """向 Skill 传递原始输入、直接依赖的产物和任务约束。"""
    task = state.task
    inputs = {ref.data_id: ref for ref in task.input_refs}
    context = dict(task.task_context)
    if task.research_period is not None:
        period_payload = task.research_period.model_dump(mode="json")
        context["research_period"] = period_payload
        context["required_data_period"] = period_payload
    coverage = build_spatial_coverage_from_scope(task.analysis_scope)
    if coverage is not None:
        context["required_spatial_coverage"] = coverage.model_dump(mode="json")
    if step.depends_on:
        context["dependency_facts"] = {}
        for parent in step.depends_on:
            record = results[parent]
            inputs.update((ref.data_id, ref) for ref in record.output_refs)
            if record.evidence is not None:
                context["dependency_facts"][parent] = record.evidence.facts
    return {
        "task_id": f"{task.task_id}:{state.run_id}:{step.step_id}",
        "parent_agent_task_id": task.task_id,
        "skill_name": step.skill_name,
        "objective": step.objective,
        "input_refs": list(inputs.values()),
        "task_context": context,
        "constraints": task.constraints,
        "allowed_tools": task.constraints.get("allowed_tools", []),
        "analysis_scope": task.analysis_scope,
        "required_evidence": step.required_evidence,
    }


class SkillRunner:
    """串行执行空间和量化技能，独立步骤可在其他步骤失败后继续执行。"""

    def __init__(
        self, spatial_skill: "SpatialSkill", quantitative_skill: "QuantitativeSkill"
    ):
        self.spatial_skill = spatial_skill
        self.quantitative_skill = quantitative_skill

    async def run_skill(self, state: SpatialAgentState) -> dict[str, Any]:
        """等待所有可执行步骤结束，再一次性提交本轮状态供核验。"""
        plan = state.current_plan
        if plan is None:
            raise ValueError("执行技能前需要生成计划。")
        steps = {step.step_id: step for step in plan.steps}
        order = TopologicalSorter({sid: step.depends_on for sid, step in steps.items()})
        results: dict[str, SkillExecutionState] = {}
        issues = list(state.current_issues)
        for sid in order.static_order():
            step = steps[sid]
            blocked = [
                parent
                for parent in step.depends_on
                if results[parent].status != "success"
            ]
            if blocked:
                results[sid] = SkillExecutionState(
                    status="skipped", errors=["前置步骤未成功：" + "、".join(blocked)]
                )
                continue

            started_at = datetime.now(timezone.utc)
            evidence = None
            error = None
            try:
                arguments = _task_arguments(state, step, results)
                # 顺序等待每个 Skill 返回，后续步骤才能读到它生成的文件引用。
                if step.skill_name == "spatial_skill":
                    evidence = await self.spatial_skill.execute(
                        SpatialSkillTask(**arguments)
                    )
                else:
                    evidence = await self.quantitative_skill.execute(
                        QuantitativeSkillTask(**arguments)
                    )
                error = evidence.error
            except Exception as exc:
                logger.exception("技能 %s 执行失败，step_id=%s", step.skill_name, sid)
                error = str(exc) or type(exc).__name__
                if isinstance(exc, FileNotFoundError):
                    issue = ExecutionIssue(
                        step_id=sid, message=error, kind="missing_input"
                    )
                elif isinstance(exc, TimeoutError):
                    issue = ExecutionIssue(step_id=sid, message=error, retryable=True)
                elif isinstance(exc, QuantitativeDataError):
                    issue = ExecutionIssue(step_id=sid, message=error, kind="plan")
                else:
                    issue = ExecutionIssue(step_id=sid, message=error, kind="fatal")
                issues.append(issue)

            results[sid] = SkillExecutionState(
                status=evidence.status if evidence else "failed",
                attempts=1,
                evidence=evidence,
                output_refs=evidence.output_refs if evidence else [],
                errors=[error] if error else [],
                started_at=started_at,
                finished_at=datetime.now(timezone.utc),
            )
        return {
            "status": "reviewing",
            "step_states": results,
            "current_step_ids": list(results),
            "next_step_ids": [],
            "current_issues": issues,
        }
