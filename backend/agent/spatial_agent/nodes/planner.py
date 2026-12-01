"""空间任务的技能级规划节点。"""

from collections.abc import Iterable
from typing import Any

from backend.agent.spatial_agent.nodes.planner_prompt import build_skill_planning_prompt
from backend.agent.spatial_agent.schemas import SkillPlan, SpatialAgentTask
from backend.agent.spatial_agent.state import ExecutionIssue, ReviewResult, SpatialAgentState
from backend.skills.planner_llm_strategy import PlanLLMStrategy
from backend.utils.logger import get_logger
from backend.utils.paths import resolve_file_path

logger = get_logger("spatial_agent.planner")


def _missing_inputs(state: SpatialAgentState) -> list[ExecutionIssue]:
    """检查委托中已声明的必需数据，以及两个 Skill 可接受的文件入口。"""
    task = state.task
    issues = [
        issue for issue in state.current_issues
        if issue.kind == "missing_input" and issue.step_id is None
    ]
    paths = [(ref.data_id, ref.data_path) for ref in task.input_refs]
    for context in (task.task_context, task.analysis_scope):
        dataset_paths = context.get("dataset_paths", {})
        if isinstance(dataset_paths, dict):
            paths.extend(dataset_paths.items())
        else:
            issues.append(ExecutionIssue(
                kind="missing_input", message="dataset_paths 需提供数据名称与文件路径。"
            ))
    if not paths and not issues:
        issues.append(ExecutionIssue(
            kind="missing_input", message="请补充空间分析或统计所需的数据引用。"
        ))
    for name, path in paths:
        try:
            if not isinstance(path, str) or not path.strip():
                raise ValueError("路径为空或格式无效")
            resolve_file_path(path)
        except (OSError, ValueError) as exc:
            issues.append(ExecutionIssue(
                kind="missing_input", message=f"请检查或补充数据 {name}：{exc}"
            ))
    return issues


def _replan_feedback(
    state: SpatialAgentState, previous_plan: SkillPlan
) -> list[ExecutionIssue]:
    feedback = list(state.current_issues)
    if state.review.status == "failed" and state.review.reason:
        feedback.append(ExecutionIssue(message=state.review.reason))
    for step in previous_plan.steps:
        record = state.step_states.get(step.step_id)
        if record and record.review.status == "failed" and record.review.reason:
            feedback.append(
                ExecutionIssue(step_id=step.step_id, message=record.review.reason)
            )
    human = state.human_review
    if human.status == "answered" and human.decision == "retry" and human.feedback:
        for step_id in human.step_ids or [None]:
            feedback.append(ExecutionIssue(step_id=step_id, message=human.feedback))
    if not feedback:
        raise ValueError("重新规划需要 review、human_review 或当前问题提供退回原因。")
    return feedback


def _replace_used_step_ids(plan: SkillPlan, used_ids: set[str]) -> SkillPlan:
    reserved_ids = used_ids | {step.step_id for step in plan.steps}
    replacements = {}
    for step in plan.steps:
        if step.step_id in used_ids:
            suffix = 2
            new_id = f"{step.step_id}_{suffix}"
            while new_id in reserved_ids:
                suffix += 1
                new_id = f"{step.step_id}_{suffix}"
            replacements[step.step_id] = new_id
            reserved_ids.add(new_id)

    if not replacements:
        return plan
    return SkillPlan(
        steps=[
            step.model_copy(
                update={
                    "step_id": replacements.get(step.step_id, step.step_id),
                    "depends_on": [
                        replacements.get(parent, parent) for parent in step.depends_on
                    ],
                }
            )
            for step in plan.steps
        ]
    )


class SpatialAgentPlanner:
    """调用规划模型，并为子图核对任务输入和切换当前计划。"""

    def __init__(self, llm_strategy: PlanLLMStrategy):
        self.llm_strategy = llm_strategy

    async def plan(
        self,
        task: SpatialAgentTask,
        previous_plan: SkillPlan | None = None,
        feedback: tuple[ExecutionIssue, ...] = (),
        *,
        used_step_ids: Iterable[str] = (),
    ) -> SkillPlan:
        """根据委托任务生成完整的技能计划。"""
        prompt = build_skill_planning_prompt(task, previous_plan, feedback)
        plan = await self.llm_strategy.generate_structured_plan(prompt, SkillPlan)

        if previous_plan is None:
            return plan
        used_ids = set(used_step_ids) | {step.step_id for step in previous_plan.steps}
        return _replace_used_step_ids(plan, used_ids)

    async def skill_plan(
        self, state: SpatialAgentState
    ) -> dict[str, Any]:
        """返回计划节点负责写入的 LangGraph 状态更新。"""
        if any(record.status == "running" for record in state.step_states.values()):
            raise ValueError("仍有技能正在执行，暂不能替换计划。")
        if (
            state.human_review.status == "waiting"
            or state.human_review.decision == "abort"
        ):
            raise ValueError("当前人工处置状态不允许规划。")

        update = dict(
            current_plan=None,
            current_step_ids=[],
            next_step_ids=[],
            final_result=None,
            status="reviewing",
        )
        issues = _missing_inputs(state)
        if issues:
            return dict(update, current_issues=issues)

        previous_plan = state.current_plan
        feedback = []
        if previous_plan is not None:
            feedback = _replan_feedback(state, previous_plan)
        # 等待模型生成完整计划后再写入状态。规划异常交给核验节点处理。
        try:
            plan = await self.plan(
                state.task,
                previous_plan,
                tuple(feedback),
                used_step_ids=state.step_states,
            )
        except Exception as exc:
            logger.exception("空间任务规划失败，task_id=%s", state.task.task_id)
            issue = ExecutionIssue(kind="fatal", message=f"技能规划失败：{exc}")
            return dict(update, current_issues=[issue], replan_feedback=feedback)
        logger.debug(
            f"spatial agent规划出的skill结果：{plan.model_dump_json(indent=2)}"
        )
        return dict(
            update,
            current_plan=plan,
            status="executing",
            review=ReviewResult(),
            current_issues=[],
            next_step_ids=state.model_copy(
                update={"current_plan": plan, "status": "executing"}
            ).get_ready_step_ids(),
            replan_feedback=feedback,
            replan_count=state.replan_count + (previous_plan is not None),
        )
