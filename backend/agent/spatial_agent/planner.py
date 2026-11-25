"""空间任务的技能级规划节点。"""

from collections.abc import Iterable

from backend.agent.spatial_agent.planner_prompt import build_skill_planning_prompt
from backend.agent.spatial_agent.schemas import SkillPlan, SpatialAgentTask
from backend.agent.spatial_agent.state import ExecutionIssue, SpatialAgentState
from backend.skills.planner_llm_strategy import PlanLLMStrategy


def _replan_feedback(
    state: SpatialAgentState, previous_plan: SkillPlan
) -> list[ExecutionIssue]:
    feedback = list(state.current_issues)
    if state.review.status == "failed" and state.review.reason:
        feedback.append(ExecutionIssue(message=state.review.reason))
    for step in previous_plan.steps:
        record = state.step_states.get(step.step_id)
        if record and record.review.status == "failed" and record.review.reason:
            feedback.append(ExecutionIssue(step_id=step.step_id, message=record.review.reason))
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
    return SkillPlan(steps=[
        step.model_copy(update={
            "step_id": replacements.get(step.step_id, step.step_id),
            "depends_on": [replacements.get(parent, parent) for parent in step.depends_on],
        })
        for step in plan.steps
    ])


class SpatialAgentPlanner:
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
    ) -> dict[str, SkillPlan | list[ExecutionIssue]]:
        """返回计划节点负责写入的 LangGraph 状态更新。"""
        if any(record.status == "running" for record in state.step_states.values()):
            raise ValueError("仍有技能正在执行，暂不能替换计划。")
        if state.human_review.status == "waiting" or state.human_review.decision == "abort":
            raise ValueError("当前人工处置状态不允许规划。")

        previous_plan = state.current_plan
        feedback = []
        if previous_plan is None:
            plan = await self.plan(state.task)
        else:
            feedback = _replan_feedback(state, previous_plan)
            plan = await self.plan(
                state.task, previous_plan, tuple(feedback), used_step_ids=state.step_states
            )

        return {"current_plan": plan, "replan_feedback": feedback}
