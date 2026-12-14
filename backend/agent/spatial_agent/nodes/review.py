"""Spatial Agent 的确定性核验节点。只使用本轮计划、执行摘要与 Skill 证据。"""

from collections.abc import Mapping, Sequence
from pathlib import PurePath
from typing import Any

from backend.agent.spatial_agent.schemas import SkillPlan, SkillStep, SpatialAgentTask
from backend.agent.spatial_agent.state import (
    ExecutionIssue,
    HumanReview,
    ReviewResult,
    SkillExecutionState,
    SpatialAgentState,
)
from backend.skills.quantitative_skill.schemas import QuantitativeSkillEvidence
from backend.skills.spatial_skill.schemas import SpatialSkillEvidence
from backend.utils.logger import get_logger

logger = get_logger("spatial_agent.review")


def _problem(
    step_id: str | None, message: str, *, retryable: bool = False
) -> ExecutionIssue:
    return ExecutionIssue(step_id=step_id, message=message, retryable=retryable)


def _result_fields(
    evidence: SpatialSkillEvidence | QuantitativeSkillEvidence,
) -> set[str]:
    """直接返回的结果字段。operations 只记录过程，不能充当交付物。"""
    summary = (
        evidence.statistics_summary
        if isinstance(evidence, QuantitativeSkillEvidence)
        else evidence.operation_summary
    )
    return {
        key.casefold().strip()
        for key, value in summary.items()
        if key != "operations"
        and value is not None
        and value != []
        and value != {}
        and (not isinstance(value, str) or value.strip())
    }


class SpatialAgentReviewer:
    """检查 Skill 证据和任务交付物，决定下一步处置。"""

    def check_execution(
        self,
        step: SkillStep,
        record: SkillExecutionState,
        dispatched: bool,
    ) -> ExecutionIssue | None:
        if record.status == "pending" and (dispatched or record.attempts):
            return ExecutionIssue(
                step_id=step.step_id, kind="plan", message="已派发步骤缺少执行结果。"
            )
        if record.status == "skipped":
            return ExecutionIssue(
                step_id=step.step_id, kind="plan", message="必要步骤被跳过。"
            )
        if record.status in {"failed", "partial"}:
            detail = record.evidence.error if record.evidence else None
            detail = detail or (
                record.errors[-1] if record.errors else "未返回错误详情"
            )
            return _problem(step.step_id, f"执行状态 {record.status}：{detail}")
        return None

    def check_evidence(
        self, step: SkillStep, record: SkillExecutionState
    ) -> ExecutionIssue | None:
        """核验 Skill 回执是否可供 Agent 使用，具体工具的核验由 Skill 负责。"""
        evidence = record.evidence
        expected_type = (
            SpatialSkillEvidence
            if step.skill_name == "spatial_skill"
            else QuantitativeSkillEvidence
        )
        if evidence is None:
            message = "未收到 Evidence。"
        elif (
            not isinstance(evidence, expected_type)
            or evidence.source_skill != step.skill_name
        ):
            message = "Evidence 来源与计划 Skill 不一致。"
        elif evidence.status != "success" or evidence.error:
            message = (
                f"Evidence 状态 {evidence.status}，错误 {evidence.error or '无'}。"
            )
        elif not evidence.task_id.strip() or not evidence.summary.strip():
            message = "Evidence 缺少调用标识或结果摘要。"
        elif any(
            not all(
                part.strip()
                for part in (ref.data_id, ref.data_type, ref.data_path, ref.data_name)
            )
            for ref in evidence.output_refs
        ):
            message = "输出引用缺少标识、类型、路径或名称。"
        elif not (
            any(fact.strip() for fact in evidence.facts)
            or evidence.output_refs
            or _result_fields(evidence)
        ):
            message = "Evidence 没有事实、结果字段或输出引用。"
        else:
            return None
        return _problem(step.step_id, message, retryable=True)

    def classify_issues(
        self,
        issues: Sequence[ExecutionIssue],
        record: SkillExecutionState | None,
        max_retries: int,
    ) -> ReviewResult:
        reason = "；".join(dict.fromkeys(issue.message for issue in issues))
        kinds = {issue.kind for issue in issues}
        if "fatal" in kinds or any(
            i.kind == "execution" and not i.retryable for i in issues
        ):
            action = "fail"
        elif "missing_input" in kinds:
            action = "human"
        elif (
            "plan" in kinds
            or record is None
            and any(issue.retryable for issue in issues)
        ):
            action = "replan"
        elif (
            all(issue.retryable for issue in issues)
            and record
            and record.status in {"success", "partial", "failed"}
            and 0 < record.attempts <= max_retries
        ):
            action = "retry"
        else:
            action = "fail"
            if (
                record
                and record.attempts > max_retries
                and all(issue.retryable for issue in issues)
            ):
                reason += "（已用完步骤重试次数）"
        return ReviewResult(status="failed", action=action, reason=reason)

    def missing_outputs(
        self, expected: Sequence[str], results: Sequence[SkillExecutionState]
    ) -> list[str]:
        """逐项对照可识别的产物名称、标识、路径、事实或字段；无法对应时交回核实。"""
        artifacts, findings = set(), set()
        for record in results:
            evidence = record.evidence
            if evidence is None:
                continue
            for ref in evidence.output_refs:
                for label in (
                    ref.data_id,
                    ref.data_name,
                    ref.data_path,
                    PurePath(ref.data_path).stem,
                ):
                    artifacts.add(label.strip().casefold())
            findings.update(
                fact.strip().casefold() for fact in evidence.facts if fact.strip()
            )
            findings.update(_result_fields(evidence))
        missing = []
        for label in expected:
            name = label.strip().casefold()
            file_required = name.endswith(
                (".csv", ".shp", ".gpkg", ".geojson", ".tif", ".tiff", ".xlsx")
            ) or any(
                word in name
                for word in (
                    "图层",
                    "文件",
                    "栅格",
                    "统计表",
                    "layer",
                    "raster",
                    "file",
                    "table",
                )
            )
            if name not in artifacts and (file_required or name not in findings):
                missing.append(label)
        return missing

    def verify(
        self,
        task: SpatialAgentTask,
        plan: SkillPlan | None,
        results: Mapping[str, SkillExecutionState],
        issues: Sequence[ExecutionIssue],
        *,
        max_retries: int = 2,
        current_step_ids: Sequence[str] = (),
    ) -> dict[str, Any]:
        """核验最新快照并返回 LangGraph 更新。调度器仍负责选择和派发下一批步骤。"""
        steps = plan.steps if plan else []
        ids = {step.step_id for step in steps}
        active = [
            issue for issue in issues if issue.step_id is None or issue.step_id in ids
        ]
        updates = {}
        reviews = {}
        calls = {}
        for step in steps:
            sid = step.step_id
            record = results.get(sid, SkillExecutionState())
            problems = [issue for issue in active if issue.step_id == sid]
            issue = self.check_execution(step, record, sid in current_step_ids)
            if record.status == "success":
                issue = self.check_evidence(step, record)
                if issue is None:
                    call = (step.skill_name, record.evidence.task_id)
                    if call in calls:
                        issue = ExecutionIssue(
                            step_id=sid,
                            kind="plan",
                            message=f"与步骤 {calls[call]} 重复使用同一次 Skill 调用的证据。",
                        )
                    calls[call] = sid
                    # 历史核验已批准重试，新的成功证据可关闭原来的临时执行错误。
                    for old in problems.copy():
                        if (
                            old.kind == "execution"
                            and old.retryable
                            and any(
                                attempt.attempt < record.attempts
                                and attempt.review.action == "retry"
                                and old.message in attempt.review.reason
                                for attempt in record.history
                            )
                        ):
                            problems.remove(old)
                            active.remove(old)
            if issue and (not problems or issue.kind == "plan"):
                problems.append(issue)
            if problems:
                review = self.classify_issues(problems, record, max_retries)
            elif record.status == "success":
                review = ReviewResult(
                    status="passed",
                    action="continue",
                    reason="步骤执行成功，证据完整。",
                )
            else:
                review = ReviewResult(reason="等待执行结果。")
            reviews[sid] = review
            if sid in results or problems:
                refs = (
                    record.evidence.output_refs
                    if review.status == "passed"
                    else record.output_refs
                )
                if record.review != review or record.output_refs != refs:
                    updates[sid] = record.model_copy(
                        update={"review": review, "output_refs": refs}
                    )

        for step in steps:
            if reviews[step.step_id].status == "passed" and any(
                reviews[parent].status != "passed" for parent in step.depends_on
            ):
                review = ReviewResult(
                    status="failed",
                    action="replan",
                    reason="已执行的步骤缺少通过核验的前置结果。",
                )
                reviews[step.step_id] = review
                updates[step.step_id] = results[step.step_id].model_copy(
                    update={"review": review}
                )
        blockers = [
            (sid, review)
            for sid, review in reviews.items()
            if review.status == "failed"
        ]
        global_issues = [issue for issue in active if issue.step_id is None]
        if not plan:
            global_issues.append(ExecutionIssue(kind="plan", message="缺少技能计划。"))
        if global_issues:
            blockers.append(
                (None, self.classify_issues(global_issues, None, max_retries))
            )
        if not blockers and all(
            review.status == "passed" for review in reviews.values()
        ):
            missing = self.missing_outputs(
                task.expected_outputs, [results[step.step_id] for step in steps]
            )
            if missing:
                blockers.append(
                    (
                        None,
                        ReviewResult(
                            status="failed",
                            action="human",
                            reason="无法从已核验证据确认预期交付物，请确认对应结果或补充产物："
                            + "、".join(missing),
                        ),
                    )
                )

        if any(record.status == "running" for record in results.values()):
            # 等并行执行者全部退出再修改步骤记录、暂停或切换计划。
            return {
                "status": "executing",
                "review": ReviewResult(action="continue", reason="等待在途步骤结束。"),
            }
        for action, status in (
            ("fail", "failed"),
            ("human", "waiting_human"),
            ("replan", "planning"),
            ("retry", "retrying"),
        ):
            if any(review.action == action for _, review in blockers):
                reason = "；".join(
                    f"{sid or '任务'}：{review.reason}" for sid, review in blockers
                )
                decision = ReviewResult(status="failed", action=action, reason=reason)
                break
        else:
            if all(review.status == "passed" for review in reviews.values()):
                status = "success"
                decision = ReviewResult(
                    status="passed",
                    action="finish",
                    reason="必要步骤和预期交付物均已通过核验。",
                )
            else:
                status = "executing"
                decision = ReviewResult(
                    action="continue", reason="仍有待执行的计划步骤。"
                )
        update = dict(
            status=status, review=decision, step_states=updates, current_issues=active
        )
        if decision.action == "human":
            update["human_review"] = HumanReview(
                status="waiting",
                question=decision.reason,
                step_ids=[
                    sid for sid, review in blockers if sid and review.action == "human"
                ],
            )
        return update

    def review_progress(self, state: SpatialAgentState) -> dict[str, Any]:
        update = self._review_progress(state)
        decision = update["review"]
        if decision.status == "failed":
            logger.warning(
                "空间任务核验未通过 task_id=%s run_id=%s replan_count=%d action=%s 原因=%s",
                state.task.task_id,
                state.run_id,
                state.replan_count,
                decision.action,
                decision.reason,
            )
        return update

    def _review_progress(self, state: SpatialAgentState) -> dict[str, Any]:
        if state.human_review.decision == "abort":
            return {
                "status": "failed",
                "review": ReviewResult(
                    status="failed", action="fail", reason="人工决定终止任务。"
                ),
            }
        if state.human_review.status == "waiting":
            return {
                "status": "waiting_human",
                "review": ReviewResult(
                    status="failed",
                    action="human",
                    reason=state.human_review.question or "等待 Supervisor 回复。",
                ),
            }
        if state.status == "waiting_human" and state.human_review.decision == "replan":
            return {
                "status": "planning",
                "review": ReviewResult(
                    status="failed",
                    action="replan",
                    reason=state.human_review.feedback or "根据人工反馈重新规划。",
                ),
            }
        # Planner 已将上一次退回原因记入新计划的反馈；该计划问题已交给规划器处理。
        issues = [
            issue
            for issue in state.current_issues
            if not (
                issue.step_id is None
                and (
                    issue.kind == "plan"
                    or issue.kind == "execution"
                    and issue.retryable
                )
                and issue in state.replan_feedback
            )
        ]
        update = self.verify(
            state.task,
            state.current_plan,
            state.step_states,
            issues,
            max_retries=state.max_retries,
            current_step_ids=state.current_step_ids,
        )
        decision = update["review"]
        if (
            decision.action in {"retry", "replan"}
            and state.replan_count >= state.max_retries
        ):
            update["status"] = "failed"
            update["review"] = ReviewResult(
                status="failed",
                action="fail",
                reason=f"{decision.reason}（已用完整轮重规划次数）",
            )
        return update


review_progress = SpatialAgentReviewer().review_progress
