"""Supervisor 人工反馈节点，负责在流程中断后恢复执行。"""

from datetime import datetime
from typing import Any

from langgraph.types import interrupt

from backend.agent.master_agent.schemas import EvidenceBundle
from backend.agent.master_agent.state import (
    HumanFeedback,
    SupervisorIssue,
    SupervisorState,
)


def _build_question(state: SupervisorState) -> str:
    if state.human_feedback.question:
        return state.human_feedback.question
    pending = [
        issue.message
        for issue in state.issues
        if issue.stage in {"planning", "evidence_review"}
    ]
    if pending:
        return "请确认下一步处理方式：\n- " + "\n- ".join(pending)
    return "当前流程需要人工确认，请回复 continue / replan / abort。"


def _normalize_decision(raw: str | None) -> str:
    text = (raw or "").strip().lower()
    if any(token in text for token in ("abort", "stop", "终止", "停止", "中止")):
        return "abort"
    if any(token in text for token in ("replan", "retry", "重规划", "重试")):
        return "replan"
    if any(token in text for token in ("continue", "ok", "继续", "确认", "通过")):
        return "continue"
    return "continue"


def _parse_feedback_response(response: Any, question: str) -> HumanFeedback:
    if isinstance(response, dict):
        decision = _normalize_decision(str(response.get("decision", "")))
        feedback = response.get("feedback")
        if feedback is not None:
            feedback = str(feedback)
        return HumanFeedback(
            status="answered",
            question=question,
            feedback=feedback,
            decision=decision,
        )

    if response is None:
        return HumanFeedback(status="answered", question=question, decision="continue")

    text = str(response).strip()
    return HumanFeedback(
        status="answered",
        question=question,
        feedback=text or None,
        decision=_normalize_decision(text),
    )


def _next_step_after_continue(bundle: EvidenceBundle | None) -> tuple[str, str]:
    if bundle is not None and bundle.validation_status == "passed":
        return "reporting", "generate_report"
    return "planning", "plan_tasks"


def _apply_feedback(state: SupervisorState, feedback: HumanFeedback) -> dict[str, Any]:
    if feedback.decision == "abort":
        issue = SupervisorIssue(
            stage="human_review",
            message="人工决策终止本轮流程。",
            retryable=False,
        )
        return {
            "human_feedback": feedback,
            "status": "failed",
            "current_step": "finish",
            "issues": [*state.issues, issue],
            "updated_at": datetime.now(),
        }

    if feedback.decision == "replan":
        reason = feedback.feedback or feedback.question or "人工要求重新规划。"
        issue = SupervisorIssue(
            stage="human_review",
            message=f"人工要求重规划：{reason}",
            retryable=True,
        )
        return {
            "human_feedback": feedback,
            "status": "planning",
            "current_step": "plan_tasks",
            "replan_feedback": [*state.replan_feedback, issue],
            "updated_at": datetime.now(),
        }

    status, step = _next_step_after_continue(state.evidence_bundle)
    return {
        "human_feedback": feedback,
        "status": status,
        "current_step": step,
        "updated_at": datetime.now(),
    }


def request_human_feedback(state: SupervisorState) -> dict[str, Any]:
    """在需要人工决策时暂停图；恢复后根据用户反馈推进流程。"""

    if (
        state.human_feedback.status == "answered"
        and state.human_feedback.decision is not None
    ):
        return _apply_feedback(state, state.human_feedback)

    question = _build_question(state)
    response = interrupt(
        {
            "type": "human_feedback",
            "session_id": state.session_id,
            "message_id": state.message_id,
            "run_id": state.run_id,
            "question": question,
            "options": ["continue", "replan", "abort"],
        }
    )
    feedback = _parse_feedback_response(response, question)
    return _apply_feedback(state, feedback)
