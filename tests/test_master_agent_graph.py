from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.agent.master_agent.gragh import build_master_agent_graph
from backend.agent.master_agent.nodes.generate_report import SupervisorReportGenerator
from backend.agent.master_agent.nodes.plan_tasks import SupervisorPlanner
from backend.agent.master_agent.nodes.review_evidence import EvidenceReviewer
from backend.agent.master_agent.routes import (
    route_after_human_feedback,
    route_after_plan,
    route_after_review,
)
from backend.agent.master_agent.schemas import (
    EvidenceBundle,
    MessageContext,
    UserRequest,
)
from backend.agent.master_agent.state import (
    DelegatedTasks,
    HumanFeedback,
    SupervisorState,
)


class _DummyStrategy:
    async def generate_structured_plan(self, prompt, schema):
        raise RuntimeError("dummy strategy should not be called in routing tests")


def _base_state() -> SupervisorState:
    return SupervisorState(
        session_id="session-graph-test",
        message_id="message-graph-test",
        run_id="run-graph-test",
        user_request=UserRequest(text="测试主图路由"),
        planning_context=MessageContext(),
    )


def test_route_after_plan_prefers_spatial_first() -> None:
    state = _base_state()
    state.delegated_tasks = DelegatedTasks(
        spatial_task={
            "task_id": "spatial-1",
            "objective": "空间任务",
        },
        policy_task={
            "task_id": "policy-1",
            "objective": "政策任务",
        },
    )

    assert route_after_plan(state) == "run_spatial"


def test_route_after_review_uses_validation_status() -> None:
    state = _base_state()

    state.evidence_bundle = EvidenceBundle(validation_status="blocked")
    assert route_after_review(state) == "human"

    state.evidence_bundle = EvidenceBundle(validation_status="partial")
    assert route_after_review(state) == "plan"

    state.evidence_bundle = EvidenceBundle(validation_status="passed")
    assert route_after_review(state) == "report"


def test_route_after_human_feedback_continue_and_replan() -> None:
    state = _base_state()

    state.human_feedback = HumanFeedback(status="answered", decision="continue")
    assert route_after_human_feedback(state) == "plan"

    state.human_feedback = HumanFeedback(status="answered", decision="replan")
    assert route_after_human_feedback(state) == "plan"

    state.human_feedback = HumanFeedback(status="answered", decision="abort")
    assert route_after_human_feedback(state) == "end"


def test_build_master_agent_graph_compiles() -> None:
    strategy = _DummyStrategy()
    graph = build_master_agent_graph(
        planner=SupervisorPlanner(strategy),
        reviewer=EvidenceReviewer(),
        report_generator=SupervisorReportGenerator(strategy),
    )

    assert graph is not None
