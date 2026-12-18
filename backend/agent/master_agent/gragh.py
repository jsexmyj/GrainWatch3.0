"""构建 Supervisor 主图。"""

from collections.abc import AsyncIterator
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from backend.agent.master_agent.nodes.generate_report import SupervisorReportGenerator
from backend.agent.master_agent.nodes.human_feedback import request_human_feedback
from backend.agent.master_agent.nodes.plan_tasks import SupervisorPlanner
from backend.agent.master_agent.nodes.review_evidence import EvidenceReviewer
from backend.agent.master_agent.nodes.run_policy import run_policy
from backend.agent.master_agent.nodes.run_spatial_agent import run_spatial_agent
from backend.agent.master_agent.routes import (
    route_after_human_feedback,
    route_after_policy,
    route_after_plan,
    route_after_review,
    route_after_spatial,
)
from backend.agent.master_agent.state import SupervisorState


def build_master_agent_graph(
    planner: SupervisorPlanner,
    reviewer: EvidenceReviewer,
    report_generator: SupervisorReportGenerator,
    *,
    checkpointer: Any | None = None,
) -> CompiledStateGraph:
    """构建主图并启用内存 checkpointer，以支持 interrupt 恢复。"""

    graph = StateGraph(SupervisorState)

    graph.add_node("plan_tasks", planner.plan_tasks)
    graph.add_node("run_spatial_agent", run_spatial_agent)
    graph.add_node("run_policy", run_policy)
    graph.add_node("review_evidence", reviewer.review_evidence)
    graph.add_node("request_human_feedback", request_human_feedback)
    graph.add_node("generate_report", report_generator.generate_report)

    graph.add_edge(START, "plan_tasks")

    graph.add_conditional_edges(
        "plan_tasks",
        route_after_plan,
        {
            "run_spatial": "run_spatial_agent",
            "run_policy": "run_policy",
            "human": "request_human_feedback",
            "end": END,
        },
    )

    graph.add_conditional_edges(
        "run_spatial_agent",
        route_after_spatial,
        {
            "run_policy": "run_policy",
            "review": "review_evidence",
            "human": "request_human_feedback",
            "end": END,
        },
    )

    graph.add_conditional_edges(
        "run_policy",
        route_after_policy,
        {
            "review": "review_evidence",
            "human": "request_human_feedback",
            "end": END,
        },
    )

    graph.add_conditional_edges(
        "review_evidence",
        route_after_review,
        {
            "plan": "plan_tasks",
            "human": "request_human_feedback",
            "report": "generate_report",
            "end": END,
        },
    )

    graph.add_conditional_edges(
        "request_human_feedback",
        route_after_human_feedback,
        {
            "plan": "plan_tasks",
            "end": END,
        },
    )

    graph.add_edge("generate_report", END)

    return graph.compile(
        name="MasterAgent",
        checkpointer=checkpointer or MemorySaver(),
    )


# async def stream_master_agent(
#     graph: CompiledStateGraph,
#     state: SupervisorState,
#     *,
#     config: dict[str, Any] | None = None,
# ) -> AsyncIterator[dict[str, Any]]:
#     """以 updates 模式流式返回关键节点状态，供前端逐步消费。"""

#     async for event in graph.astream(
#         state,
#         config=config,
#         stream_mode="updates",
#     ):
#         yield event
