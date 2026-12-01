"""构建 SpatialAgent 的最小 LangGraph 子图。"""

from typing import TYPE_CHECKING

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from backend.agent.spatial_agent.nodes.evidence import build_evidence
from backend.agent.spatial_agent.nodes.planner import SpatialAgentPlanner
from backend.agent.spatial_agent.nodes.review import review_progress
from backend.agent.spatial_agent.nodes.run_skill import SkillRunner
from backend.agent.spatial_agent.routing import route_after_plan, route_after_review
from backend.agent.spatial_agent.state import SpatialAgentState

if TYPE_CHECKING:
    from backend.skills.quantitative_skill.quantitative_skill import QuantitativeSkill
    from backend.skills.spatial_skill.spatial_skill import SpatialSkill


def build_spatial_agent_graph(
    planner: SpatialAgentPlanner,
    spatial_skill: "SpatialSkill",
    quantitative_skill: "QuantitativeSkill",
) -> CompiledStateGraph:
    """接收配置好的规划器和技能，通过 ainvoke 接收 SpatialAgentState。"""
    graph = StateGraph(SpatialAgentState)
    graph.add_node("skill_plan", planner.skill_plan)
    graph.add_node("run_skill", SkillRunner(spatial_skill, quantitative_skill).run_skill)
    graph.add_node("review_progress", review_progress)
    graph.add_node("build_evidence", build_evidence)

    graph.add_edge(START, "skill_plan")
    graph.add_conditional_edges(
        "skill_plan", route_after_plan, {"run": "run_skill", "review": "review_progress"}
    )
    graph.add_edge("run_skill", "review_progress")
    graph.add_conditional_edges(
        "review_progress",
        route_after_review,
        {"plan": "skill_plan", "evidence": "build_evidence", "end": END},
    )
    graph.add_edge("build_evidence", END)
    return graph.compile(name="SpatialAgent")
