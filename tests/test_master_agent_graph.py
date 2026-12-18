"""Supervisor 主图导图和真实 LLM 流式调试测试。"""

import asyncio
import sys
from pathlib import Path

import pytest
from dotenv import load_dotenv
from langgraph.types import Command

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.agent.base_schemas import DataRef
from backend.agent.master_agent.gragh import build_master_agent_graph
from backend.agent.master_agent.nodes.generate_report import SupervisorReportGenerator
from backend.agent.master_agent.nodes.plan_tasks import SupervisorPlanner
from backend.agent.master_agent.nodes.review_evidence import EvidenceReviewer
from backend.agent.master_agent.schemas import (
    EvidenceBundle,
    MessageContext,
    UserRequest,
)
from backend.agent.master_agent.state import SupervisorState
from backend.infrastructure.llm.plan_strategy_factory import (
    create_siliconflow_plan_strategy,
)
from backend.infrastructure.llm.siliconflow_client import SiliconFlowLLMClient
from backend.skills.planner_llm_strategy import PlanLLMConfig
from backend.utils.paths import PATHS


class _UnusedStrategy:
    """导图测试只编译主图，不会调用规划模型。"""

    async def generate_structured_plan(self, prompt, schema):
        raise AssertionError("导出流程图不应调用 LLM")


def _build_graph(strategy):
    return build_master_agent_graph(
        planner=SupervisorPlanner(strategy),
        reviewer=EvidenceReviewer(),
        report_generator=SupervisorReportGenerator(strategy),
    )


def _make_state(case_id: str, user_request: UserRequest) -> SupervisorState:
    return SupervisorState(
        session_id=f"supervisor-debug-{case_id}",
        message_id=f"supervisor-debug-message-{case_id}",
        run_id=f"supervisor-debug-run-{case_id}",
        user_request=user_request,
        planning_context=MessageContext(),
    )


async def _stream_until(graph, state, stop_node: str) -> None:
    """打印流式节点更新；在指定节点或人工 interrupt 后停止。"""
    config = {"configurable": {"thread_id": state.session_id}}
    reached_stop = False
    # 断点建议：在此处观察每次 astream 返回的节点名和节点更新内容。
    # plan_tasks 事件中包含 LLM 生成的 delegated_tasks，可在这里检查任务分配。
    # request_human_feedback / __interrupt__ 事件可用于检查人工补充问题。
    async for event in graph.astream(state, config=config, stream_mode="updates"):
        print(f"节点路径/任务更新：{event}")
        node_names = set(event)
        if stop_node in node_names:
            print(f"已到达 {stop_node}，停止本场景流式运行。")
            reached_stop = True
            break
        if "__interrupt__" in node_names:
            print("主图已进入人工中断，人工补充问题见上方事件。")
            reached_stop = True
            break
    if not reached_stop:
        print(f"流结束前未观察到目标节点：{stop_node}")


def test_export_master_agent_graph_png():
    """保留原有测试：导出完整 Supervisor 主图 PNG。"""
    graph_png = PATHS.data / "记录文件" / "Supervisor_gragh.png"
    graph_png.parent.mkdir(parents=True, exist_ok=True)
    graph = _build_graph(_UnusedStrategy())
    png = graph.get_graph().draw_mermaid_png(output_file_path=str(graph_png))
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    print(f"\n完整 Supervisor 流程图已保存到：{graph_png}")


def test_stream_human_feedback_interrupt_and_resume():
    class ClarificationStrategy:
        async def generate_structured_plan(self, prompt, schema):
            return schema.model_validate({"clarification_question": "请提供空间数据。"})

    async def run():
        graph = _build_graph(ClarificationStrategy())
        state = _make_state("human-feedback", UserRequest(text="分析耕地分布"))
        config = {"configurable": {"thread_id": state.session_id}}
        events = []
        async for event in graph.astream(
                state, config=config, stream_mode="updates"
            ):
            events.append(event)
            print(f"节点路径：{event}")

        assert events[-1]["__interrupt__"][0].value["question"] == "请提供空间数据。"
        assert (await graph.aget_state(config)).values[
            "next_step"
        ] == "request_human_feedback"

        resumed = [
            event
            async for event in graph.astream(
                Command(resume={"decision": "abort"}),
                config=config,
                stream_mode="updates",
            )
        ]
        assert resumed[0]["request_human_feedback"]["status"] == "failed"
        assert (await graph.aget_state(config)).values["next_step"] == "finish"
        assert (await graph.aget_state(config)).values[
            "human_feedback"
        ].decision == "abort"

    asyncio.run(run())


def test_human_feedback_continue_replans_when_evidence_passed():
    class ClarificationStrategy:
        async def generate_structured_plan(self, prompt, schema):
            return schema.model_validate({"clarification_question": "请确认。"})

    async def run():
        graph = _build_graph(ClarificationStrategy())
        state = _make_state("human-continue-replan", UserRequest(text="生成报告"))
        state.evidence_bundle = EvidenceBundle(validation_status="passed")
        config = {"configurable": {"thread_id": state.session_id}}
        events = [event async for event in graph.astream(state, config=config)]
        assert "__interrupt__" in events[-1]

        resumed = [
            event
            async for event in graph.astream(
                Command(resume={"decision": "continue"}),
                config=config,
                interrupt_before=["plan_tasks"],
            )
        ]
        assert resumed[0]["request_human_feedback"]["status"] == "planning"
        assert resumed[0]["request_human_feedback"]["next_step"] == "plan_tasks"
        assert (await graph.aget_state(config)).next == ("plan_tasks",)

    asyncio.run(run())


def test_stream_spatial_and_policy_next_steps():
    class DelegationStrategy:
        async def generate_structured_plan(self, prompt, schema):
            return schema.model_validate(
                {
                    "spatial_task": {
                        "task_id": "spatial-1",
                        "objective": "分析空间数据",
                    },
                    "policy_task": {"task_id": "policy-1", "objective": "检索政策"},
                }
            )

    async def run():
        graph = _build_graph(DelegationStrategy())
        state = _make_state("next-steps", UserRequest(text="分析空间数据和政策"))
        config = {"configurable": {"thread_id": state.session_id}}
        events = []
        async for event in graph.astream(state, config=config, stream_mode="updates"):
            events.append(event)
            if "review_evidence" in event:
                break

        assert [next(iter(event)) for event in events] == [
            "plan_tasks",
            "run_spatial_agent",
            "run_policy",
            "review_evidence",
        ]
        assert [
            events[index][node]["next_step"]
            for index, node in enumerate(
                ("plan_tasks", "run_spatial_agent", "run_policy")
            )
        ] == ["run_spatial_agent", "run_policy", "review_evidence"]

    asyncio.run(run())


def test_stream_policy_and_spatial_scenarios_until_review_evidence():
    """真实调用 LLM，依次流式检查政策+空间及仅政策两种任务。"""

    async def run():
        load_dotenv(PATHS.env, override=False)
        llm_service = SiliconFlowLLMClient()
        try:
            strategy = create_siliconflow_plan_strategy(
                PlanLLMConfig(
                    provider="siliconflow",
                    model="deepseek-ai/DeepSeek-V3.2",
                    mode="json",
                    temperature=0,
                    max_tokens=4096,
                    json_mode_supported=True,
                ),
                llm_service,
            )
            graph = _build_graph(strategy)
            spatial_data_dir = PATHS.data / "shp数据" / "国外测试数据点线面（AI测试用）"
            spatial_request = UserRequest(
                text=(
                    "分析所给空间数据中耕地相关要素的空间分布，并整理适用的耕地保护政策。"
                    f"空间测试数据目录：{spatial_data_dir.as_posix()}"
                ),
                input_refs=[
                    DataRef(
                        data_id="supervisor-spatial-test-data",
                        data_type="vector_dataset",
                        data_path=spatial_data_dir.as_posix(),
                        data_name=spatial_data_dir.name,
                        metadata={"description": "点、线、面 Shapefile 测试数据目录"},
                    )
                ],
            )
            policy_request = UserRequest(
                text="整理耕地保护与耕地用途管制相关的现行政策依据及适用条款。"
            )

            for case_id, label, request in [
                ("policy-spatial", "政策+空间任务", spatial_request),
                ("policy-only", "只有政策任务", policy_request),
            ]:
                print(f"\n========== {label} ==========")
                await _stream_until(
                    graph,
                    _make_state(case_id, request),
                    stop_node="review_evidence",
                )
        finally:
            await llm_service.client.close()

    asyncio.run(run())


def test_stream_spatial_request_without_data_to_human_feedback():
    """真实调用 LLM，检查无空间数据时是否进入人工补充节点。"""

    async def run():
        load_dotenv(PATHS.env, override=False)
        llm_service = SiliconFlowLLMClient()
        try:
            strategy = create_siliconflow_plan_strategy(
                PlanLLMConfig(
                    provider="siliconflow",
                    model="deepseek-ai/DeepSeek-V3.2",
                    mode="json",
                    temperature=0,
                    max_tokens=4096,
                    json_mode_supported=True,
                ),
                llm_service,
            )
            graph = _build_graph(strategy)
            request = UserRequest(
                text=(
                    "请分析研究区耕地空间分布、识别需要关注的区域并统计面积。"
                    "若缺少关键信息，请先询问我需要补充什么。"
                )
            )
            print("\n========== 只有空间要求，未提供数据 ==========")
            # 断点建议：在 _stream_until 的流循环观察 plan_tasks 的澄清问题，
            # 并在 request_human_feedback 节点观察 interrupt 暂停位置。
            await _stream_until(
                graph,
                _make_state("spatial-no-data", request),
                stop_node="request_human_feedback",
            )
        finally:
            await llm_service.client.close()

    asyncio.run(run())


if __name__ == "__main__":
    pytest.main(
        [
            __file__,
            "-v",
            "-s",
            "-k",
            "test_stream_human_feedback_interrupt_and_resume",
        ]
    )
