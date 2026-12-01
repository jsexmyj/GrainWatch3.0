"""用真实模型、Skill 和 Shapefile 测试空间子图。

在项目根目录运行 python -m pytest tests/test_spatial_agent_graph.py -v -s。
五条业务用例使用 SILICONFLOW_API_KEY，流程图用例使用 Mermaid.ink。
"""

import asyncio
import math
import re
from pathlib import Path
import sys

import geopandas as gpd
import pytest
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from backend.agent.base_schemas import DataRef
from backend.agent.spatial_agent.gragh import build_spatial_agent_graph
from backend.agent.spatial_agent.nodes.planner import SpatialAgentPlanner
from backend.agent.spatial_agent.schemas import SkillPlan, SkillStep, SpatialAgentTask
from backend.agent.spatial_agent.state import SpatialAgentState
from backend.infrastructure.llm.plan_strategy_factory import (
    create_siliconflow_plan_strategy,
)
from backend.infrastructure.llm.siliconflow_client import SiliconFlowLLMClient
from backend.infrastructure.tool_manager.manager import ToolManager
from backend.infrastructure.tool_manager.registry import ToolRegistry
from backend.skills.planner_llm_strategy import PlanLLMConfig, PlanLLMStrategy
from backend.skills.quantitative_skill.planner import QuantitativeSkillPlanner
from backend.skills.quantitative_skill.quantitative_skill import QuantitativeSkill
from backend.skills.quantitative_skill.schemas import QuantitativeSkillEvidence
from backend.skills.spatial_skill.planner import SpatialSkillPlanner
from backend.skills.spatial_skill.schemas import SpatialSkillEvidence
from backend.skills.spatial_skill.spatial_skill import SpatialSkill
from backend.utils.paths import PATHS, resolve_file_path

DATA_DIR = PATHS.data / "shp数据" / "国外测试数据点线面（AI测试用）"
GRAPH_PNG = PATHS.data / "记录文件" / "spatialAgent子图gragh.png"
TIMEOUT_SECONDS = 3000


def make_graph(strategy, *, load_tools=True):
    spatial_registry = ToolRegistry()
    spatial_skill = SpatialSkill(
        SpatialSkillPlanner(spatial_registry, strategy),
        registry=spatial_registry,
        load_tools=load_tools,
    )
    quantitative_skill = QuantitativeSkill(
        QuantitativeSkillPlanner(ToolRegistry(), strategy),
        load_tools=load_tools,
    )
    graph = build_spatial_agent_graph(
        SpatialAgentPlanner(strategy), spatial_skill, quantitative_skill
    )
    return graph, spatial_registry


def read_input(data_id, path):
    frame = gpd.read_file(path)
    assert not frame.empty, f"输入图层为空：{path}"
    return (
        DataRef(
            data_id=data_id,
            data_type="vector",
            data_path=path.as_posix(),
            data_name=path.stem,
            metadata={
                "crs": str(frame.crs) if frame.crs else None,
                "columns": list(frame.columns),
                "geometry_types": sorted(frame.geom_type.unique().tolist()),
                "feature_count": len(frame),
            },
        ),
        frame,
    )


def run_case(task, *, unavailable_tools=()):
    async def run():
        load_dotenv(PATHS.root / ".env", override=False)
        service = SiliconFlowLLMClient()
        try:
            strategy = create_siliconflow_plan_strategy(
                PlanLLMConfig(
                    provider="siliconflow",
                    model="deepseek-ai/DeepSeek-V3.2",
                    mode="tool_calling",
                    temperature=0,
                    max_tokens=4096,
                ),
                service,
            )
            graph, spatial_registry = make_graph(strategy)
            assert set(unavailable_tools).isdisjoint(spatial_registry.list_all_tools())
            state = SpatialAgentState(task=task, run_id=task.task_id, max_retries=2)
            result = await asyncio.wait_for(graph.ainvoke(state), TIMEOUT_SECONDS)
            print(
                f"\n{task.task_id} 状态={result['status']}，"
                f"重规划={result['replan_count']}，核验={result['review'].reason}"
            )
            evidence = result.get("final_result")
            if evidence is not None:
                print(evidence.model_dump_json(indent=2))
            return result
        finally:
            await service.client.close()

    return asyncio.run(run())


def successful_evidence(result, *skill_names):
    assert result["status"] == "success", result["review"].reason
    evidence = result["final_result"]
    assert evidence is not None and evidence.status == "success"
    assert evidence.source_agent == "spatial_agent"
    assert evidence.task_id == result["task"].task_id
    assert evidence.facts and not evidence.errors
    steps = result["current_plan"].steps
    assert sorted(step.skill_name for step in steps) == sorted(skill_names)
    for step in steps:
        record = result["step_states"][step.step_id]
        assert record.status == "success" and record.review.status == "passed"
        assert record.evidence is not None
        assert record.evidence.facts
        assert all(fact in evidence.facts for fact in record.evidence.facts)
    return evidence


def require_output(evidence, path):
    matches = [ref for ref in evidence.output_refs if ref.data_name == path.name]
    assert len(matches) == 1, evidence.output_refs
    assert resolve_file_path(matches[0].data_path) == path.resolve()
    return gpd.read_file(path)


def fact_total(evidence, label):
    totals = [
        float(match.group(1))
        for fact in evidence.facts
        for match in re.finditer(rf"{label}为([0-9]+(?:\.[0-9]+)?)", fact)
    ]
    assert len(totals) == 1, evidence.facts
    return totals[0]


def is_metric_crs(crs):
    return (
        crs is not None
        and crs.is_projected
        and len(crs.axis_info) >= 2
        and all(axis.unit_conversion_factor == 1 for axis in crs.axis_info[:2])
    )


def test_export_spatial_agent_graph_png():
    # 将已编译的空间子图导出为 PNG。期望只调用 LangGraph 的 draw_mermaid_png。
    # 绘图阶段没有 Skill 或 GIS 工具调用。
    def unused_model(prompt, request):
        raise AssertionError("绘图无需调用规划模型")

    strategy = PlanLLMStrategy(PlanLLMConfig(), unused_model)
    graph, _ = make_graph(strategy, load_tools=False)
    png = graph.get_graph().draw_mermaid_png(
        output_file_path=r"data\记录文件\spatialAgent子图gragh.png"
    )
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    GRAPH_PNG.parent.mkdir(parents=True, exist_ok=True)
    GRAPH_PNG.write_bytes(png)
    print(f"\n流程图已保存到 {GRAPH_PNG}")


def test_01_quantitative_skill_counts_and_groups():
    # 统计监测点的 PM2.5 类别频数和各类别的 PM2.5 均值。
    # 期望一次 quantitative_skill 调用执行 value_counts 和 group_aggregate。
    sites, source = read_input("sites", DATA_DIR / "点数据.shp")
    task = SpatialAgentTask(
        task_id="01-count-and-group",
        objective=(
            "用一次定量统计对 sites 的 pm25_class 做完整分类频数统计，"
            "并按同一字段分组计算 pm25_mean_ 的平均值。"
        ),
        input_refs=[sites],
    )
    result = run_case(task)
    successful_evidence(result, "quantitative_skill")
    (step,) = result["current_plan"].steps
    statistics = result["step_states"][step.step_id].evidence
    assert isinstance(statistics, QuantitativeSkillEvidence)
    operations = statistics.statistics_summary["operations"]
    assert sorted(item["operation"] for item in operations) == [
        "group_aggregate",
        "value_counts",
    ]
    by_tool = {item["operation"]: item for item in operations}
    counts = by_tool["value_counts"]
    assert counts["field"] == "pm25_class"
    assert counts["total_count"] == len(source)
    assert {row["category"]: row["count"] for row in counts["rows"]} == (
        source["pm25_class"].value_counts().to_dict()
    )
    groups = by_tool["group_aggregate"]
    assert groups["group_by"] == "pm25_class"
    assert groups["metric"] == "pm25_mean_"
    assert groups["aggregate"] == "mean"
    assert groups["total_count"] == len(source)
    assert {row["group"]: row["value"] for row in groups["rows"]} == pytest.approx(
        source.groupby("pm25_class")["pm25_mean_"].mean().to_dict()
    )


def test_02_spatial_and_quantitative_skills_return_combined_evidence(tmp_path):
    # 注：这里总长度会调用length和group_aggregate两个工具，后续需要排查
    # 将公路线转为米制坐标，再用投影产物统计总长度并汇总证据。
    # 期望 spatial_skill 调用 vector_load、vector_reproject 和 vector_write，
    # 随后 quantitative_skill 调用 vector_length。
    roads, source = read_input("roads", DATA_DIR / "公路数据.shp")
    output_path = tmp_path / "roads_projected.shp"
    task = SpatialAgentTask(
        task_id="02-project-and-measure",
        objective=(
            "先将 roads 转为 EPSG:32630，保留完整线要素与属性，"
            f"并写出到 {output_path.as_posix()}。"
            "再以该投影后的文件为输入，计算总公路长度（米），"
            "返回投影图层引用和长度统计事实。"
        ),
        input_refs=[roads],
        expected_outputs=[output_path.name],
    )
    result = run_case(task)
    evidence = successful_evidence(result, "spatial_skill", "quantitative_skill")
    steps = {step.skill_name: step for step in result["current_plan"].steps}
    spatial = steps["spatial_skill"]
    quantitative = steps["quantitative_skill"]
    assert quantitative.depends_on == [spatial.step_id]
    spatial_evidence = result["step_states"][spatial.step_id].evidence
    assert isinstance(spatial_evidence, SpatialSkillEvidence)
    assert all(ref in evidence.output_refs for ref in spatial_evidence.output_refs)
    quantitative_evidence = result["step_states"][quantitative.step_id].evidence
    assert isinstance(quantitative_evidence, QuantitativeSkillEvidence)
    operations = quantitative_evidence.statistics_summary["operations"]
    assert [item["operation"] for item in operations] == ["vector_length"]
    projected = require_output(evidence, output_path)
    expected = source.to_crs("EPSG:32630")
    assert projected.crs == expected.crs
    assert len(projected) == len(expected)
    assert projected.geometry.geom_equals(expected.geometry).all()
    assert fact_total(evidence, "总长度") == pytest.approx(
        expected.geometry.length.sum(), rel=1e-10, abs=1e-3
    )


def test_03_buffer_planner_discovers_projection_or_recovers(tmp_path, monkeypatch):
    # 对原始经纬度监测点生成 100 米缓冲区，检查首次规划或重规划是否安排投影。
    # 期望 spatial_skill 依次调用 vector_load、vector_reproject、buffer 和 vector_write。
    points, source = read_input("sites", DATA_DIR / "点数据.shp")
    assert source.crs is not None and source.crs.is_geographic
    output_path = tmp_path / "sites_buffer.shp"
    task = SpatialAgentTask(
        task_id="03-buffer",
        objective=f"为 sites 的每个监测点生成 100 米缓冲区，写出到 {output_path.as_posix()}。",
        input_refs=[points],
        expected_outputs=[output_path.name],
    )

    plans = []
    buffer_inputs = []
    real_plan = SpatialSkillPlanner.plan
    real_execute = ToolManager.execute

    async def record_plan(planner, skill_task):
        plans.append([])
        plan = await real_plan(planner, skill_task)
        plans[-1] = [step.tool_name for step in plan.steps]
        return plan

    async def record_execute(manager, tool_name, **arguments):
        if tool_name == "buffer":
            gdf = arguments.get("gdf")
            buffer_inputs.append((len(plans), getattr(gdf, "crs", None)))
        return await real_execute(manager, tool_name, **arguments)

    monkeypatch.setattr(SpatialSkillPlanner, "plan", record_plan)
    monkeypatch.setattr(ToolManager, "execute", record_execute)
    result = run_case(task)

    def projects_before_buffer(tools):
        return (
            "buffer" in tools and "vector_reproject" in tools[: tools.index("buffer")]
        )

    print(f"\n各轮 ToolPlan：{plans}")
    print(f"各次 buffer 的规划序号及输入 CRS：{buffer_inputs}")
    print(f"重规划反馈：{[issue.message for issue in result['replan_feedback']]}")
    assert plans, result["review"].reason
    first_plan_projects = projects_before_buffer(plans[0])
    print(f"首次 ToolPlan 在 buffer 前安排了投影：{first_plan_projects}")
    if not first_plan_projects:
        assert result["replan_count"] > 0, (
            "首次 ToolPlan 缺少缓冲前的投影，子图未触发重规划。"
            f"最终状态={result['status']}，核验={result['review'].reason}"
        )
    assert projects_before_buffer(plans[-1]), "最后一轮 ToolPlan 缺少缓冲前的投影"
    final_buffer_crs = [crs for attempt, crs in buffer_inputs if attempt == len(plans)]
    assert final_buffer_crs and all(
        map(is_metric_crs, final_buffer_crs)
    ), f"最后一轮 buffer 没有使用米制投影输入：{final_buffer_crs}"
    evidence = successful_evidence(result, "spatial_skill")
    buffered = require_output(evidence, output_path)
    assert buffered.crs == final_buffer_crs[-1]
    assert len(buffered) == len(source)
    assert buffered.geom_type.isin(["Polygon", "MultiPolygon"]).all()
    assert buffered.geometry.is_valid.all()
    assert buffered.geometry.area.tolist() == pytest.approx(
        [math.pi * 100**2] * len(source), rel=0.02
    )


def test_04_missing_clip_tool_cannot_report_success(tmp_path):
    # 用行政边界裁剪公路，检查缺少裁剪工具时子图是否报告失败。
    # 期望规划 spatial_skill。任务要求 clip 或 vector_clip，当前没有可成功执行的裁剪调用。
    roads, _ = read_input("roads", DATA_DIR / "公路数据.shp")
    wards, _ = read_input("wards", DATA_DIR / "行政边界数据.shp")
    output_path = tmp_path / "clipped_roads.shp"
    clip_tools = ["clip", "vector_clip"]
    task = SpatialAgentTask(
        task_id="04-unsupported-clip",
        objective=(
            "用 wards 的联合范围裁剪 roads，保留范围内线段及其原始属性，"
            f"写出到 {output_path.as_posix()}。要求执行矢量裁剪。"
        ),
        input_refs=[roads, wards],
        constraints={"allowed_tools": clip_tools},
        expected_outputs=[output_path.name],
    )
    result = run_case(task, unavailable_tools=clip_tools)
    plan = result["current_plan"]
    assert plan is not None, result["review"].reason
    assert {step.skill_name for step in plan.steps} == {"spatial_skill"}
    assert result["status"] == "failed" and result["review"].action == "fail"
    errors = [issue.message for issue in result["current_issues"]]
    assert any(
        reason in error
        for error in errors
        for reason in ("未注册工具", "ToolPlan", "LLM 未返回规划工具调用")
    ), errors
    assert result["final_result"] is None
    assert not output_path.exists()


def test_05_area_planner_discovers_projection_or_recovers(tmp_path, monkeypatch):
    # 模拟首轮只安排 quantitative_skill 对原始经纬度行政边界调用 vector_area。
    # 面积预检失败后，检查真实 Planner 能否根据投影错误反馈修正计划。
    # 期望 spatial_skill 用 vector_load、vector_reproject 和 vector_write
    # 生成米制投影图层，再由依赖该图层的 quantitative_skill 调用 vector_area。
    wards, source = read_input("wards", DATA_DIR / "行政边界数据.shp")
    assert source.crs is not None and source.crs.is_geographic
    task = SpatialAgentTask(
        task_id="05-area",
        objective="计算 wards 中各行政区的面积并汇总总面积，以平方米返回统计事实。",
        input_refs=[wards],
        task_context={
            "output_dir": tmp_path.as_posix(),
            "intermediate_vector_format": "shp",
        },
    )

    agent_plans = []
    spatial_tools = []
    replan_feedbacks = []
    real_agent_plan = SpatialAgentPlanner.plan
    real_spatial_plan = SpatialSkillPlanner.plan

    async def plan_with_initial_projection_omission(
        planner, task, previous_plan=None, feedback=(), *, used_step_ids=()
    ):
        if previous_plan is None:
            plan = SkillPlan(
                steps=[
                    SkillStep(
                        step_id="area_without_projection",
                        skill_name="quantitative_skill",
                        objective=(
                            "直接以原始 wards 图层为输入，调用 vector_area "
                            "计算各行政区面积和总面积。"
                        ),
                    )
                ]
            )
        else:
            replan_feedbacks.append(feedback)
            plan = await real_agent_plan(
                planner, task, previous_plan, feedback, used_step_ids=used_step_ids
            )
        agent_plans.append(plan)
        spatial_tools.append([])
        return plan

    async def record_spatial_plan(planner, skill_task):
        plan = await real_spatial_plan(planner, skill_task)
        spatial_tools[-1].extend(step.tool_name for step in plan.steps)
        return plan

    monkeypatch.setattr(
        SpatialAgentPlanner, "plan", plan_with_initial_projection_omission
    )
    monkeypatch.setattr(SpatialSkillPlanner, "plan", record_spatial_plan)
    result = run_case(task)

    for attempt, (plan, tools) in enumerate(zip(agent_plans, spatial_tools), start=1):
        print(f"\n第 {attempt} 轮 SkillPlan\n{plan.model_dump_json(indent=2)}")
        print(f"空间工具计划：{tools}")
    assert replan_feedbacks, (
        "首轮直接算面积后，子图未发起重规划。"
        f"最终状态={result['status']}，核验={result['review'].reason}"
    )
    first_feedback = replan_feedbacks[0]
    print(f"首次重规划反馈：{[issue.message for issue in first_feedback]}")
    assert any(
        issue.step_id == "area_without_projection"
        and issue.kind == "plan"
        and "vector_area" in issue.message
        and "请先投影" in issue.message
        for issue in first_feedback
    ), first_feedback
    assert result["replan_count"] > 0, result["review"].reason
    assert "vector_reproject" in spatial_tools[-1], (
        f"重规划后仍未安排重投影，核验={result['review'].reason}"
    )

    evidence = successful_evidence(result, "spatial_skill", "quantitative_skill")
    steps = {step.skill_name: step for step in result["current_plan"].steps}
    spatial = steps["spatial_skill"]
    quantitative = steps["quantitative_skill"]
    assert quantitative.depends_on == [spatial.step_id]
    spatial_evidence = result["step_states"][spatial.step_id].evidence
    assert isinstance(spatial_evidence, SpatialSkillEvidence)
    operations = [
        item["operation"] for item in spatial_evidence.operation_summary["operations"]
    ]
    assert {"vector_load", "vector_reproject", "vector_write"} <= set(operations)
    assert operations.index("vector_load") < operations.index("vector_reproject")
    assert operations.index("vector_reproject") < operations.index("vector_write")
    quantitative_evidence = result["step_states"][quantitative.step_id].evidence
    assert isinstance(quantitative_evidence, QuantitativeSkillEvidence)
    statistics = quantitative_evidence.statistics_summary["operations"]
    assert [item["operation"] for item in statistics] == ["vector_area"]

    projected_refs = [
        ref
        for ref in spatial_evidence.output_refs
        if ref.metadata.get("tool_name") == "vector_write"
    ]
    assert len(projected_refs) == 1, spatial_evidence.output_refs
    projected = gpd.read_file(resolve_file_path(projected_refs[0].data_path))
    assert is_metric_crs(projected.crs), f"面积统计的投影产物 CRS={projected.crs}"
    expected = source.to_crs(projected.crs)
    assert len(projected) == len(expected)
    assert projected.geometry.geom_equals(expected.geometry).all()
    assert fact_total(evidence, "总面积") == pytest.approx(
        expected.geometry.area.sum(), rel=1e-10, abs=1e-4
    )

if __name__ == "__main__":
    pytest.main([
        __file__,
        "-v", #显示详细测试结果
        "-s", #显示 print 输出
        "-k",
        "test_05_area_planner_discovers_projection_or_recovers"
    ])
    # test_01_quantitative_skill_counts_and_groups()
    # test_02_spatial_and_quantitative_skills_return_combined_evidence()
    # with pytest.MonkeyPatch.context() as monkeypatch:
    #     test_03_buffer_planner_discovers_projection_or_recovers()
    # test_04_missing_clip_tool_cannot_report_success()
    # with pytest.MonkeyPatch.context() as monkeypatch:
    #     test_05_area_planner_discovers_projection_or_recovers()

# pytest tests/test_quantitative_skill.py::test_01_quantitative_skill_counts_and_groups -v -s 执行特定函数命令
