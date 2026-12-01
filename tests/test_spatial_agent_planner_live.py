"""真实 LLM 规划测试：只生成计划，不执行 Skill，不修改原 SHP。

PowerShell：$env:RUN_LIVE_SPATIAL_PLANNER='1'
& D:/Anaconda3/envs/GrainWatch/python.exe -m pytest tests/test_spatial_agent_planner_live.py -v -s
默认跳过以免普通回归测试产生 API 费用；显式启用后缺配置或请求失败都会报错。
"""

import asyncio
import json
import os
from pathlib import Path
import sys

import geopandas as gpd
import pytest
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.agent.base_schemas import DataRef
from backend.agent.spatial_agent.schemas import SpatialAgentTask
from backend.agent.spatial_agent.nodes.planner import SpatialAgentPlanner
from backend.infrastructure.llm.plan_strategy_factory import (
    create_siliconflow_plan_strategy,
)
from backend.infrastructure.llm.siliconflow_client import SiliconFlowLLMClient
from backend.skills.planner_llm_strategy import PlanLLMConfig

DATA_DIR = PROJECT_ROOT / "data" / "shp数据" / "国外测试数据点线面（AI测试用）"
pytestmark = pytest.mark.skipif(
    os.getenv("RUN_LIVE_SPATIAL_PLANNER") != "1", reason="显式启用后才调用付费模型"
)


def read_data_ref(data_id: str, filename: str) -> DataRef:
    """读取真实字段、CRS 和几何类型；只将元信息发送给模型，不上传几何及属性记录。"""
    path = DATA_DIR / filename
    frame = gpd.read_file(path)
    assert not frame.empty and frame.crs is not None
    return DataRef(
        data_id=data_id,
        data_type="vector",
        data_path=path.relative_to(PROJECT_ROOT).as_posix(),
        data_name=path.stem,
        metadata={
            "columns": list(frame.columns),
            "crs": str(frame.crs),
            "geometry_types": sorted(frame.geom_type.unique().tolist()),
        },
    )


def make_supervisor_task(case: str) -> SpatialAgentTask:
    """构造 Supervisor 委托的 SpatialAgentTask；不伪称已经调用了 Supervisor 模型。"""
    descriptions = {
        "spatial": (
            "使用全部行政边界的联合范围裁剪公路数据，输出范围内的公路几何，保留原始属性；不做数量或长度统计。",
            [("roads", "公路数据.shp"), ("wards", "行政边界数据.shp")],
            ["裁剪后的公路线图层"],
        ),
        "quantitative": (
            "对全部原始点记录，按 pm25_class 分组统计记录数和 pm25_mean_ 的平均值，不做空间筛选；"
            "fid_ 不视为唯一 ID，计数按记录行数，数值保持原字段单位。",
            [("sites", "点数据.shp")],
            ["各类别记录数和 PM2.5 均值统计表"],
        ),
        "mixed": (
            "先筛选与公共区域面相交的监测点（包含边界上的点），再对筛选后的原始点记录按 pm25_class "
            "分组统计数量及 pm25_mean_ 平均值。一个点匹配多个面时只保留该原始点记录一次，"
            "不能用 fid_ 去重；无匹配则返回空集合及零条记录说明，不能改为统计全部点。数值保持原字段单位。",
            [("sites", "点数据.shp"), ("parks", "公共区域.shp")],
            ["筛选后的点图层", "分类统计表"],
        ),
    }
    objective, sources, expected = descriptions[case]
    # 与 Supervisor 的输出模型一致，包含 objective、数据、约束、研究范围及预期产物。
    return SpatialAgentTask(
        task_id=f"supervisor-planning-{case}",
        objective=objective,
        task_context={
            "source": "Supervisor 委托格式的集成测试",
            "data_period": "数据时段未提供，不推断年份",
        },
        analysis_scope={"scope": "所提供国外测试图层覆盖范围"},
        constraints={"preserve_source_files": True, "do_not_invent_fields": True},
        input_refs=[read_data_ref(data_id, filename) for data_id, filename in sources],
        expected_outputs=expected,
    )


async def request_live_plan(task):
    """复用项目 SiliconFlow 工厂；等待请求完成或超时，最终关闭 HTTP 客户端。"""
    # load_dotenv(PROJECT_ROOT / ".env", override=False)
    service = SiliconFlowLLMClient()
    config = PlanLLMConfig(
        provider="siliconflow",
        model="deepseek-ai/DeepSeek-V3.2",
        mode="tool_calling",
        temperature=0,
        max_tokens=4096,
        tool_name="create_skill_plan",
    )
    try:
        planner = SpatialAgentPlanner(create_siliconflow_plan_strategy(config, service))
        # 最多等待 120 秒，超时会取消本次规划；没有偷偷降级到固定响应。
        return await asyncio.wait_for(planner.plan(task), timeout=120)
    finally:
        await service.client.close()


def run_case(case):
    """运行并保存任务和模型计划，便于人工核对语义，不保存 API 密钥。"""
    task = make_supervisor_task(case)
    # 为此独立测试创建事件循环，等模型返回后关闭循环。
    plan = asyncio.run(request_live_plan(task))
    output = {
        "task": task.model_dump(mode="json"),
        "skill_plan": plan.model_dump(mode="json"),
    }
    report_dir = PROJECT_ROOT / "tests" / "artifacts" / "spatial_planner_live"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / f"{case}.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return plan


def test_live_spatial_only():
    """只裁剪公路：不应生成定量统计调用，且原始公路与边界必须被使用。"""
    plan = run_case("spatial")
    assert {step.skill_name for step in plan.steps} == {"spatial_skill"}
    assert any(not step.depends_on for step in plan.steps)


def test_live_quantitative_only():
    """只做现有字段分组统计：不应额外生成空间分析步骤。"""
    plan = run_case("quantitative")
    assert {step.skill_name for step in plan.steps} == {"quantitative_skill"}
    assert len(plan.steps) == 1 and not plan.steps[0].depends_on


def test_live_spatial_then_quantitative():
    """先空间筛选再统计：统计必须沿产物引用依赖空间步骤，不能直接统计原始全图。"""
    plan = run_case("mixed")
    by_id = {step.step_id: step for step in plan.steps}
    assert {step.skill_name for step in plan.steps} == {
        "spatial_skill",
        "quantitative_skill",
    }

    def has_spatial_input(step):
        # 已由 SkillPlan 校验为无环图，因此可以沿输入引用向前查找来源。
        return any(
            by_id[parent].skill_name == "spatial_skill"
            or has_spatial_input(by_id[parent])
            for parent in step.depends_on
        )

    for step in plan.steps:
        if step.skill_name == "quantitative_skill":
            assert has_spatial_input(step)


if __name__ == "__main__":
    test_live_spatial_only()
    test_live_quantitative_only()
    test_live_spatial_then_quantitative()
