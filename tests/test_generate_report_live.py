"""真实 LLM 的报告生成集成测试。

PowerShell:
    $env:RUN_LIVE_REPORT_GENERATION='1'
    python -m pytest tests/test_generate_report_live.py -v -s

默认跳过，避免普通回归测试产生 API 费用；显式启用后，缺少配置、模型
输出不完整或 Word 报告渲染异常都会直接导致测试失败。
"""

import asyncio
from datetime import date
import json
import os
from pathlib import Path
import re
import sys

from docx import Document
from dotenv import load_dotenv
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.agent.base_schemas import DataRef, ResearchPeriod, SpatialCoverage
from backend.agent.knowledge_agent.schemas import (
    PolicyAgentEvidence,
    PolicyAgentTask,
    PolicyItem,
)
from backend.agent.master_agent.nodes.generate_report import (
    ReportContent,
    SupervisorReportGenerator,
)
from backend.agent.master_agent.nodes.review_evidence import EvidenceReviewer
from backend.agent.master_agent.schemas import MessageContext, UserRequest
from backend.agent.master_agent.state import DelegatedTasks, SupervisorState
from backend.agent.spatial_agent.schemas import SpatialAgentEvidence, SpatialAgentTask
from backend.infrastructure.llm.plan_strategy_factory import (
    create_siliconflow_plan_strategy,
)
from backend.infrastructure.llm.siliconflow_client import SiliconFlowLLMClient
from backend.skills.planner_llm_strategy import PlanLLMConfig
from backend.utils.paths import PATHS

load_dotenv(PATHS.root / ".env", override=False)



def _build_spatial_evidence() -> tuple[SpatialAgentTask, SpatialAgentEvidence]:
    task = SpatialAgentTask(
        task_id="spatial-task-live-report",
        objective="识别研究区疑似非粮化地块并统计面积与空间分布。",
        analysis_scope={"admin_codes": ["330100"]},
        expected_outputs=["risk_map.shp"],
        research_period=ResearchPeriod(
            start=date(2025, 1, 1), end=date(2025, 12, 31)
        ),
    )
    evidence = SpatialAgentEvidence(
        task_id=task.task_id,
        status="success",
        facts=[
            "研究区内识别到疑似非粮化图斑 12 处，合计面积 125.6 亩。",
            "疑似图斑主要集中在城南街道与河湾片区，北部乡镇相对较少。",
            "识别结果基于 2025 年影像与耕地现状图层叠加，尚未经现场核查。",
        ],
        output_refs=[
            DataRef(
                data_id="spatial-output-live-001",
                data_type="vector",
                data_path="data/运行结果/live/risk_map.shp",
                data_name="risk_map.shp",
                data_period=ResearchPeriod(
                    start=date(2025, 1, 1), end=date(2025, 12, 31)
                ),
                spatial_coverage=SpatialCoverage(admin_codes=["330100"]),
                metadata={"crs": "EPSG:4490", "suspected_patch_count": 12},
            )
        ],
    )
    return task, evidence


def _build_policy_evidence() -> tuple[PolicyAgentTask, PolicyAgentEvidence]:
    task = PolicyAgentTask(
        task_id="policy-task-live-report",
        objective="检索并提取与耕地用途管控直接相关的现行政策条款。",
        jurisdiction="330100",
        research_period=ResearchPeriod(
            start=date(2025, 1, 1), end=date(2025, 12, 31)
        ),
    )
    evidence = PolicyAgentEvidence(
        task_id=task.task_id,
        status="success",
        evidence_items=[
            PolicyItem(
                evidence_id="policy-live-001",
                document_id="policy-doc-live-001",
                document_title="耕地用途管控办法（测试证据）",
                issuing_authority="某省自然资源厅",
                provision="第三条",
                content="对疑似耕地用途变化地块，应结合影像监测开展核查并落实整改。",
                jurisdiction="330100",
                effective_status="effective",
                period=ResearchPeriod(start=date(2020, 1, 1), end=None),
                source_url="https://example.com/policy/live-001",
            )
        ],
        facts=[
            "现行测试政策要求对疑似耕地用途变化地块开展影像与现场核查。"
        ],
    )
    return task, evidence


def _build_reviewed_state(with_policy: bool) -> SupervisorState:
    spatial_task, spatial_evidence = _build_spatial_evidence()
    delegated_tasks = DelegatedTasks(spatial_task=spatial_task)
    policy_evidence = None

    if with_policy:
        policy_task, policy_evidence = _build_policy_evidence()
        delegated_tasks.policy_task = policy_task

    state = SupervisorState(
        session_id="session-live-report",
        message_id=f"message-live-report-{'policy' if with_policy else 'spatial'}",
        run_id=f"run-live-report-{'policy' if with_policy else 'spatial'}",
        user_request=UserRequest(
            text="请基于2025年空间分析结果形成耕地非粮化监管辅助研判报告。",
            constraints={"report_type": "监管辅助研判", "do_not_invent_facts": True},
        ),
        planning_context=MessageContext(
            confirmed_requirements={
                "study_area": "330100",
                "report_period": "2025",
            }
        ),
        delegated_tasks=delegated_tasks,
        spatial_evidence=spatial_evidence,
        policy_evidence=policy_evidence,
        status="reviewing_evidence",
        current_step="review_evidence",
    )
    review_updates = EvidenceReviewer().review_evidence(state)
    assert review_updates["status"] == "reporting"
    assert review_updates["current_step"] == "generate_report"
    return state.model_copy(update=review_updates)


def _document_text(path: Path) -> str:
    document = Document(str(path))
    chunks = [paragraph.text for paragraph in document.paragraphs]
    chunks.extend(
        cell.text
        for table in document.tables
        for row in table.rows
        for cell in row.cells
    )
    return "\n".join(chunks)


def _save_generated_content(case_name: str, content: ReportContent) -> Path:
    output_dir = PATHS.tests / "artifacts" / "generate_report_live"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{case_name}.json"
    output_path.write_text(
        json.dumps(content.model_dump(mode="json"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return output_path


def _assert_natural_language_content(content: ReportContent, with_policy: bool) -> None:
    serialized = json.dumps(content.model_dump(mode="json"), ensure_ascii=False)

    assert content.executive_summary.strip()
    assert content.conclusion.strip()
    assert content.spatial_analysis.overall_findings_text.strip()
    assert content.spatial_analysis.metrics or content.spatial_analysis.spatial_patterns
    assert content.recommendations
    assert "125.6" in serialized
    assert "spatial-output-live-001" in serialized
    assert "12" in serialized

    if with_policy:
        assert content.policy_background
        assert content.policy_sources
        assert "policy-live-001" in serialized
        assert "耕地用途管控办法" in serialized
        return

    assert content.policy_background == []
    assert content.policy_sources == []
    assert all(
        recommendation.policy_evidence_ids == []
        for recommendation in content.recommendations
    )
    assert "policy-live-001" not in serialized

    warning_text = "\n".join(
        [
            content.executive_summary,
            content.policy_background_intro,
            content.spatial_analysis.limitations_text,
            content.recommendations_intro,
            content.conclusion,
            content.follow_up,
            *[
                f"{item.rationale}\n{' '.join(item.verification_needed)}"
                for item in content.recommendations
            ],
        ]
    )
    assert "政策" in warning_text
    assert re.search(r"缺失|不足|补充|核实|待定|无法支撑", warning_text)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case_name", "with_policy"),
    [
        ("policy_and_spatial", True),
        ("spatial_only", False),
    ],
)
async def test_live_llm_composes_and_renders_complete_report(
    case_name: str, with_policy: bool
) -> None:
    """验证真实 LLM 能把结构化证据转为自然语言并渲染完整 Word 报告。"""
    state = _build_reviewed_state(with_policy)
    service = SiliconFlowLLMClient()
    strategy = create_siliconflow_plan_strategy(
        PlanLLMConfig(
            provider="siliconflow",
            model=os.getenv("SILICONFLOW_MODEL", "deepseek-ai/DeepSeek-V3.2"),
            mode="json",
            temperature=0,
            max_tokens=8192,
            json_mode_supported=True,
        ),
        service,
    )
    generator = SupervisorReportGenerator(strategy)

    try:
        content = await asyncio.wait_for(generator.compose(state), timeout=180)
    finally:
        await service.client.close()

    print(f"\n===== {case_name}: LLM ReportContent =====")
    print(
        json.dumps(
            content.model_dump(mode="json"),
            ensure_ascii=False,
            indent=2,
        )
    )
    content_path = _save_generated_content(case_name, content)
    _assert_natural_language_content(content, with_policy)

    report_ref = generator.report_render(state, content)
    report_path = PATHS.root / report_ref.data_path
    assert report_path.exists()
    rendered_text = _document_text(report_path)
    assert "{{" not in rendered_text
    assert "{%" not in rendered_text
    assert "125.6" in rendered_text
    assert "耕地非粮化监管建议报告" in rendered_text

    if with_policy:
        assert "耕地用途管控办法" in rendered_text
        assert "policy-live-001" in rendered_text
    else:
        policy_section_omitted = "三、政策依据及背景分析" not in rendered_text
        policy_warning_rendered = bool(
            re.search(
                r"政策.{0,40}(缺失|不足|补充|核实|待定|无法支撑)"
                r"|(缺失|不足|补充|核实|待定|无法支撑).{0,40}政策",
                rendered_text,
            )
        )
        assert policy_section_omitted or policy_warning_rendered

    print(f"structured content: {content_path}")
    print(f"rendered report: {report_path}")

if __name__ == "__main__":
    pytest.main([
        __file__,
        "-v",
        "-s",
        "-k",
        "test_live_llm_composes_and_renders_complete_report",
    ])