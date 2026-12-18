from datetime import date
import re
from pathlib import Path
import sys

import pytest
from docx import Document

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.agent.base_schemas import DataRef, ResearchPeriod, SpatialCoverage
from backend.agent.knowledge_agent.schemas import (
    PolicyAgentEvidence,
    PolicyAgentTask,
    PolicyItem,
)
from backend.agent.master_agent.nodes.generate_report import SupervisorReportGenerator
from backend.agent.master_agent.nodes.human_feedback import request_human_feedback
from backend.agent.master_agent.nodes.review_evidence import EvidenceReviewer
from backend.agent.master_agent.schemas import MessageContext, UserRequest
from backend.agent.master_agent.state import (
    DelegatedTasks,
    HumanFeedback,
    SupervisorState,
)
from backend.agent.spatial_agent.schemas import SpatialAgentEvidence, SpatialAgentTask
from backend.utils.paths import PATHS


class FakeReportStrategy:
    """模拟 with_structured_output 返回结构化 ReportContent。"""

    def __init__(self):
        self.last_prompt = ""

    async def generate_structured_plan(self, prompt, schema):
        self.last_prompt = prompt
        payload = {
            "executive_summary": "本次任务围绕耕地非粮化风险识别，已形成空间事实与政策依据。",
            "policy_background_intro": "现有政策要求为本次监管研判提供依据。",
            "policy_background": [
                {
                    "heading": "耕地保护政策",
                    "summary": "严格控制耕地用途变化，落实动态监测。",
                    "relevance": "适用于本次研究区内耕地用途核查。",
                    "policy_evidence_ids": ["policy-001"],
                }
            ],
            "spatial_analysis": {
                "overall_findings_text": "发现疑似非粮化斑块。",
                "metrics": [
                    {
                        "name": "疑似非粮化地块面积",
                        "value_text": "125.6 亩",
                        "definition": "基于输入图层叠加统计。",
                        "spatial_evidence_ids": ["spatial-output-001"],
                    }
                ],
                "spatial_patterns": [],
                "limitations_text": "需核实最新年度影像时效性。",
            },
            "recommendations_intro": "对重点区域开展分级核查。",
            "recommendations": [
                {
                    "title": "开展重点区域核查",
                    "issue_statement": "局部区域疑似用途变化较集中",
                    "action": "组织现场核查并建立台账",
                    "target_area": "研究区内重点街道",
                    "priority": "高",
                    "rationale": "空间证据与政策要求共同指向高优先级核查。",
                    "implementation_steps": [
                        "提取重点斑块清单并下发。",
                        "开展现场核验并回传图斑状态。",
                    ],
                    "spatial_evidence_ids": ["spatial-output-001"],
                    "policy_evidence_ids": ["policy-001"],
                    "verification_needed": ["需核实最新年度影像时效性。"],
                }
            ],
            "policy_sources": [
                {
                    "policy_name": "耕地用途管控办法",
                    "issuer": "某省自然资源厅",
                    "document_number": None,
                    "clause_refs": ["第三条"],
                    "effective_status": "effective",
                    "source_url_or_reference": "https://example.com/policy-001",
                    "policy_evidence_id": "policy-001",
                }
            ],
            "conclusion": "现有证据支持开展重点区域分级核查与持续跟踪。",
            "follow_up": "补充近一年监测数据并复核统计口径。",
        }
        return schema.model_validate(payload)


def _build_state(policy_jurisdiction: str = "330100") -> SupervisorState:
    spatial_task = SpatialAgentTask(
        task_id="spatial-task-001",
        objective="识别研究区疑似非粮化地块并统计面积。",
        analysis_scope={"admin_codes": ["330100"]},
        expected_outputs=["risk_map.shp"],
        research_period=ResearchPeriod(start=date(2025, 1, 1), end=date(2025, 12, 31)),
    )
    policy_task = PolicyAgentTask(
        task_id="policy-task-001",
        objective="检索并提取耕地用途管控条款。",
        jurisdiction=policy_jurisdiction,
        research_period=ResearchPeriod(start=date(2025, 1, 1), end=date(2025, 12, 31)),
    )

    spatial_evidence = SpatialAgentEvidence(
        task_id="spatial-task-001",
        status="success",
        facts=["识别疑似非粮化斑块共 125.6 亩。"],
        output_refs=[
            DataRef(
                data_id="spatial-output-001",
                data_type="vector",
                data_path="data/运行结果/mock/risk_map.shp",
                data_name="risk_map.shp",
                data_period=ResearchPeriod(
                    start=date(2025, 1, 1), end=date(2025, 12, 31)
                ),
                spatial_coverage=SpatialCoverage(admin_codes=["330100"]),
                metadata={"crs": "EPSG:4490"},
            )
        ],
    )
    policy_item = PolicyItem(
        evidence_id="policy-001",
        document_id="doc-001",
        document_title="耕地用途管控办法",
        issuing_authority="某省自然资源厅",
        provision="第三条",
        content="严控耕地用途变化，强化动态监测。",
        jurisdiction=policy_jurisdiction,
        effective_status="effective",
        period=ResearchPeriod(start=date(2020, 1, 1), end=None),
        source_url="https://example.com/policy-001",
    )
    policy_evidence = PolicyAgentEvidence(
        task_id="policy-task-001",
        status="success",
        evidence_items=[policy_item],
        facts=["已提取与耕地用途管控直接相关条款。"],
    )

    return SupervisorState(
        session_id="session-001",
        message_id="message-001",
        run_id="run-001",
        user_request=UserRequest(text="请给出研究区耕地非粮化监管建议。"),
        planning_context=MessageContext(),
        delegated_tasks=DelegatedTasks(
            spatial_task=spatial_task,
            policy_task=policy_task,
        ),
        spatial_evidence=spatial_evidence,
        policy_evidence=policy_evidence,
        status="reviewing_evidence",
        next_step="review_evidence",
    )


def test_request_human_feedback_applies_answered_replan() -> None:
    state = _build_state()
    state.human_feedback = HumanFeedback(
        status="answered",
        question="是否重规划？",
        feedback="请补充政策范围后重规划。",
        decision="replan",
    )

    updates = request_human_feedback(state)
    assert updates["status"] == "planning"
    assert updates["next_step"] == "plan_tasks"
    assert updates["replan_feedback"]


def test_review_evidence_detects_admin_conflict() -> None:
    state = _build_state(policy_jurisdiction="110000")
    updates = EvidenceReviewer().review_evidence(state)

    assert updates["status"] == "waiting_human"
    assert updates["next_step"] == "request_human_feedback"
    bundle = updates["evidence_bundle"]
    assert bundle.validation_status == "blocked"
    assert bundle.conflicts


def test_review_evidence_single_agent_skips_cross_matching() -> None:
    state = _build_state()
    state.delegated_tasks = DelegatedTasks(
        spatial_task=state.delegated_tasks.spatial_task
    )
    state.policy_evidence = None

    updates = EvidenceReviewer().review_evidence(state)
    bundle = updates["evidence_bundle"]

    assert updates["status"] == "reporting"
    assert updates["next_step"] == "generate_report"
    assert bundle.validation_status in {"passed", "partial"}
    assert not any("政策适用区域" in item.requirement for item in bundle.conflicts)
    assert not any(
        "时间范围与空间证据" in item.requirement for item in bundle.conflicts
    )


@pytest.mark.asyncio
async def test_generate_report_from_mock_evidence_to_docx() -> None:
    state = _build_state()
    review_updates = EvidenceReviewer().review_evidence(state)
    assert review_updates["status"] == "reporting"
    assert review_updates["next_step"] == "generate_report"

    reviewed_state = state.model_copy(update=review_updates)
    llm_strategy = FakeReportStrategy()
    generator = SupervisorReportGenerator(llm_strategy)
    updates = await generator.generate_report(reviewed_state)

    assert "报告生成模块" in llm_strategy.last_prompt
    assert '"validation_status": "passed"' in llm_strategy.last_prompt
    assert updates["status"] == "success"
    assert updates["next_step"] == "finish"

    report_ref = updates["report_ref"]
    assert report_ref.data_type == "docx"
    assert re.fullmatch(r"report_\d{8}_\d{6}(?:_\d+)?\.docx", report_ref.data_name)

    report_path = PATHS.root / report_ref.data_path
    assert report_path.exists()
    assert report_path.parent == (PATHS.data / "运行结果" / "report")

    doc = Document(str(report_path))
    text = "\n".join(paragraph.text for paragraph in doc.paragraphs)
    assert "耕地非粮化监管建议报告" in text
    assert "监管研判与处置建议" in text
    assert "本次任务围绕耕地非粮化风险识别" in text
    assert "{{" not in text and "{%" not in text
    assert text.count("耕地非粮化监管建议报告") == 1

    rendered_text = "\n".join(
        [text]
        + [
            cell.text
            for table in doc.tables
            for row in table.rows
            for cell in row.cells
        ]
    )
    assert "{{" not in rendered_text and "{%" not in rendered_text
    assert "耕地用途管控办法" in rendered_text
    policy_table = doc.tables[1]
    assert len(policy_table.rows) == 2
    assert policy_table.rows[1].cells[1].text == "耕地用途管控办法"
