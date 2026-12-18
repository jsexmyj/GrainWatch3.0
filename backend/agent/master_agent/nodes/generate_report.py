"""Supervisor 报告生成节点：证据整合、结构化生成与 Word 落盘。"""

from datetime import datetime
import json
from pathlib import Path
import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.agent.base_schemas import DataRef, build_spatial_coverage_from_scope
from backend.agent.master_agent.state import (
    HumanFeedback,
    SupervisorIssue,
    SupervisorState,
)
from backend.skills.planner_llm_strategy import PlanLLMStrategy
from backend.utils.logger import get_logger
from backend.utils.paths import PATHS

logger = get_logger("master_agent.generate_report")


class ReportTaskInfo(BaseModel):
    """模板中的任务信息，由本地任务状态确定。"""

    task_name: str = ""
    study_area: str = ""
    objective: str = ""
    scope_description: str = ""
    data_basis_text: str = ""


class ReportMetadata(BaseModel):
    """报告元数据。"""

    report_date: str = ""
    report_id: str = ""


class PolicyBackgroundItem(BaseModel):
    """与任务直接相关的政策要求条目。"""

    heading: str = Field(description="政策名称或主题")
    summary: str = Field(description="政策要求概括")
    relevance: str = Field(default="", description="对当前任务的适用性说明")
    policy_evidence_ids: list[str] = Field(
        default_factory=list, description="关联政策证据 ID"
    )


class SpatialMetric(BaseModel):
    """地理现状分析中的量化指标。"""

    name: str = Field(description="指标名称")
    value_text: str = Field(description="指标值和单位，保留输入精度")
    definition: str = Field(default="", description="统计口径或解释")
    spatial_evidence_ids: list[str] = Field(
        default_factory=list, description="关联空间证据 ID"
    )


class SpatialPattern(BaseModel):
    """空间分布特征。"""

    title: str = Field(description="空间分布特征标题")
    description: str = Field(description="空间分布描述")
    spatial_evidence_ids: list[str] = Field(
        default_factory=list, description="关联空间证据 ID"
    )


class SpatialAnalysis(BaseModel):
    """地理现状分析章节。"""

    overall_findings_text: str = ""
    metrics: list[SpatialMetric] = Field(default_factory=list)
    spatial_patterns: list[SpatialPattern] = Field(default_factory=list)
    limitations_text: str = ""


class RegulatorySuggestion(BaseModel):
    """单条监管建议。"""

    title: str = Field(description="建议标题")
    issue_statement: str = Field(description="问题或监管关注点")
    action: str = Field(description="建议措施")
    target_area: str = Field(description="建议对象或建议区域")
    priority: Literal["高", "中", "低", "待定"] = Field(
        default="待定", description="建议优先级"
    )
    rationale: str = Field(description="依据与理由")
    implementation_steps: list[str] = Field(
        default_factory=list, description="可执行实施步骤"
    )
    spatial_evidence_ids: list[str] = Field(
        default_factory=list, description="关联空间证据 ID"
    )
    policy_evidence_ids: list[str] = Field(
        default_factory=list, description="关联政策证据 ID"
    )
    verification_needed: list[str] = Field(
        default_factory=list, description="待核实事项"
    )


class PolicySource(BaseModel):
    """政策来源附录条目。"""

    policy_name: str = Field(description="政策文件名称")
    issuer: str = Field(default="", description="发文机关")
    document_number: str | None = Field(default=None, description="发文字号")
    clause_refs: list[str] = Field(default_factory=list, description="条款定位")
    effective_status: str = Field(default="unknown", description="政策有效状态")
    source_url_or_reference: str = Field(default="", description="来源链接或引用")
    policy_evidence_id: str = Field(description="对应的政策证据 ID")


class ReportContent(BaseModel):
    """与 Report_Template.docx 变量结构一致的报告数据契约。"""

    subtitle: str = "耕地非粮化监管辅助研判报告"
    task: ReportTaskInfo = Field(default_factory=ReportTaskInfo)
    metadata: ReportMetadata = Field(default_factory=ReportMetadata)
    executive_summary: str = Field(description="报告摘要")
    policy_background_intro: str = ""
    policy_background: list[PolicyBackgroundItem] = Field(default_factory=list)
    spatial_analysis: SpatialAnalysis = Field(default_factory=SpatialAnalysis)
    recommendations_intro: str = ""
    recommendations: list[RegulatorySuggestion] = Field(default_factory=list)
    conclusion: str = Field(description="结论")
    follow_up: str = Field(default="", description="后续工作")
    policy_sources: list[PolicySource] = Field(default_factory=list)
    evidence_traceability_note: str = (
        "空间证据和政策证据标识用于关联系统中的执行记录、数据资产及政策来源。"
    )


def _relative_to_root(path: Path) -> str:
    try:
        return path.resolve().relative_to(PATHS.root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _unique_ids(values: list[str]) -> set[str]:
    return {value for value in values if value}


def _join_sentences(values: list[str]) -> str:
    result = ""
    for value in values:
        value = value.strip()
        if not value:
            continue
        if result:
            result += (
                " "
                if result.endswith(("。", "！", "？", "；", ".", "!", "?", ";"))
                else "；"
            )
        result += value
    return result


class SupervisorReportGenerator:
    """将核验后的证据整合为报告内容并使用 Word 模板渲染。"""

    def __init__(
        self,
        llm_strategy: PlanLLMStrategy,
        *,
        prompt_path: Path | None = None,
        template_path: Path | None = None,
    ):
        self.llm_strategy = llm_strategy
        self.prompt_path = prompt_path or PATHS.resources_path(
            "prompts", "report_generation.md"
        )
        self.template_path = template_path or PATHS.resources_path(
            "template", "Report_Template.docx"
        )

    @staticmethod
    def _spatial_evidence_ids(state: SupervisorState) -> set[str]:
        refs = list(state.output_refs)
        if state.spatial_evidence is not None:
            refs.extend(state.spatial_evidence.output_refs)
        return _unique_ids([ref.data_id for ref in refs])

    @staticmethod
    def _policy_evidence_ids(state: SupervisorState) -> set[str]:
        ids = [item.evidence_id for item in state.policy_items]
        if state.policy_evidence is not None:
            ids.extend(
                item.evidence_id for item in state.policy_evidence.evidence_items
            )
        return _unique_ids(ids)

    @classmethod
    def _build_compose_prompt(cls, state: SupervisorState, instruction: str) -> str:
        payload = {
            "task_context": {
                "user_request": state.user_request.model_dump(mode="json"),
                "planning_context": state.planning_context.model_dump(mode="json"),
                "delegated_tasks": state.delegated_tasks.model_dump(mode="json"),
            },
            "spatial_evidence": (
                state.spatial_evidence.model_dump(mode="json")
                if state.spatial_evidence is not None
                else None
            ),
            "policy_evidence": (
                state.policy_evidence.model_dump(mode="json")
                if state.policy_evidence is not None
                else None
            ),
            "validated_evidence_bundle": (
                state.evidence_bundle.model_dump(mode="json")
                if state.evidence_bundle is not None
                else None
            ),
            "merged_facts": state.merged_facts,
            "spatial_evidence_ids": sorted(cls._spatial_evidence_ids(state)),
            "policy_evidence_ids": sorted(cls._policy_evidence_ids(state)),
        }
        return (
            f"{instruction}\n\n"
            "# 结构化输入\n"
            f"{json.dumps(payload, ensure_ascii=False, indent=2)}"
        )

    @staticmethod
    def _task_info(state: SupervisorState) -> ReportTaskInfo:
        spatial_task = state.delegated_tasks.spatial_task
        policy_task = state.delegated_tasks.policy_task
        scope = spatial_task.analysis_scope if spatial_task else {}
        coverage = build_spatial_coverage_from_scope(scope)
        admin_codes = list(coverage.admin_codes) if coverage else []
        if not admin_codes and state.spatial_evidence:
            for ref in state.spatial_evidence.output_refs:
                if ref.spatial_coverage:
                    admin_codes.extend(ref.spatial_coverage.admin_codes)
        admin_codes = list(dict.fromkeys(str(code) for code in admin_codes))
        study_area = "、".join(admin_codes) if admin_codes else "见任务研究范围说明"

        evidence_facts: list[str] = []
        refs: list[DataRef] = []
        if state.spatial_evidence is not None:
            evidence_facts.extend(state.spatial_evidence.facts)
            refs.extend(state.spatial_evidence.output_refs)
        if state.policy_evidence is not None:
            evidence_facts.extend(state.policy_evidence.facts)
        data_basis = list(dict.fromkeys(evidence_facts))
        data_basis.extend(f"空间数据：{ref.data_name}" for ref in refs if ref.data_name)

        objective = (
            spatial_task.objective
            if spatial_task
            else policy_task.objective if policy_task else state.user_request.text
        )
        scope_description = (
            f"研究范围涉及行政区划代码：{study_area}。"
            if admin_codes
            else "研究范围以用户任务及已核验空间证据为准。"
        )
        return ReportTaskInfo(
            task_name=state.user_request.text,
            study_area=study_area,
            objective=objective,
            scope_description=scope_description,
            data_basis_text=_join_sentences(data_basis)
            or "当前未提供可补充的数据说明。",
        )

    @classmethod
    def _validate_evidence_references(
        cls, content: ReportContent, state: SupervisorState
    ) -> None:
        spatial_ids = cls._spatial_evidence_ids(state)
        policy_ids = cls._policy_evidence_ids(state)

        references: list[tuple[str, list[str], set[str]]] = []
        references.extend(
            ("政策背景", item.policy_evidence_ids, policy_ids)
            for item in content.policy_background
        )
        references.extend(
            ("空间指标", item.spatial_evidence_ids, spatial_ids)
            for item in content.spatial_analysis.metrics
        )
        references.extend(
            ("空间分布", item.spatial_evidence_ids, spatial_ids)
            for item in content.spatial_analysis.spatial_patterns
        )
        for item in content.recommendations:
            references.append(
                ("监管建议的空间证据", item.spatial_evidence_ids, spatial_ids)
            )
            references.append(
                ("监管建议的政策证据", item.policy_evidence_ids, policy_ids)
            )
        invalid = [
            f"{label}引用了未知证据 ID：{evidence_id}"
            for label, ids, allowed in references
            for evidence_id in ids
            if evidence_id not in allowed
        ]
        invalid.extend(
            f"政策来源附录引用了未知政策证据 ID：{source.policy_evidence_id}"
            for source in content.policy_sources
            if source.policy_evidence_id not in policy_ids
        )
        if invalid:
            raise ValueError("；".join(invalid))

    async def compose(self, state: SupervisorState) -> ReportContent:
        """调用 LLM，将已核验的空间与政策证据整合为结构化报告。"""

        instruction = self.prompt_path.read_text(encoding="utf-8")
        prompt = self._build_compose_prompt(state, instruction)
        content = await self.llm_strategy.generate_structured_plan(
            prompt, ReportContent
        )
        if not isinstance(content, ReportContent):
            raise TypeError("报告生成模型未返回有效的 ReportContent。")

        self._validate_evidence_references(content, state)
        now = datetime.now()
        return content.model_copy(
            update={
                "task": self._task_info(state),
                "metadata": ReportMetadata(
                    report_date=now.strftime("%Y-%m-%d"),
                    report_id=state.run_id,
                ),
            }
        )

    def report_render(self, state: SupervisorState, content: ReportContent) -> DataRef:
        """用 docxtpl 执行模板变量与循环，再输出 Word 文档。"""

        try:
            from docxtpl import DocxTemplate
        except ImportError as exc:
            raise RuntimeError("缺少 docxtpl 依赖，无法渲染 Word 报告模板。") from exc

        if not self.template_path.is_file():
            raise FileNotFoundError(f"报告模板不存在：{self.template_path}")

        output_dir = PATHS.data / "运行结果" / "report"
        output_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = output_dir / f"report_{timestamp}.docx"
        suffix = 2
        while output_path.exists():
            output_path = output_dir / f"report_{timestamp}_{suffix}.docx"
            suffix += 1

        report_data = content.model_dump(mode="json")
        replacements = {
            **{
                evidence_id: "相关空间证据"
                for evidence_id in self._spatial_evidence_ids(state)
            },
            **{
                evidence_id: "相关政策依据"
                for evidence_id in self._policy_evidence_ids(state)
            },
        }

        def clean_prose(value: Any) -> Any:
            if isinstance(value, str):
                for evidence_id in sorted(replacements, key=len, reverse=True):
                    if not evidence_id.isdigit():
                        value = re.sub(
                            rf"(?<![A-Za-z0-9_-]){re.escape(evidence_id)}(?![A-Za-z0-9_-])",
                            lambda match: replacements[evidence_id],
                            value,
                        )
                return value.replace("。；", "。").replace("。;", "。")
            if isinstance(value, list):
                return [clean_prose(item) for item in value]
            if isinstance(value, dict):
                return {
                    key: (
                        item
                        if key.endswith("_evidence_ids") or key == "policy_evidence_id"
                        else clean_prose(item)
                    )
                    for key, item in value.items()
                }
            return value

        report_data = {
            key: value if key == "policy_sources" else clean_prose(value)
            for key, value in report_data.items()
        }
        for recommendation in report_data["recommendations"]:
            for field in ("implementation_steps", "verification_needed"):
                recommendation[field] = [_join_sentences(recommendation[field])]

        doc = DocxTemplate(str(self.template_path))
        doc.init_docx()
        for paragraph in doc.docx.paragraphs:
            if "_evidence_ids" in paragraph.text:
                paragraph._element.getparent().remove(paragraph._element)
            for field in ("value_text", "definition"):
                if re.search(rf"\{{\{{\s*metric\.{field}\s*\}}\}}。", paragraph.text):
                    for metric in report_data["spatial_analysis"]["metrics"]:
                        metric[field] = metric[field].rstrip().rstrip("。")
        doc.render({"report": report_data})

        spatial_ids = sorted(self._spatial_evidence_ids(state))
        policy_ids = sorted(self._policy_evidence_ids(state))
        for paragraph in doc.docx.paragraphs:
            if paragraph.text.startswith("附录 A："):
                for run in paragraph.runs:
                    run.text = run.text.replace("政策来源清单", "政策来源与证据标识")
            if paragraph.text.startswith("附录 B："):
                if spatial_ids:
                    paragraph.insert_paragraph_before(
                        f"空间证据标识：{'、'.join(spatial_ids)}"
                    )
                if policy_ids:
                    paragraph.insert_paragraph_before(
                        f"政策证据标识：{'、'.join(policy_ids)}"
                    )
                break
        doc.save(str(output_path))

        relative_path = _relative_to_root(output_path)
        return DataRef(
            data_id=f"report:{state.run_id}:{timestamp}",
            data_type="docx",
            data_path=relative_path,
            data_name=output_path.name,
            metadata={
                "template_path": _relative_to_root(self.template_path),
                "generated_at": datetime.now().isoformat(),
                "section_counts": {
                    "policy_background": len(content.policy_background),
                    "spatial_metrics": len(content.spatial_analysis.metrics),
                    "spatial_patterns": len(content.spatial_analysis.spatial_patterns),
                    "recommendations": len(content.recommendations),
                    "policy_sources": len(content.policy_sources),
                },
            },
        )

    async def generate_report(self, state: SupervisorState) -> dict[str, Any]:
        """LangGraph 节点：生成并落盘最终报告。"""

        if state.evidence_bundle is None:
            issue = SupervisorIssue(
                stage="reporting",
                message="缺少已核验证据，无法生成报告。",
                retryable=True,
            )
            return {
                "status": "failed",
                "next_step": "finish",
                "issues": [*state.issues, issue],
                "updated_at": datetime.now(),
            }

        if state.evidence_bundle.validation_status == "blocked":
            issue = SupervisorIssue(
                stage="reporting",
                message="证据核验处于阻断状态，需人工确认后才能生成报告。",
                retryable=True,
            )
            return {
                "status": "waiting_human",
                "next_step": "request_human_feedback",
                "issues": [*state.issues, issue],
                "human_feedback": HumanFeedback(
                    status="waiting",
                    question="证据存在冲突，是否继续生成报告、重规划或终止？",
                ),
                "updated_at": datetime.now(),
            }

        try:
            content = await self.compose(state)
            report_ref = self.report_render(state, content)
        except Exception as exc:
            logger.exception("报告生成失败，run_id=%s", state.run_id)
            issue = SupervisorIssue(
                stage="reporting",
                message=f"报告生成失败：{exc}",
                retryable=True,
            )
            return {
                "status": "failed",
                "next_step": "finish",
                "issues": [*state.issues, issue],
                "updated_at": datetime.now(),
            }

        final_status = (
            "partial"
            if state.evidence_bundle.validation_status == "partial"
            else "success"
        )
        return {
            "report_ref": report_ref,
            "status": final_status,
            "next_step": "finish",
            "updated_at": datetime.now(),
        }
