"""Supervisor 证据核验节点。"""

from datetime import datetime
from pathlib import PurePath

from backend.agent.base_schemas import ResearchPeriod
from backend.agent.knowledge_agent.schemas import PolicyAgentEvidence
from backend.agent.master_agent.schemas import EvidenceBundle, EvidenceIssue
from backend.agent.master_agent.state import (
    HumanFeedback,
    SupervisorIssue,
    SupervisorState,
)
from backend.agent.spatial_agent.schemas import SpatialAgentEvidence


def _normalize_tokens(values: list[str]) -> set[str]:
    return {value.strip().casefold() for value in values if value and value.strip()}


def _period_overlap(left: ResearchPeriod, right: ResearchPeriod) -> bool:
    if left.end and right.start and left.end < right.start:
        return False
    if right.end and left.start and right.end < left.start:
        return False
    return True


def _extract_spatial_admin_codes(
    state: SupervisorState,
    spatial_evidence: SpatialAgentEvidence | None,
) -> set[str]:
    codes: list[str] = []
    spatial_task = state.delegated_tasks.spatial_task
    if spatial_task is not None:
        scope = spatial_task.analysis_scope
        raw_codes = (
            scope.get("admin_codes")
            or scope.get("admin_code")
            or scope.get("research_admin_codes")
            or scope.get("research_admin_code")
        )
        if isinstance(raw_codes, str):
            codes.append(raw_codes)
        elif isinstance(raw_codes, (list, tuple, set)):
            codes.extend(str(code) for code in raw_codes)

    if spatial_evidence is not None:
        for ref in spatial_evidence.output_refs:
            coverage = ref.spatial_coverage
            if coverage is not None:
                codes.extend(coverage.admin_codes)

    return _normalize_tokens(codes)


def _extract_policy_jurisdictions(
    state: SupervisorState,
    policy_evidence: PolicyAgentEvidence | None,
) -> set[str]:
    jurisdictions: list[str] = []
    policy_task = state.delegated_tasks.policy_task
    if policy_task is not None and policy_task.jurisdiction:
        jurisdictions.append(policy_task.jurisdiction)

    if policy_evidence is not None:
        for item in policy_evidence.evidence_items:
            if item.jurisdiction:
                jurisdictions.append(item.jurisdiction)

    return _normalize_tokens(jurisdictions)


def _location_compatible(spatial_codes: set[str], policy_codes: set[str]) -> bool:
    if not spatial_codes or not policy_codes:
        return True

    for left in spatial_codes:
        for right in policy_codes:
            if (
                left == right
                or left.startswith(right)
                or right.startswith(left)
                or left in right
                or right in left
            ):
                return True
    return False


def _extract_spatial_periods(
    state: SupervisorState,
    spatial_evidence: SpatialAgentEvidence | None,
) -> list[tuple[str, ResearchPeriod]]:
    periods: list[tuple[str, ResearchPeriod]] = []

    spatial_task = state.delegated_tasks.spatial_task
    if spatial_task is not None and spatial_task.research_period is not None:
        periods.append(("spatial_task", spatial_task.research_period))

    if spatial_evidence is not None:
        for ref in spatial_evidence.output_refs:
            if ref.data_period is not None:
                periods.append((ref.data_id, ref.data_period))

    return periods


def _extract_policy_periods(
    state: SupervisorState,
    policy_evidence: PolicyAgentEvidence | None,
) -> list[tuple[str, ResearchPeriod]]:
    periods: list[tuple[str, ResearchPeriod]] = []

    policy_task = state.delegated_tasks.policy_task
    if policy_task is not None and policy_task.research_period is not None:
        periods.append(("policy_task", policy_task.research_period))

    if policy_evidence is not None:
        for item in policy_evidence.evidence_items:
            if item.period is not None:
                periods.append((item.evidence_id, item.period))

    return periods


def _validate_expected_outputs(
    state: SupervisorState,
    spatial_evidence: SpatialAgentEvidence | None,
) -> list[EvidenceIssue]:
    spatial_task = state.delegated_tasks.spatial_task
    if spatial_task is None or not spatial_task.expected_outputs:
        return []

    if spatial_evidence is None:
        return [
            EvidenceIssue(
                requirement="未收到空间证据，无法核验预期输出。", evidence_ids=[]
            )
        ]

    output_ids = [ref.data_id for ref in spatial_evidence.output_refs]
    available_labels = set()
    for ref in spatial_evidence.output_refs:
        available_labels.add(ref.data_id.casefold())
        available_labels.add(ref.data_name.casefold())
        available_labels.add(ref.data_path.casefold())
        available_labels.add(PurePath(ref.data_path).name.casefold())
        available_labels.add(PurePath(ref.data_path).stem.casefold())

    missing: list[EvidenceIssue] = []
    for expected in spatial_task.expected_outputs:
        token = expected.strip().casefold()
        if not token:
            continue
        if token not in available_labels:
            missing.append(
                EvidenceIssue(
                    requirement=f"缺少预期空间输出：{expected}",
                    evidence_ids=output_ids,
                )
            )
    return missing


class EvidenceReviewer:
    """规则化核验空间证据与政策证据的一致性与可用性。"""

    def review_evidence(self, state: SupervisorState) -> dict[str, object]:
        spatial_evidence = state.spatial_evidence
        policy_evidence = state.policy_evidence
        has_cross_evidence = (
            spatial_evidence is not None and policy_evidence is not None
        )

        missing_requirements: list[EvidenceIssue] = []
        conflicts: list[EvidenceIssue] = []

        if state.delegated_tasks.spatial_task is not None and spatial_evidence is None:
            missing_requirements.append(
                EvidenceIssue(requirement="未收到空间子智能体证据。", evidence_ids=[])
            )
        if state.delegated_tasks.policy_task is not None and policy_evidence is None:
            missing_requirements.append(
                EvidenceIssue(requirement="未收到政策子智能体证据。", evidence_ids=[])
            )

        if spatial_evidence is not None and spatial_evidence.status == "failed":
            conflicts.append(
                EvidenceIssue(requirement="空间证据执行失败。", evidence_ids=[])
            )
        if policy_evidence is not None and policy_evidence.status == "failed":
            conflicts.append(
                EvidenceIssue(requirement="政策证据执行失败。", evidence_ids=[])
            )

        if policy_evidence is not None and not policy_evidence.evidence_items:
            missing_requirements.append(
                EvidenceIssue(
                    requirement="政策证据缺少可引用条款明细。", evidence_ids=[]
                )
            )

        if (
            spatial_evidence is not None
            and not spatial_evidence.facts
            and not spatial_evidence.output_refs
        ):
            missing_requirements.append(
                EvidenceIssue(
                    requirement="空间证据缺少关键事实或结果文件。", evidence_ids=[]
                )
            )

        missing_requirements.extend(_validate_expected_outputs(state, spatial_evidence))

        # 仅在两个子智能体都返回了证据时，执行跨来源的时间/区域一致性匹配。
        if has_cross_evidence:
            spatial_periods = _extract_spatial_periods(state, spatial_evidence)
            policy_periods = _extract_policy_periods(state, policy_evidence)

            if spatial_periods and policy_periods:
                for policy_id, policy_period in policy_periods:
                    if not any(
                        _period_overlap(spatial_period, policy_period)
                        for _, spatial_period in spatial_periods
                    ):
                        conflicts.append(
                            EvidenceIssue(
                                requirement=(
                                    "政策证据时间范围与空间证据/任务时段不重叠。"
                                ),
                                evidence_ids=[policy_id],
                            )
                        )
            else:
                if not spatial_periods:
                    missing_requirements.append(
                        EvidenceIssue(
                            requirement="空间证据缺少可核验时间范围。",
                            evidence_ids=[],
                        )
                    )
                if not policy_periods:
                    missing_requirements.append(
                        EvidenceIssue(
                            requirement="政策证据缺少可核验时间范围。",
                            evidence_ids=[],
                        )
                    )

            spatial_codes = _extract_spatial_admin_codes(state, spatial_evidence)
            policy_codes = _extract_policy_jurisdictions(state, policy_evidence)
            if not _location_compatible(spatial_codes, policy_codes):
                evidence_ids = [
                    item.evidence_id for item in policy_evidence.evidence_items
                ]
                conflicts.append(
                    EvidenceIssue(
                        requirement="空间证据覆盖区域与政策适用区域不一致。",
                        evidence_ids=evidence_ids,
                    )
                )

        if conflicts:
            validation_status = "blocked"
        elif missing_requirements:
            validation_status = "partial"
        else:
            validation_status = "passed"

        items = [
            evidence
            for evidence in (spatial_evidence, policy_evidence)
            if evidence is not None
        ]
        bundle = EvidenceBundle(
            items=items,
            validation_status=validation_status,
            missing_requirements=missing_requirements,
            conflicts=conflicts,
        )

        merged_facts = []
        output_refs = []
        policy_items = []
        if spatial_evidence is not None:
            merged_facts.extend(spatial_evidence.facts)
            output_refs.extend(spatial_evidence.output_refs)
        if policy_evidence is not None:
            merged_facts.extend(policy_evidence.facts)
            policy_items.extend(policy_evidence.evidence_items)

        deduped_facts = list(
            dict.fromkeys(fact for fact in merged_facts if fact.strip())
        )
        base_issues = [
            issue for issue in state.issues if issue.stage != "evidence_review"
        ]

        updates: dict[str, object] = {
            "evidence_bundle": bundle,
            "merged_facts": deduped_facts,
            "output_refs": output_refs,
            "policy_items": policy_items,
            "updated_at": datetime.now(),
        }

        if validation_status == "blocked":
            summary_items = [
                item.requirement for item in conflicts + missing_requirements
            ]
            summary = "；".join(summary_items) if summary_items else "证据核验未通过。"
            issue = SupervisorIssue(
                stage="evidence_review",
                message=f"证据核验阻断：{summary}",
                evidence_ids=[
                    evidence_id
                    for item in conflicts + missing_requirements
                    for evidence_id in item.evidence_ids
                ],
                retryable=True,
            )
            updates.update(
                {
                    "status": "waiting_human",
                    "current_step": "request_human_feedback",
                    "issues": [*base_issues, issue],
                    "human_feedback": HumanFeedback(
                        status="waiting",
                        question=(
                            "证据核验发现冲突或关键缺失，请选择继续、重规划或终止，"
                            "并补充需要核实的信息。"
                        ),
                    ),
                }
            )
            return updates

        if validation_status == "partial":
            summary = "；".join(item.requirement for item in missing_requirements)
            issue = SupervisorIssue(
                stage="evidence_review",
                message=f"证据核验部分通过：{summary}",
                retryable=False,
            )
            base_issues = [*base_issues, issue]

        updates.update(
            {
                "status": "reporting",
                "current_step": (
                    "plan_tasks"
                    if validation_status == "partial"
                    else "generate_report"
                ),
                "issues": base_issues,
                "human_feedback": HumanFeedback(),
            }
        )
        return updates
