"""从当前计划的 Skill 结果直接汇总空间证据。"""

from backend.agent.base_schemas import DataRef, build_spatial_coverage_from_scope
from backend.agent.spatial_agent.schemas import SpatialAgentEvidence
from backend.agent.spatial_agent.state import SpatialAgentState
from backend.skills.quantitative_skill.schemas import QuantitativeSkillEvidence


def _fill_ref_defaults(
    ref: DataRef,
    default_period,
    default_coverage,
) -> DataRef:
    update = {}
    if ref.data_period is None and default_period is not None:
        update["data_period"] = default_period
    if ref.spatial_coverage is None and default_coverage is not None:
        update["spatial_coverage"] = default_coverage
    return ref.model_copy(update=update) if update else ref


def build_evidence(state: SpatialAgentState) -> dict[str, SpatialAgentEvidence]:
    """保留 Skill 返回的原始事实和可用产物，并附上核验反馈。"""
    facts: list[str] = []
    refs: dict[str, DataRef] = {}
    warnings: list[str] = []
    default_period = state.task.research_period
    default_coverage = build_spatial_coverage_from_scope(state.task.analysis_scope)
    errors = [issue.message for issue in state.current_issues]
    steps = state.current_plan.steps if state.current_plan else []
    for step in steps:
        record = state.step_states.get(step.step_id)
        if record is None:
            continue
        errors.extend(record.errors)
        if record.review.status == "failed":
            errors.append(record.review.reason)
        evidence = record.evidence
        if evidence is None:
            continue
        facts.extend(evidence.facts)
        for ref in evidence.output_refs:
            refs.setdefault(
                ref.data_id,
                _fill_ref_defaults(ref, default_period, default_coverage),
            )
        if evidence.error:
            errors.append(evidence.error)
        if isinstance(evidence, QuantitativeSkillEvidence):
            warnings.extend(evidence.warnings)

    if state.review.status == "passed":
        status = "success"
    else:
        status = "partial" if facts or refs else "failed"
        errors.append(state.review.reason)
    return {
        "final_result": SpatialAgentEvidence(
            task_id=state.task.task_id,
            status=status,
            facts=facts,
            output_refs=list(refs.values()),
            warnings=list(dict.fromkeys(warnings)),
            errors=list(dict.fromkeys(error for error in errors if error)),
        )
    }
