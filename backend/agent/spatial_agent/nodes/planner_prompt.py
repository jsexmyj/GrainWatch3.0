"""Spatial Agent 的技能级规划提示词。"""

import json

from backend.agent.spatial_agent.schemas import SkillPlan, SpatialAgentTask
from backend.agent.spatial_agent.state import ExecutionIssue


def build_skill_planning_prompt(
    task: SpatialAgentTask,
    previous_plan: SkillPlan | None = None,
    feedback: tuple[ExecutionIssue, ...] = (),
) -> str:
    data_ids = [ref.data_id for ref in task.input_refs]
    if any(not key.strip() for key in data_ids) or len(set(data_ids)) != len(data_ids):
        raise ValueError("输入数据的 data_id 必须非空且唯一。")
    context = {
        "task": task.model_dump(mode="json", exclude={"input_refs"}),
        "available_data": [ref.model_dump(mode="json") for ref in task.input_refs],
        "allowed_skills": {
            "spatial_skill": "生成或对空间数据进行分析，例如投影、裁剪、叠加和缓冲。",
            "quantitative_skill": "对已有数据或前序产物计算面积、数量和分组汇总等指标。",
        },
    }
    if previous_plan is not None:
        context["previous_plan"] = previous_plan.model_dump(mode="json")
        context["replan_feedback"] = [issue.model_dump() for issue in feedback]

    return """你是 GrainWatch 的 Spatial Agent。根据 Supervisor 委托生成完整 SkillPlan。
## 任务与输入
从 task 中读取研究区、研究时段、约束和预期产出，安排完成委托所需的技能调用。
skill_name 必须使用 allowed_skills 中的注册名。
步骤只能使用 available_data 中已提供的数据，或计划中前置步骤会生成的产物。
引用已有数据时使用其 data_id。保留任务明确指定的统计对象、指标、单位和分组口径。
禁止虚构图层、数据引用或属性字段。

## 技能职责与调用粒度
- spatial_skill 负责空间分析和空间数据处理，例如生成裁剪、叠加或缓冲后的图层。
  多项空间操作如果共同完成一个空间业务目标，由一次调用承接。
  objective 写清输入、需要满足的空间关系或范围，以及预期生成的空间产物。
- quantitative_skill 负责基于已有数据或前序产物计算面积、数量、分组汇总等指标。
  已有数据满足统计要求时，直接安排统计。同一统计对象使用同一份输入、共享同一组
  前置依赖，且多个指标可由技能一次完成时，将这些指标写入同一个 objective。
- Spatial Agent 负责分配技能级目标和声明调用之间的依赖。各技能在内部自行规划
  工具调用、参数和执行顺序。SkillPlan 仅描述技能级目标和依赖。

## 步骤依赖
先确定每次技能调用承接的目标，再填写依赖。
如果某一步必须使用前序步骤的产物，将直接前置步骤的 ID 写入 depends_on，
并在 objective 中用业务名称指明需要哪项产物。步骤 ID 只用于 step_id 和 depends_on。
只依赖已有数据的步骤填写空列表。输入均已就绪且互不依赖的步骤可并行调度。
steps 的数组位置不表示执行顺序。step_id 必须唯一，禁止自依赖、未知引用和循环依赖。

## 重规划
如果提供了 previous_plan，根据 task 和 replan_feedback 重新生成完整 SkillPlan。
为本轮所有步骤分配新 step_id，包括仍承担同一业务目标的步骤。
depends_on 只引用本轮计划中的步骤 ID。

## 本次委托的数据与反馈
""" + json.dumps(context, ensure_ascii=False)
