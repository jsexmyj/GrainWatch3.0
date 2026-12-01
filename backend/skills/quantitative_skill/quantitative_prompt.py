import json
from typing import Any

from backend.agent.base_schemas import BaseSkillTask


def build_quantitative_planning_prompt(
    task: BaseSkillTask,
    tool_catalog: dict[str, dict[str, Any]],
    output_mode: str = "tool_calling",
) -> str:
    payload = {
        "task": task.model_dump(mode="json"),
        "tools": tool_catalog,
        "output_mode": output_mode,
        "output_contract": {
            "plan_id": "string",
            "steps": [
                {
                    "step_id": "unique string",
                    "tool_name": "registered statistics tool",
                    "arguments": "tool input object",
                    "output_key": "optional unique context key",
                    "on_failure": "raise or warn",
                }
            ],
        },
    }
    return (
        "You are a quantitative GIS planner for tasks from the spatial agent. "
        "Use only the listed statistics tools and satisfy their input schemas. "
        # 最小充分规划原则
        "Generate the minimal sufficient plan to satisfy the task. "
        "Use a single tool when its outputs fully satisfy the requested result. "
        "Do not add redundant calculation or aggregation steps. "
        # 工具依赖规则
        "Independent steps run concurrently; express actual data dependencies with "
        "${steps.<step_id>.data}. Never impose an artificial sequential chain. "
        # 数据引用规则
        "Use ${inputs.<data_id>} or a supplied file path as gdf/source. "
        "The executor loads vector files into GeoDataFrames automatically; "
        "raster tools receive paths. "
        # Skill 职责边界
        "Do not plan vector_load, reprojection, repair, or other skills. "
        "Area/length require an appropriate projected CRS; "
        "do not invent CRS or fields. "
        # 整体统计与分组统计规则
        "Generate the minimal sufficient plan without redundant tool calls. "
        "For overall area or length totals, use vector_area or vector_length "
        "directly, as their metadata contains the corresponding totals. "
        "For grouped area or length statistics, use the corresponding "
        "measurement tool followed by group_aggregate, referencing "
        "the generated measurement field as metric. "
        # 异常处理规则
        "Default on_failure to raise. "
        "Use warn only for explicitly recoverable failures; "
        "invalid data always raises. "
        # 输出约束
        "Return only the plan object or tool-call arguments.\n"
        f"{json.dumps(payload, ensure_ascii=False, default=str)}"
    )
