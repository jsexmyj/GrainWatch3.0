import json
import re
import time
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any, Literal, TypeVar

from pydantic import BaseModel, Field

from backend.utils.logger import get_logger

logger = get_logger(__name__)

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

PlanModel = TypeVar("PlanModel", bound=BaseModel)


class PlanLLMConfig(BaseModel):
    """Skill 级通用的大模型规划配置。"""

    provider: str = Field(default="custom", description="模型提供方标识")
    model: str = Field(default="", description="模型名称")
    mode: Literal["json", "tool_calling"] = Field(
        default="tool_calling", description="规划输出模式"
    )
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, gt=0)
    json_mode_supported: bool = Field(
        default=False,
        description="模型是否支持 OpenAI 兼容的 response_format=json_object",
    )
    tool_name: str = Field(
        default="create_tool_plan", description="tool calling 模式下的函数名"
    )


class PlanLLMStrategy:
    """
    统一封装 Skill 的计划生成入口。

    为了兼容不同框架，invoke_fn 接受 prompt 与结构化参数，
    返回 str 或 dict 即可。
    """

    def __init__(
        self,
        config: PlanLLMConfig,
        invoke_fn: Callable[
            [str, dict[str, Any]],
            Awaitable[str | dict[str, Any]] | str | dict[str, Any],
        ],
        *,
        chat_model_factory: Callable[[], "BaseChatModel"] | None = None,
    ):
        self.config = config
        self.invoke_fn = invoke_fn
        self.chat_model_factory = chat_model_factory

    async def generate_structured_plan(
        self, prompt: str, schema: type[PlanModel]
    ) -> PlanModel:
        """按配置生成计划，并返回经过 Pydantic 校验的模型。"""
        if self.config.mode == "json":
            json_schema = schema.model_json_schema()
            structured_prompt = (
                f"{prompt}\n\n"
                "请严格按照以下 JSON Schema 返回 JSON 对象，使用 schema 中的字段名，"
                "不要添加额外的顶层包装。\n"
                f"{json.dumps(json_schema, ensure_ascii=False, indent=2)}"
            )
            payload = await self.generate_plan_payload(structured_prompt, json_schema)
            return schema.model_validate(payload)

        if self.chat_model_factory is None:
            raise ValueError("结构化规划需要配置 chat_model_factory。")
        model = self.chat_model_factory()
        result = await model.with_structured_output(
            schema, method="function_calling"
        ).ainvoke(prompt)
        if not isinstance(result, schema):
            raise TypeError(f"模型未返回有效的 {schema.__name__}。")
        return result

    async def generate_plan_payload(
        self,
        prompt: str,
        plan_schema: dict[str, Any],
    ) -> dict[str, Any]:
        """把提示词和配置组装成一个标准的字典，让invoke_fn处理，再讲处理结果统一解析为python字典"""
        request = {
            "mode": self.config.mode,
            "provider": self.config.provider,
            "model": self.config.model,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "json_mode_supported": self.config.json_mode_supported,
            "tool_name": self.config.tool_name,
            "response_format_schema": plan_schema,
        }
        started_at = time.perf_counter()
        output = self.invoke_fn(prompt, request)

        if hasattr(output, "__await__"):
            output = await output  # type: ignore[assignment]
            # logger.debug("输出内容: %s", output)
        if isinstance(output, dict):
            logger.info(
                "llm_plan_generated model_version=%s mode=%s elapsed_ms=%.2f output_type=dict",
                self.config.model,
                self.config.mode,
                (time.perf_counter() - started_at) * 1000,
            )
            return output
        if isinstance(output, str):
            payload = self._parse_json_output(output)
            logger.info(
                "llm_plan_generated provider=%s model_version=%s mode=%s elapsed_ms=%.2f output_type=text",
                self.config.provider,
                self.config.model,
                self.config.mode,
                (time.perf_counter() - started_at) * 1000,
            )
            return payload
        raise TypeError("LLM 规划输出必须是 dict 或 JSON 字符串。")

    @staticmethod
    def _parse_json_output(output: str) -> dict[str, Any]:
        """解析原生 JSON、Markdown JSON 或普通对话中的首个 JSON 对象。"""
        cleaned = output.strip()
        fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL)
        if fenced:
            cleaned = fenced.group(1)

        try:
            payload = json.loads(cleaned)
        except json.JSONDecodeError:
            decoder = json.JSONDecoder()
            start = cleaned.find("{")
            if start < 0:
                raise ValueError("LLM 输出中未找到 JSON 对象。") from None
            try:
                payload, _ = decoder.raw_decode(cleaned[start:])
            except json.JSONDecodeError as exc:
                raise ValueError("LLM 输出不是可解析的 JSON 对象。") from exc

        if not isinstance(payload, dict):
            raise ValueError("LLM JSON 输出必须是对象。")
        return payload
