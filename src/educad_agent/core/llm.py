"""大语言模型统一工厂模块。

职责：
- 基于 langchain-openai 封装 OpenAI 兼容的 ChatModel（DeepSeek / 通义千问 / 本地 vLLM 均适用）；
- 提供 `get_structured_llm(schema)`，用原生 `with_structured_output` 替代老旧的 JsonOutputParser。
"""

from typing import Type, TypeVar

from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from educad_agent.core.settings import settings

T = TypeVar("T", bound=BaseModel)


def get_llm(temperature: float = 0.0, streaming: bool = False) -> ChatOpenAI:
    """创建一个配置好的大语言模型实例。

    Args:
        temperature: 采样温度。抽取/路由/生成 Cypher 默认用 0.0 保证稳定；自然语言讲解可用 0.3~0.7。
        streaming: 是否开启流式输出（LangGraph astream 推流时开启）。
    """
    if not settings.llm_api_key:
        raise ValueError("未检测到 LLM_API_KEY，请先在项目根目录 .env 中配置。")

    return ChatOpenAI(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        temperature=temperature,
        streaming=streaming,
    )


def get_structured_llm(schema: Type[T], temperature: float = 0.0):
    """返回绑定了 Pydantic 结构化输出约束的模型。

    相比老写法（把 JSON 格式拼进 Prompt 再用 JsonOutputParser 正则解析），
    `with_structured_output` 直接让模型按 Schema 返回并自动校验为 Pydantic 对象。
    """
    return get_llm(temperature=temperature, streaming=False).with_structured_output(schema)


if __name__ == "__main__":
    from pydantic import Field

    # 1. 普通对话冒烟测试
    llm = get_llm(temperature=0.0)
    reply = llm.invoke("用一句话解释工程图学中的“正投影法”。")
    print("[普通对话测试]", reply.content)

    # 2. 结构化输出冒烟测试
    class ConceptBrief(BaseModel):
        name: str = Field(description="概念名称")
        definition: str = Field(description="一句话定义")

    structured = get_structured_llm(ConceptBrief)
    parsed = structured.invoke("请提取概念：积聚性，并给出一句话定义。")
    print("[结构化输出测试]", type(parsed).__name__, parsed.model_dump())
