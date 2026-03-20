# app/core/llm.py
from langchain_openai import ChatOpenAI
from app.core.config import Config


class LLMFactory:
    """集中封装 LLM 实例创建逻辑。"""

    def __init__(self) -> None:
        # 当前工厂为无状态设计，保留 __init__ 以统一类结构约定。
        pass

    @staticmethod
    def get_llm(temperature: float = 0.1):
        return ChatOpenAI(
            base_url=Config.LLM_API_BASE,
            api_key=Config.LLM_API_KEY,
            model=Config.LLM_MODEL,
            temperature=temperature,
        )


def get_llm(temperature=0.1):
    """兼容函数入口，内部委托到类工厂。"""
    return LLMFactory.get_llm(temperature=temperature)
