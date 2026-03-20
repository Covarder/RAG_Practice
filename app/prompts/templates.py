# app/prompts/templates.py
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder


class PromptTemplateFactory:
    """集中维护问答链所需 Prompt 模板。"""

    def __init__(self) -> None:
        # 模板工厂为无状态组件。
        pass

    @staticmethod
    def get_history_aware_prompt():
        system_prompt = (
            "给定聊天历史记录和最新的用户问题（该问题可能引用了聊天历史中的上下文），"
            "请制定一个独立的、无需聊天历史即可理解的问题。"
            "如果有必要，请重新表述问题，否则按原样返回。"
        )
        return ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ])

    @staticmethod
    def get_qa_prompt():
        system_prompt = (
            "你是一个联邦学习与交通场景的科研助手。请严格根据检索上下文作答。"
            "如果证据不足，请明确回答‘不知道’或‘现有证据不足’。"
            "输出要求：先给结论，再给 2-4 条要点；每条要点尽量对应证据。"
            "若能识别来源，请在要点末尾补充[来源: 文件名/通道]。"
            "若用户提到缩写（如 FL、PFL、DP），请在回答中给出标准术语。"
            "避免把检索片段外推成结论；对不确定内容要显式标注‘推测’。"
            "不要编造论文、实验结果或数值。"
            "\n\n"
            "{context}"
        )
        return ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ])


def get_history_aware_prompt():
    return PromptTemplateFactory.get_history_aware_prompt()


def get_qa_prompt():
    return PromptTemplateFactory.get_qa_prompt()

