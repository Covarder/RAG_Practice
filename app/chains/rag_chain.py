# app/chains/rag_chain.py
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

# --- 导入拆分后的模块 ---
from app.core.llm import get_llm
from app.prompts.templates import get_history_aware_prompt, get_qa_prompt
from app.retrieval.retrieval import get_hybrid_graph_retriever


class RagChainFactory:
    """负责组装历史感知 + 检索问答的完整链路。"""

    def __init__(self) -> None:
        # 链路工厂按需构建，不持有运行时状态。
        pass

    @staticmethod
    def build_advanced_rag_chain():
        llm = get_llm()
        retriever = get_hybrid_graph_retriever()
        history_aware_retriever = create_history_aware_retriever(
            llm,
            retriever,
            get_history_aware_prompt(),
        )
        question_answer_chain = create_stuff_documents_chain(
            llm,
            get_qa_prompt(),
        )
        return create_retrieval_chain(history_aware_retriever, question_answer_chain)


def build_advanced_rag_chain():
    return RagChainFactory.build_advanced_rag_chain()
