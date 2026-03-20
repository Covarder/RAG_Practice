import uuid
import requests
import streamlit as st


# --- 配置 ---
API_URL = "http://localhost:8080/analyze"
PAGE_TITLE = "智能知识决策系统"
PAGE_ICON = "🤖"
st.set_page_config(page_title=PAGE_TITLE, page_icon=PAGE_ICON)


class StreamlitRagApp:
    """Streamlit 交互应用。"""

    def __init__(self, api_url: str = API_URL):
        self.api_url = api_url

    @staticmethod
    def _format_confidence(confidence) -> tuple[str, str]:
        try:
            value = float(confidence)
        except (TypeError, ValueError):
            return "未知", "未知"
        if value >= 0.75:
            level = "高"
        elif value >= 0.45:
            level = "中"
        else:
            level = "低"
        return level, f"{value:.2f}"

    @staticmethod
    def _build_citation_text(citations: list, evidence: list) -> str:
        lines = []
        if citations:
            lines.append("[引用来源]")
            for idx, item in enumerate(citations, start=1):
                source = item.get("source", "unknown_source")
                filename = item.get("filename", "unknown_file")
                chunk_id = item.get("chunk_id")
                page = item.get("page")
                channel = item.get("channel")
                lines.append(
                    f"[{idx}] {filename} | source={source} | chunk={chunk_id} | page={page} | channel={channel}"
                )
        if evidence:
            lines.append("\n[证据片段]")
            for idx, item in enumerate(evidence, start=1):
                source = item.get("source", "unknown_source")
                chunk_id = item.get("chunk_id")
                channel = item.get("channel")
                quote = (item.get("quote", "") or "").strip()
                lines.append(f"[{idx}] source={source}, chunk={chunk_id}, channel={channel}")
                lines.append(quote)
        return "\n".join(lines).strip()

    def _render_assistant_meta(self, message: dict) -> None:
        confidence = message.get("confidence")
        citations = message.get("citations") or []
        evidence = message.get("evidence") or []
        level, score_text = self._format_confidence(confidence)
        if score_text != "未知":
            st.caption(f"置信度: {level} ({score_text})")
        if citations:
            with st.expander("查看引用来源", expanded=False):
                for idx, item in enumerate(citations, start=1):
                    source = item.get("source", "unknown_source")
                    filename = item.get("filename", "unknown_file")
                    chunk_id = item.get("chunk_id")
                    page = item.get("page")
                    channel = item.get("channel")
                    st.markdown(
                        f"{idx}. `{filename}` | source=`{source}` | chunk={chunk_id} | page={page} | channel=`{channel}`"
                    )
        if evidence:
            with st.expander("查看证据片段", expanded=False):
                for idx, item in enumerate(evidence, start=1):
                    source = item.get("source", "unknown_source")
                    chunk_id = item.get("chunk_id")
                    channel = item.get("channel")
                    quote = item.get("quote", "")
                    st.markdown(f"**{idx}. source={source}, chunk={chunk_id}, channel={channel}**")
                    st.write(quote)
        if citations or evidence:
            citation_text = self._build_citation_text(citations, evidence)
            with st.expander("复制引用文本", expanded=False):
                st.code(citation_text, language="text")
                st.caption("可点击代码块右上角复制按钮，用于论文笔记或报告。")

    @staticmethod
    def _init_session_state() -> None:
        if "messages" not in st.session_state:
            st.session_state.messages = []
        if "session_id" not in st.session_state:
            st.session_state.session_id = str(uuid.uuid4())

    @staticmethod
    def _render_sidebar() -> tuple[str, list[str], str]:
        with st.sidebar:
            st.title("控制面板")
            st.markdown("---")
            if st.button("🗑️ 清空对话历史"):
                st.session_state.messages = []
                st.rerun()
            st.markdown("---")
            st.markdown("**Session ID:**")
            st.code(st.session_state.session_id[:8])
            st.markdown("---")
            st.markdown("**检索过滤**")
            filenames_input = st.text_input("文件名过滤(逗号分隔)", value="")
            section_types = st.multiselect("章节类型过滤", ["title", "paragraph", "narrativetext", "table", "header"])
            route_hint = st.selectbox("查询路由提示", ["auto", "simple", "medium", "complex"])
        return filenames_input, section_types, route_hint

    def _request_answer(self, prompt: str, filenames_input: str, section_types: list[str], route_hint: str) -> dict:
        payload = {
            "session_id": st.session_state.session_id,
            "query": prompt,
            "filters": {
                "filenames": [v.strip() for v in filenames_input.split(",") if v.strip()],
                "section_types": section_types,
            },
            "route_hint": None if route_hint == "auto" else route_hint,
        }
        response = requests.post(self.api_url, json=payload, timeout=120)
        response.raise_for_status()
        return response.json()

    def run(self) -> None:
        self._init_session_state()
        filenames_input, section_types, route_hint = self._render_sidebar()

        st.title(f"{PAGE_ICON} {PAGE_TITLE}")
        st.markdown("ask me anything about your documents...")

        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message.get("content", ""))
                if message["role"] == "assistant":
                    self._render_assistant_meta(message)

        if prompt := st.chat_input("请输入您的问题..."):
            with st.chat_message("user"):
                st.markdown(prompt)
            st.session_state.messages.append({"role": "user", "content": prompt})

            with st.chat_message("assistant"):
                message_placeholder = st.empty()
                message_placeholder.markdown("Thinking...")
                try:
                    data = self._request_answer(prompt, filenames_input, section_types, route_hint)
                    answer = data.get("answer", "No valid answer received.")
                    citations = data.get("citations", [])
                    evidence = data.get("evidence", [])
                    confidence = data.get("confidence")
                    message_placeholder.markdown(answer)
                    assistant_msg = {
                        "role": "assistant",
                        "content": answer,
                        "citations": citations,
                        "evidence": evidence,
                        "confidence": confidence,
                    }
                    st.session_state.messages.append(assistant_msg)
                    self._render_assistant_meta(assistant_msg)
                except requests.exceptions.ConnectionError:
                    message_placeholder.error("❌ 无法连接到服务器。请确认后端服务已启动。")
                except requests.exceptions.Timeout:
                    message_placeholder.error("❌ 请求超时，请稍后重试或缩小问题范围。")
                except requests.exceptions.HTTPError as e:
                    status = getattr(e.response, "status_code", "unknown")
                    text = getattr(e.response, "text", str(e))
                    message_placeholder.error(f"Error {status}: {text}")
                except Exception as e:
                    message_placeholder.error(f"❌ 发生错误: {str(e)}")


def main() -> None:
    StreamlitRagApp().run()


main()

