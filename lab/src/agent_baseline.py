from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import PROFILE_FIELDS, estimate_tokens, extract_profile_updates
from model_provider import build_chat_model, input_tokens_from_usage, message_text, turn_messages
from vi_text import normalize_text


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


def _answer_from_facts(facts: dict[str, str], message: str, has_persistent: bool = False) -> str:
    """Shared deterministic question-answering helper over a fact dictionary."""

    lower = normalize_text(message).casefold()
    asked_keys: list[str] = []

    if any(k in lower for k in ("tên gì", "tên mình", "tên của mình", "là ai", "nhắc ngắn gọn tên", "tên,", "tên và")):
        asked_keys.append("name")
    if any(k in lower for k in ("ở đâu", "nơi ở", "còn ở", "đang ở", "sống ở", "đang sống", "nơi mình")):
        asked_keys.append("location")
    if any(k in lower for k in ("nghề gì", "nghề nghiệp", "nghề hiện tại", "làm nghề", "nghề cũ và nghề mới")):
        asked_keys.append("profession")
    if any(k in lower for k in ("style trả lời", "kiểu trả lời", "trả lời mình thích", "trả lời như thế nào")):
        asked_keys.append("response_style")
    if any(k in lower for k in ("mối quan tâm", "quan tâm chính", "kỹ thuật chính")):
        asked_keys.append("interests")
    if any(k in lower for k in ("đồ uống", "uống yêu thích")):
        asked_keys.append("favorite_drink")
    if any(k in lower for k in ("món ăn", "ăn yêu thích")):
        asked_keys.append("favorite_food")
    if any(k in lower for k in ("nuôi con gì", "thú cưng", "nuôi gì")):
        asked_keys.append("pet")

    if "tóm tắt ngắn về mình" in lower or "mô tả ngắn gọn mình là ai" in lower:
        for key in ("name", "profession", "location", "interests"):
            if key not in asked_keys and key in facts:
                asked_keys.append(key)

    if asked_keys:
        found_parts: list[str] = []
        for key in asked_keys:
            if key in facts and facts[key]:
                label = PROFILE_FIELDS.get(key, key)
                found_parts.append(f"- {label}: {facts[key]}")
        if found_parts:
            if has_persistent and "3 bullet" in facts.get("response_style", "").casefold():
                return "\n".join(found_parts)
            return "Theo thông tin mình nhớ:\n" + "\n".join(found_parts)
        return "Mình chưa có thông tin đó trong ngữ cảnh hiện tại."

    if "?" in message:
        if facts:
            summary = "; ".join(f"{PROFILE_FIELDS.get(k, k)}: {v}" for k, v in facts.items())
            return f"Mình đang ghi nhận: {summary}."
        return "Mình chưa có đủ thông tin trong phiên hiện tại để trả lời chính xác."

    return "Mình đã ghi nhận nội dung bạn chia sẻ trong phiên này."


class BaselineAgent:
    """Agent A (CP2): within-session memory only, no persistent `User.md`, no compaction."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}

        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route between live mode (Bonus B3) and deterministic offline mode."""

        if self.langchain_agent is not None:
            return self._reply_live(thread_id, message)
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session else 0

    def compaction_count(self, thread_id: str) -> int:
        return 0

    def memory_file_size(self, user_id: str) -> int:
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        # Baseline carries the full thread history into every turn without compaction.
        prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)

        # Extract facts ONLY from messages in this thread (never across threads).
        thread_facts: dict[str, str] = {}
        for m in session.messages:
            if m["role"] == "user":
                thread_facts.update(extract_profile_updates(m["content"]))

        response_text = _answer_from_facts(thread_facts, message, has_persistent=False)
        session.messages.append({"role": "assistant", "content": response_text})

        session.token_usage += estimate_tokens(message) + estimate_tokens(response_text)
        session.prompt_tokens_processed += prompt_tokens

        return {
            "response": response_text,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _reply_live(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        result = self.langchain_agent.invoke(
            {"messages": [{"role": "user", "content": message}]},
            config={"configurable": {"thread_id": thread_id}},
        )
        all_msgs = result.get("messages", [])
        new_msgs = turn_messages(all_msgs)
        response_text = message_text(new_msgs[-1]) if new_msgs else ""
        usage_prompt = input_tokens_from_usage(new_msgs)
        prompt_tokens = (
            usage_prompt
            if usage_prompt is not None
            else sum(estimate_tokens(m["content"]) for m in session.messages)
        )

        session.messages.append({"role": "assistant", "content": response_text})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response_text)
        session.prompt_tokens_processed += prompt_tokens

        return {
            "response": response_text,
            "prompt_tokens": prompt_tokens,
            "mode": "live",
        }

    def _maybe_build_langchain_agent(self):
        """Bonus B3: build a LangChain live baseline agent with InMemorySaver."""

        from langchain.agents import create_agent
        from langgraph.checkpoint.memory import InMemorySaver

        model = build_chat_model(self.config.model)
        return create_agent(
            model=model,
            tools=[],
            system_prompt="Bạn là trợ lý AI hữu ích. Chỉ sử dụng ngữ cảnh trong cuộc trò chuyện hiện tại.",
            checkpointer=InMemorySaver(),
        )
