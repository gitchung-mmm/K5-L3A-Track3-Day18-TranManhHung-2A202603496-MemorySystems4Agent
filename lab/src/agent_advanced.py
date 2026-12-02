from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    PROFILE_FIELDS,
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates,
)
from model_provider import build_chat_model, input_tokens_from_usage, message_text, turn_messages
from vi_text import normalize_text


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B / Advanced Agent with 3 memory layers:

    1. Within-session short-term memory
    2. Persistent per-user `User.md` profile on disk
    3. Compact memory (rolling summary + recent messages) for long threads
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self._thread_scopes: dict[str, list[str]] = {}
        self._last_scoped_for_thread: dict[str, str] = {}

        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    def _scoped_thread_id(self, user_id: str, thread_id: str) -> str:
        scoped = f"{normalize_text(user_id)}::{thread_id}"
        scopes = self._thread_scopes.setdefault(thread_id, [])
        if scoped not in scopes:
            scopes.append(scoped)
        self._last_scoped_for_thread[thread_id] = scoped
        return scoped

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        if self.langchain_agent is not None:
            return self._reply_live(user_id, thread_id, message)
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        scopes = self._thread_scopes.get(thread_id, [])
        if not scopes:
            return self.compact_memory.compaction_count(thread_id)
        return sum(self.compact_memory.compaction_count(s) for s in scopes)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        scoped_tid = self._scoped_thread_id(user_id, thread_id)

        # 1. Extract stable facts filtered by confidence threshold (Bonus B1).
        updates = extract_profile_updates(
            message,
            min_confidence=self.config.confidence_threshold,
        )
        # 2. Persist stable facts to `User.md`.
        if updates:
            self.profile_store.upsert_facts(user_id, updates)

        # 3. Append user message into compact memory.
        self.compact_memory.append(scoped_tid, "user", message)

        # 4. Estimate prompt context tokens (User.md + compact summary + recent messages).
        turn_prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        self.thread_prompt_tokens[thread_id] = (
            self.thread_prompt_tokens.get(thread_id, 0) + turn_prompt_tokens
        )

        # 5. Generate deterministic answer using persisted profile + thread context.
        answer = self._offline_response(user_id, thread_id, message)

        # 6. Append assistant response and update conversation token counter.
        self.compact_memory.append(scoped_tid, "assistant", answer)
        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0)
            + estimate_tokens(message)
            + estimate_tokens(answer)
        )

        return {
            "response": answer,
            "prompt_tokens": turn_prompt_tokens,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        scoped_tid = f"{normalize_text(user_id)}::{thread_id}"
        profile_text = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(scoped_tid)
        summary = str(ctx.get("summary", ""))
        messages = ctx.get("messages", [])

        total = estimate_tokens(profile_text) + estimate_tokens(summary)
        for msg in messages:  # type: ignore[union-attr]
            total += estimate_tokens(msg.get("content", ""))
        return total

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        # Always read persistent facts from disk so restarted instances recall properly.
        facts = self.profile_store.read_facts(user_id)

        lower = normalize_text(message).casefold()
        is_question = lower.endswith("?") or any(
            cue in lower
            for cue in (
                "tên gì",
                "tên mình",
                "là gì",
                "ở đâu",
                "nghề gì",
                "nhắc lại",
                "tóm tắt",
                "bạn biết",
                "bạn có biết",
                "còn ở",
                "nuôi con gì",
                "như thế nào",
                "đâu mới là",
                "mô tả ngắn gọn",
            )
        )

        if not is_question:
            return "Đã cập nhật và ghi nhớ thông tin ổn định của bạn."

        requested: list[str] = []
        if any(k in lower for k in ("tên", "là ai", "tóm tắt")):
            requested.append("name")
        if any(k in lower for k in ("ở đâu", "nơi ở", "còn ở", "đang ở", "đang sống", "nơi mình", "sống ở")):
            requested.append("location")
        if any(k in lower for k in ("nghề", "công việc")):
            requested.append("profession")
        if any(k in lower for k in ("style", "kiểu trả lời", "phong cách", "trả lời như thế nào")):
            requested.append("response_style")
        if any(k in lower for k in ("quan tâm", "kỹ thuật", "lĩnh vực", "là ai")):
            requested.append("interests")
        if any(k in lower for k in ("đồ uống", "uống")):
            requested.append("favorite_drink")
        if any(k in lower for k in ("món ăn", "ăn")):
            requested.append("favorite_food")
        if any(k in lower for k in ("nuôi", "thú cưng", "corgi", "con gì")):
            requested.append("pet")

        if not requested:
            requested = list(facts.keys())

        ordered_req: list[str] = []
        for key in requested:
            if key not in ordered_req:
                ordered_req.append(key)

        parts: list[str] = []
        for key in ordered_req:
            if key in facts and facts[key]:
                label = PROFILE_FIELDS.get(key, key)
                parts.append(f"{label}: {facts[key]}")

        if not parts:
            return "Hiện mình chưa có thông tin này trong hồ sơ của bạn."

        style_val = facts.get("response_style", "").casefold()
        if "bullet" in style_val and len(parts) >= 2:
            bullets = [f"- {item}" for item in parts[:3]]
            if len(parts) > 3:
                bullets[-1] = bullets[-1] + "; " + "; ".join(parts[3:])
            return "\n".join(bullets)

        return "; ".join(parts) + "."

    def _reply_live(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        scoped_tid = self._scoped_thread_id(user_id, thread_id)
        updates = extract_profile_updates(
            message,
            min_confidence=self.config.confidence_threshold,
        )
        if updates:
            self.profile_store.upsert_facts(user_id, updates)

        self.compact_memory.append(scoped_tid, "user", message)
        profile_text = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(scoped_tid)
        summary = str(ctx.get("summary", ""))

        system_context = (
            f"Hồ sơ người dùng ({user_id}):\n{profile_text or '(trống)'}\n\n"
            f"Tóm tắt hội thoại trước đó:\n{summary or '(không có)'}"
        )
        result = self.langchain_agent.invoke(
            {
                "messages": [
                    {"role": "system", "content": system_context},
                    {"role": "user", "content": message},
                ]
            },
            config={"configurable": {"thread_id": scoped_tid}},
        )
        all_msgs = result.get("messages", [])
        recent = turn_messages(all_msgs)
        reply_text = message_text(recent[-1]) if recent else ""

        provider_prompt_tokens = input_tokens_from_usage(recent)
        turn_prompt_tokens = (
            provider_prompt_tokens
            if provider_prompt_tokens is not None
            else self._estimate_prompt_context_tokens(user_id, thread_id)
        )
        self.thread_prompt_tokens[thread_id] = (
            self.thread_prompt_tokens.get(thread_id, 0) + turn_prompt_tokens
        )
        self.compact_memory.append(scoped_tid, "assistant", reply_text)
        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0)
            + estimate_tokens(message)
            + estimate_tokens(reply_text)
        )

        return {
            "response": reply_text,
            "prompt_tokens": turn_prompt_tokens,
            "mode": "live",
        }

    def _maybe_build_langchain_agent(self):
        """Optional live mode using LangChain + InMemorySaver + profile tools."""

        try:
            from langchain.agents import create_agent
            from langchain_core.tools import tool
            from langgraph.checkpoint.memory import InMemorySaver
        except ImportError:
            return None

        store = self.profile_store

        @tool
        def read_user_profile(user_id: str) -> str:
            """Đọc hồ sơ User.md bền vững của người dùng."""
            return store.read_text(user_id) or "(chưa có hồ sơ)"

        @tool
        def update_user_profile(user_id: str, search_text: str, replacement: str) -> str:
            """Cập nhật một thông tin trong User.md."""
            changed = store.edit_text(user_id, search_text, replacement)
            return "updated" if changed else "not_found"

        model = build_chat_model(self.config.model)
        return create_agent(
            model=model,
            tools=[read_user_profile, update_user_profile],
            checkpointer=InMemorySaver(),
            system_prompt=(
                "Bạn là trợ lý AI có bộ nhớ bền vững User.md và compact memory. "
                "Trả lời ngắn gọn bằng tiếng Việt dựa trên hồ sơ mới nhất của người dùng."
            ),
        )
