from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import re

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

_UNSAFE_USER_RE = re.compile(r"[/\\:\x00]")
_SAFE_SLUG_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_FACT_LINE_RE = re.compile(r"^- \*\*[^*]+\*\*\s*\(`([a-z_]+)`\):\s*(.+)$")

_QUESTION_CUES = (
    "phải không",
    "có phải",
    "là gì",
    "ở đâu",
    "tên gì",
    "nghề gì",
    "nhắc lại",
    "bạn có biết",
    "bạn biết",
    "bạn thử nhớ lại xem",
    "còn ở",
    "nuôi con gì",
    "như thế nào",
    "đâu mới là",
)

_HEDGE_CUES = (
    "có thể mình sẽ",
    "có thể sẽ",
    "chắc là",
    "hình như",
    "nghe nói",
    "đang cân nhắc",
    "có lẽ",
    "chưa chắc",
    "tạm thời chưa chắc",
)

_LOCATION_NOISE_CUES = (
    "chỉ là nơi",
    "đi họp",
    "bay ra họp",
    "công tác",
    "không phải nơi ở",
    "không sống ở",
    "không còn ở",
    "ví dụ cũ",
    "đừng lấy nó làm nơi ở",
    "đi biển",
)

_LOCATION_POSITIVE_CUES = (
    "đang sống ở",
    "sống ở",
    "đang ở",
    "hiện ở",
    "hiện đang ở",
    "chuyển sang sống ở",
    "chuyển sang ở",
    "chuyển sang",
    "chuyển về",
    "nơi ở hiện tại là",
    "nơi ở đã cập nhật",
    "đang làm việc ở",
    "vẫn ở",
    "mình ở",
)

_PROFESSION_JOKE_OR_OLD_CUES = (
    "chỉ là câu đùa",
    "đùa với đồng nghiệp",
    "câu đùa",
    "không còn làm",
    "không còn là",
    "đừng nói",
    "thông tin cũ",
)


def estimate_tokens(text: str) -> int:
    """Shared deterministic token estimator (~4 chars/token, 0 for empty/whitespace)."""

    cleaned = normalize_text(text)
    if not cleaned:
        return 0
    return max(1, (len(cleaned) + 3) // 4)


@dataclass
class UserProfileStore:
    """Persistent storage for per-user `User.md` profiles."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        raw = normalize_text(user_id)
        if not raw or raw in {".", ".."} or ".." in raw or _UNSAFE_USER_RE.search(raw):
            raise ValueError(f"Unsafe user_id: {user_id!r}")

        if _SAFE_SLUG_RE.match(raw):
            slug = raw
        else:
            prefix = re.sub(r"[^A-Za-z0-9_-]+", "_", raw).strip("_") or "user"
            digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10]
            slug = f"{prefix}_{digest}"

        root_resolved = self.root_dir.resolve()
        candidate = (self.root_dir / slug / "User.md")
        if not candidate.resolve().is_relative_to(root_resolved):
            raise ValueError(f"Path escapes profile root: {user_id!r}")
        return candidate

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        current = self.read_text(user_id)
        if search_text not in current:
            return False
        updated = current.replace(search_text, replacement, 1)
        self.write_text(user_id, updated)
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        if not path.exists():
            return 0
        return path.stat().st_size

    def read_facts(self, user_id: str) -> dict[str, str]:
        """Parse structured key-value facts from `User.md`."""

        content = self.read_text(user_id)
        facts: dict[str, str] = {}
        for line in content.splitlines():
            match = _FACT_LINE_RE.match(line.strip())
            if match:
                facts[match.group(1)] = normalize_text(match.group(2))
        return facts

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> Path:
        """Merge structured updates into `User.md` while keeping a compact format."""

        if not updates:
            return self.path_for(user_id)

        facts = self.read_facts(user_id)
        for key, value in updates.items():
            cleaned_val = normalize_text(value)
            if not cleaned_val:
                continue
            if key == "interests" and key in facts:
                facts[key] = _merge_comma_items(facts[key], cleaned_val)
            elif key == "response_style" and key in facts:
                facts[key] = _merge_style(facts[key], cleaned_val)
            else:
                facts[key] = cleaned_val

        lines = [f"# User Profile: {normalize_text(user_id)}", ""]
        ordered_keys = list(PROFILE_FIELDS.keys()) + [
            k for k in facts.keys() if k not in PROFILE_FIELDS
        ]
        for key in ordered_keys:
            if key in facts and facts[key]:
                label = PROFILE_FIELDS.get(key, key)
                lines.append(f"- **{label}** (`{key}`): {facts[key]}")
        lines.append("")
        return self.write_text(user_id, "\n".join(lines))


def _merge_comma_items(existing: str, incoming: str) -> str:
    parts = [p.strip() for p in re.split(r"[,;]+|\bvà\b", f"{existing}, {incoming}") if p.strip()]
    seen: set[str] = set()
    merged: list[str] = []
    for item in parts:
        key = item.casefold()
        if key not in seen:
            seen.add(key)
            merged.append(item)
    return ", ".join(merged[:8])


def _merge_style(existing: str, incoming: str) -> str:
    existing_cf = existing.casefold()
    incoming_cf = incoming.casefold()
    if incoming_cf in existing_cf:
        return existing
    if existing_cf in incoming_cf:
        return incoming
    pieces = [p.strip() for p in re.split(r"[,;]+", f"{existing}, {incoming}") if p.strip()]
    seen: set[str] = set()
    merged: list[str] = []
    for piece in pieces:
        key = piece.casefold()
        if key not in seen:
            seen.add(key)
            merged.append(piece)
    return ", ".join(merged[:5])


def _is_question_sentence(sentence: str) -> bool:
    s = normalize_text(sentence)
    if not s:
        return True
    if s.endswith("?"):
        return True
    lower = s.casefold()
    if any(lower.startswith(prefix) for prefix in ("bạn có biết", "bạn biết", "mình tên gì", "hiện tại mình", "nhắc lại giúp", "đồ uống và món ăn")):
        if not any(cue in lower for cue in ("mình tên là", "tên mình là", "mình đang ở", "mình làm")):
            return True
    if "bạn có thể nhắc lại" in lower or "bạn thử nhớ lại xem" in lower:
        return True
    return False


def _sentence_confidence(sentence: str, is_correction: bool = False) -> float:
    lower = sentence.casefold()
    if any(cue in lower for cue in _HEDGE_CUES):
        return 0.45
    if is_correction:
        return 0.95
    return 0.9


def _clean_captured_value(raw: str) -> str:
    val = normalize_text(raw)
    val = re.sub(r"[.!?;:]+$", "", val).strip()
    val = re.sub(
        r"\s+(?:nhé|nha|ạ|như cũ|không đổi|cho chắc|chứ không còn.*|nữa.*|nhưng.*|vì.*|để.*|khi.*|trong giai đoạn này.*|dù trước đó.*)$",
        "",
        val,
        flags=re.IGNORECASE,
    ).strip()
    return val.strip(" ,.;:-")


def _extract_name(sentence: str) -> str | None:
    lower = sentence.casefold()
    if any(pet_word in lower for pet_word in ("corgi", "thú cưng", "nuôi một", "con chó", "con mèo")):
        if "tên mình" not in lower and "mình tên" not in lower:
            return None

    patterns = (
        r"(?:mình tên là|tên mình là|tên của mình là)\s+([^,.!?;]+)",
        r"(?:nhắc lại lần cuối cho chắc:\s*tên|thứ nhất,\s*tên mình là)\s+([^,.!?;]+)",
        r"(?:^|[:;]\s*)tên\s+([A-ZÀ-ỸĐ][^\d,.!?;]{1,35})",
    )
    for pattern in patterns:
        match = re.search(pattern, sentence, flags=re.IGNORECASE)
        if not match:
            continue
        candidate = match.group(1)
        candidate = re.split(r"\s+(?:và|hiện|đang|ở|là|nghề|nơi ở)\b", candidate, maxsplit=1, flags=re.IGNORECASE)[0]
        candidate = _clean_captured_value(candidate)
        if candidate and len(candidate) <= 40 and not any(q in candidate.casefold() for q in ("gì", "ai", "nào")):
            return candidate
    return None


def _extract_location(sentence: str) -> tuple[str | None, bool]:
    """Return (location, is_correction) while rejecting meetings/examples/negated locations."""

    locations = find_known_locations(sentence)
    if not locations:
        return None, False

    lower = sentence.casefold()
    is_correction = any(
        cue in lower
        for cue in ("không còn ở", "chuyển sang", "chuyển về", "đính chính", "cập nhật từ", "dù trước đó", "nhưng thực ra")
    )

    if len(locations) == 1:
        loc_name, pos = locations[0]
        # Reject pure noise/meeting/example sentences
        if any(cue in lower for cue in _LOCATION_NOISE_CUES):
            return None, False
        if not any(cue in lower for cue in _LOCATION_POSITIVE_CUES):
            return None, False
        return loc_name, is_correction

    # Multiple locations in one sentence (typically a correction: old -> new)
    best_loc: str | None = None
    best_score = -10
    for loc_name, pos in locations:
        window_before = lower[max(0, pos - 40) : pos]
        window_after = lower[pos : min(len(lower), pos + 35)]
        score = 0
        if any(neg in window_before for neg in ("không còn ở", "không sống ở", "từ ", "trước đó có nhắc", "lúc đầu mình nói", "nhắc lại ")):
            score -= 5
        if any(neg in window_after for neg in ("chỉ là nơi", "không phải nơi ở", "ví dụ cũ", "như ví dụ")):
            score -= 5
        if any(pos_cue in window_before for pos_cue in ("chuyển sang", "sang sống ở", "sang ", "giờ mình đang ở", "giờ mình ở", "đang ở", "đang sống ở", "đang làm việc ở", "hiện ở", "nơi ở hiện tại là")):
            score += 5
        if score > best_score:
            best_score = score
            best_loc = loc_name

    if best_loc and best_score > 0:
        return best_loc, is_correction
    return None, False


def _extract_profession(sentence: str) -> tuple[str | None, bool]:
    lower = sentence.casefold()
    is_correction = any(
        cue in lower for cue in ("không còn làm", "không còn là", "chuyển sang", "đính chính", "chứ không còn", "nghề nghiệp hiện tại vẫn là")
    )

    # Split into clauses so a joke/negation clause doesn't mask a real assertion in the next clause
    clauses = [c.strip() for c in re.split(r"[,;]+", sentence) if c.strip()]
    best: str | None = None

    patterns = (
        r"(?:nghề nghiệp hiện tại(?:\s+vẫn)?\s+là|nghề của mình(?:\s+vẫn)?\s+là|nghề nghiệp(?:\s+thì)?\s+vẫn\s+là)\s+([^,.!?;]+)",
        r"(?:chuyển sang(?:\s+làm)?)\s+([^,.!?;]+)",
        r"(?:đang làm|mình làm|và làm|làm nghề)\s+([^,.!?;]+)",
        r"\bnghề\s+(?!nghiệp\b|cũ\b|mới\b|hiện\b|của\b)([A-Za-zÀ-ỹĐ0-9\s/-]{3,40})",
    )

    for clause in clauses:
        cl_lower = clause.casefold()
        if any(bad in cl_lower for bad in _PROFESSION_JOKE_OR_OLD_CUES):
            # If the same clause contains "chứ không còn", strip the negated suffix before matching
            if "chứ không còn" in cl_lower:
                clause = re.split(r"chứ không còn", clause, maxsplit=1, flags=re.IGNORECASE)[0].strip()
                cl_lower = clause.casefold()
            else:
                continue

        for pattern in patterns:
            match = re.search(pattern, clause, flags=re.IGNORECASE)
            if not match:
                continue
            cand = match.group(1)
            cand = re.split(r"\s+(?:cho|ở|tại|từ xa|với|nên|và|chứ)\b", cand, maxsplit=1, flags=re.IGNORECASE)[0]
            cand = _clean_captured_value(cand)
            cand_cf = cand.casefold()
            if not cand or len(cand) > 45:
                continue
            if cand_cf.startswith(("việc", "sạch", "bài", "gì", "sống", "thêm", "lại", "benchmark", "test", "nghiệp")):
                continue
            # Ignore if candidate is actually a location
            if any(loc.casefold() == cand_cf for loc, _ in find_known_locations(cand)):
                continue
            best = cand
            break

    return best, is_correction


def _extract_response_style(sentence: str) -> str | None:
    lower = sentence.casefold()
    style_anchors = ("style trả lời", "trả lời", "giải thích", "câu trả lời", "trình bày")
    if not any(a in lower for a in style_anchors):
        return None

    traits: list[str] = []
    if "3 bullet" in lower:
        traits.append("3 bullet ngắn gọn")
    elif "bullet" in lower:
        traits.append("bullet ngắn gọn")
    if "ngắn gọn" in lower or ("ngắn" in lower and "lan man" in lower) or "giữ câu trả lời gọn" in lower:
        if not any("ngắn gọn" in t for t in traits):
            traits.append("ngắn gọn")
    if "rõ ý" in lower:
        traits.append("rõ ý")
    if "có cấu trúc" in lower:
        traits.append("có cấu trúc")
    if "ví dụ thực chiến" in lower:
        traits.append("có ví dụ thực chiến")
    elif "ví dụ thực tế" in lower:
        traits.append("có ví dụ thực tế")
    if "trade-off" in lower:
        traits.append("nhấn mạnh trade-off")

    if not traits:
        return None
    return ", ".join(traits)


def _extract_interests(sentence: str) -> str | None:
    lower = sentence.casefold()
    found: list[str] = []
    tech_terms = (
        ("Python", r"\bpython\b"),
        ("AI ứng dụng", r"\bai ứng dụng\b"),
        ("AI agent", r"\bai agent\b"),
        ("AI", r"\bai\b"),
        ("MLOps", r"\bmlops\b"),
        ("RAG", r"\brag\b"),
        ("benchmark memory", r"\bbenchmark memory\b"),
        ("evaluation", r"\bevaluation\b"),
    )
    if any(cue in lower for cue in ("mình thích", "quan tâm", "đang học thêm", "dài hạn:", "vẫn thích")):
        for label, pattern in tech_terms:
            if re.search(pattern, sentence, flags=re.IGNORECASE):
                if label == "AI" and any(x in found for x in ("AI ứng dụng", "AI agent")):
                    continue
                found.append(label)
    if found:
        return ", ".join(found)
    return None


def _extract_favorite_drink(sentence: str) -> str | None:
    patterns = (
        r"đồ uống yêu thích(?:\s+của mình)?\s*(?:là|:)\s+([^,.!?;]+)",
        r"(?:vẫn uống|thích uống)\s+([^,.!?;]+)",
    )
    for pattern in patterns:
        match = re.search(pattern, sentence, flags=re.IGNORECASE)
        if match:
            val = _clean_captured_value(match.group(1))
            if val and not any(q in val.casefold() for q in ("gì", "nào")):
                return val
    return None


def _extract_favorite_food(sentence: str) -> str | None:
    patterns = (
        r"món ăn yêu thích(?:\s+của mình)?\s*(?:là|:)\s+([^,.!?;]+)",
        r"ăn\s+([^,.!?;]+?)\s+và thấy đúng là món ruột",
    )
    for pattern in patterns:
        match = re.search(pattern, sentence, flags=re.IGNORECASE)
        if match:
            val = _clean_captured_value(match.group(1))
            if val and not any(q in val.casefold() for q in ("gì", "nào")):
                return val
    return None


def _extract_pet(sentence: str) -> str | None:
    match = re.search(r"nuôi(?:\s+một)?(?:\s+bé|\s+con)?\s+([^,.!?;]+)", sentence, flags=re.IGNORECASE)
    if match:
        val = _clean_captured_value(match.group(1))
        if val and not any(q in val.casefold() for q in ("gì", "nào")):
            return val
    return None


def extract_profile_updates_with_confidence(message: str) -> dict[str, tuple[str, float]]:
    """Extract stable profile facts together with heuristic confidence scores in [0, 1].

    Bonus B1 uses these scores against `LabConfig.confidence_threshold`.
    """

    updates: dict[str, tuple[str, float]] = {}
    for sentence in split_sentences(message):
        if _is_question_sentence(sentence):
            continue

        base_conf = _sentence_confidence(sentence, is_correction=False)

        name = _extract_name(sentence)
        if name:
            updates["name"] = (name, max(base_conf, 0.9))

        location, loc_corr = _extract_location(sentence)
        if location:
            updates["location"] = (location, _sentence_confidence(sentence, is_correction=loc_corr))

        profession, prof_corr = _extract_profession(sentence)
        if profession:
            updates["profession"] = (profession, _sentence_confidence(sentence, is_correction=prof_corr))

        style = _extract_response_style(sentence)
        if style:
            updates["response_style"] = (style, base_conf)

        interests = _extract_interests(sentence)
        if interests:
            updates["interests"] = (interests, base_conf)

        drink = _extract_favorite_drink(sentence)
        if drink:
            updates["favorite_drink"] = (drink, base_conf)

        food = _extract_favorite_food(sentence)
        if food:
            updates["favorite_food"] = (food, base_conf)

        pet = _extract_pet(sentence)
        if pet:
            updates["pet"] = (pet, base_conf)

    return updates


def extract_profile_updates(message: str, min_confidence: float = 0.0) -> dict[str, str]:
    """Extract stable profile facts from raw user text.

    When `min_confidence > 0`, facts below the threshold are filtered out (Bonus B1).
    """

    scored = extract_profile_updates_with_confidence(message)
    return {
        key: value
        for key, (value, confidence) in scored.items()
        if confidence >= min_confidence
    }


def apply_memory_decay(
    facts_meta: dict[str, dict[str, object]],
    current_turn: int,
    max_age_turns: int = 20,
    min_mentions_to_pin: int = 2,
) -> tuple[dict[str, dict[str, object]], list[str]]:
    """Bonus B2: deterministic controlled memory decay.

    Removes facts whose age (`current_turn - last_seen_turn`) exceeds `max_age_turns`
    unless they were reinforced at least `min_mentions_to_pin` times.
    Returns `(remaining_meta, decayed_keys)`.
    """

    kept: dict[str, dict[str, object]] = {}
    decayed: list[str] = []
    for key, meta in facts_meta.items():
        last_seen = int(meta.get("last_seen_turn", 0))
        mentions = int(meta.get("mentions", 1))
        age = current_turn - last_seen
        if age > max_age_turns and mentions < min_mentions_to_pin:
            decayed.append(key)
        else:
            kept[key] = meta
    return kept, decayed


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a compact, bounded summary of older messages while preserving stable facts."""

    if not messages:
        return ""

    pinned_facts: dict[str, str] = {}
    snippets: list[str] = []
    seen_snippets: set[str] = set()

    for msg in messages:
        role = msg.get("role", "user")
        content = normalize_text(msg.get("content", ""))
        if not content:
            continue

        if role == "user":
            extracted = extract_profile_updates(content)
            pinned_facts.update(extracted)

        first_sentence = split_sentences(content)[0] if split_sentences(content) else content
        short = first_sentence[:90].rstrip()
        if len(first_sentence) > 90:
            short += "..."
        line = f"- {role}: {short}"
        key = line.casefold()
        if key not in seen_snippets:
            seen_snippets.add(key)
            snippets.append(line)

    lines: list[str] = []
    if pinned_facts:
        fact_parts = [f"{PROFILE_FIELDS.get(k, k)}: {v}" for k, v in pinned_facts.items()]
        lines.append("Facts: " + "; ".join(fact_parts))

    if snippets:
        lines.extend(snippets[-max_items:])

    return "\n".join(lines)


@dataclass
class CompactMemoryManager:
    """Compact memory manager for long threads.

    Keeps `keep_messages` recent messages in full and folds older messages into a
    bounded summary whenever total context tokens exceed `threshold_tokens`.
    """

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _ensure_thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
                "_pinned_facts": {},
                "_summary_items": [],
            }
        return self.state[thread_id]

    def _context_tokens(self, entry: dict[str, object]) -> int:
        summary = str(entry["summary"])
        messages = entry["messages"]
        total = estimate_tokens(summary)
        for msg in messages:  # type: ignore[union-attr]
            total += estimate_tokens(msg.get("content", ""))
        return total

    def append(self, thread_id: str, role: str, content: str) -> None:
        entry = self._ensure_thread(thread_id)
        messages: list[dict[str, str]] = entry["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})

        if self._context_tokens(entry) > self.threshold_tokens and len(messages) > max(0, self.keep_messages):
            if self.keep_messages > 0:
                older = messages[: -self.keep_messages]
                recent = messages[-self.keep_messages :]
            else:
                older = list(messages)
                recent = []

            if older:
                pinned: dict[str, str] = entry["_pinned_facts"]  # type: ignore[assignment]
                rolling: list[str] = entry["_summary_items"]  # type: ignore[assignment]

                for msg in older:
                    if msg.get("role") == "user":
                        pinned.update(extract_profile_updates(msg.get("content", "")))

                new_block = summarize_messages(older, max_items=4)
                for line in new_block.splitlines():
                    if line.startswith("Facts: "):
                        continue
                    if line and line not in rolling:
                        rolling.append(line)

                # Keep rolling narrative bounded so summary stays compact over repeated compactions
                rolling[:] = rolling[-4:]

                summary_lines: list[str] = []
                if pinned:
                    fact_parts = [f"{PROFILE_FIELDS.get(k, k)}: {v}" for k, v in pinned.items()]
                    summary_lines.append("Facts: " + "; ".join(fact_parts))
                summary_lines.extend(rolling)

                entry["summary"] = "\n".join(summary_lines)
                entry["messages"] = recent
                entry["compactions"] = int(entry["compactions"]) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        entry = self.state.get(thread_id)
        if not entry:
            return {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": list(entry["messages"]),  # type: ignore[arg-type]
            "summary": str(entry["summary"]),
            "compactions": int(entry["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        entry = self.state.get(thread_id)
        if not entry:
            return 0
        return int(entry["compactions"])
