from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unicodedata

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import (
    UserProfileStore,
    apply_memory_decay,
    extract_profile_updates_with_confidence,
)


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path, **overrides):
    """Build an isolated LabConfig pointing `state_dir` into `tmp_path`."""

    root = Path(__file__).resolve().parents[3]
    base = load_config(root)
    params = {
        "state_dir": tmp_path / "state",
        "compact_threshold_tokens": 120,
        "compact_keep_messages": 2,
        "live_mode": False,
    }
    params.update(overrides)
    return replace(base, **params)


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify `User.md` can be created, read, updated, edited once, and isolated per user."""

    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("sv_01") == ""
    assert store.file_size("sv_01") == 0

    written_path = store.write_text("sv_01", "# Profile\n- Thành phố: Đà Lạt và Đà Lạt\n")
    assert written_path.exists()
    assert written_path == store.path_for("sv_01")
    assert store.file_size("sv_01") > 0

    # edit_text replaces only the first occurrence
    assert store.edit_text("sv_01", "Đà Lạt", "Quy Nhơn") is True
    assert store.read_text("sv_01") == "# Profile\n- Thành phố: Quy Nhơn và Đà Lạt\n"
    assert store.edit_text("sv_01", "không có trong file", "X") is False

    # User isolation
    store.write_text("sv_02", "# Profile\n- Thành phố: Cần Thơ\n")
    assert "Cần Thơ" not in store.read_text("sv_01")
    assert "Quy Nhơn" not in store.read_text("sv_02")


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction while preserving recent turns and earlier facts."""

    cfg = make_config(tmp_path, compact_threshold_tokens=90, compact_keep_messages=2)
    agent = AdvancedAgent(cfg, force_offline=True)

    agent.reply("user_compact", "long_t", "Mình tên là Minh Quân và mình đang sống ở Hải Phòng.")
    for idx in range(10):
        filler = (
            f"Lượt kỹ thuật số {idx}: phân tích đánh đổi giữa bộ nhớ dài hạn và chi phí ngữ cảnh "
            "khi hội thoại kéo dài nhiều lượt liên tiếp trong hệ thống agent. " * 3
        )
        agent.reply("user_compact", "long_t", filler)

    assert agent.compaction_count("long_t") >= 2
    ctx = agent.compact_memory.context("user_compact::long_t")
    assert len(ctx["messages"]) <= 2
    assert isinstance(ctx["summary"], str) and ctx["summary"].strip()
    assert "minh quân" in _norm(ctx["summary"])


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify Advanced recalls across new threads and instances while Baseline forgets."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    intro = "Mình tên là Thảo Vy. Mình đang sống ở Cần Thơ và làm data engineer."
    baseline.reply("thaovy", "session_1", intro)
    advanced.reply("thaovy", "session_1", intro)

    # Same thread: Baseline still remembers
    base_same = _norm(baseline.reply("thaovy", "session_1", "Mình tên gì?")["response"])
    assert "thảo vy" in base_same

    # Fresh thread + restarted Advanced instance: Baseline forgets, Advanced remembers
    base_fresh = _norm(
        baseline.reply("thaovy", "session_2", "Mình tên gì, đang ở đâu và làm nghề gì?")["response"]
    )
    assert "thảo vy" not in base_fresh and "cần thơ" not in base_fresh

    restarted_adv = AdvancedAgent(cfg, force_offline=True)
    adv_fresh = _norm(
        restarted_adv.reply("thaovy", "session_2", "Mình tên gì, đang ở đâu và làm nghề gì?")["response"]
    )
    assert "thảo vy" in adv_fresh and "cần thơ" in adv_fresh and "data engineer" in adv_fresh
    assert baseline.memory_file_size("thaovy") == 0
    assert restarted_adv.memory_file_size("thaovy") > 0


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Compare cumulative prompt tokens of Baseline vs Advanced on a long thread."""

    cfg = make_config(tmp_path, compact_threshold_tokens=150, compact_keep_messages=2)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    for idx in range(24):
        turn = (
            f"Ghi chép phiên dài {idx}: đánh giá kiến trúc memory ba lớp cho AI agent, "
            "bao gồm hồ sơ bền vững User.md và nén lịch sử hội thoại cũ. " * 4
        )
        baseline.reply("bench_user", "stress_thread", turn)
        advanced.reply("bench_user", "stress_thread", turn)

    assert advanced.compaction_count("stress_thread") > 0
    assert baseline.compaction_count("stress_thread") == 0
    assert 0 < advanced.prompt_token_usage("stress_thread") < baseline.prompt_token_usage("stress_thread")


def test_out_of_dataset_correction_and_noise_isolation(tmp_path: Path) -> None:
    """Out-of-dataset check: corrections overwrite stale facts; jokes and travel noise are ignored."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)

    agent.reply("khang", "t1", "Mình tên là Gia Khang. Mình đang sống ở Vinh và làm QA engineer.")
    agent.reply("khang", "t1", "Mình không còn ở Vinh, giờ mình chuyển sang sống ở Quy Nhơn.")
    agent.reply("khang", "t1", "Mình không còn làm QA engineer nữa, giờ chuyển sang SRE engineer.")
    agent.reply("khang", "t1", "Tokyo chỉ là nơi đi họp, mình không sống ở đó.")
    agent.reply("khang", "t1", "Designer chỉ là câu đùa, nghề của mình vẫn là SRE engineer.")

    # Separate user sharing the exact same thread id must not leak into khang
    agent.reply("other_user", "t1", "Mình tên là Hữu Phước. Mình đang sống ở Vũng Tàu.")

    restarted = AdvancedAgent(cfg, force_offline=True)
    ans = _norm(restarted.reply("khang", "t2", "Mình tên gì, hiện ở đâu và làm nghề gì?")["response"])
    assert "gia khang" in ans and "quy nhơn" in ans and "sre engineer" in ans
    assert "vinh" not in ans and "tokyo" not in ans and "qa engineer" not in ans and "designer" not in ans
    assert "hữu phước" not in ans and "vũng tàu" not in ans


def test_bonus_confidence_threshold_filters_uncertain_facts(tmp_path: Path) -> None:
    """Bonus B1: compare low vs high confidence threshold on hedged statements."""

    hedged_msg = "Có thể mình sẽ chuyển sang sống ở Đà Lạt."
    scored = extract_profile_updates_with_confidence(hedged_msg)
    assert "location" in scored
    assert scored["location"][1] < 0.7

    # High threshold (default 0.7): hedged location is NOT persisted
    strict_cfg = make_config(tmp_path / "strict", confidence_threshold=0.7)
    strict_agent = AdvancedAgent(strict_cfg, force_offline=True)
    strict_agent.reply("u_b1", "t1", "Mình đang sống ở Huế.")
    strict_agent.reply("u_b1", "t1", hedged_msg)
    strict_ans = _norm(strict_agent.reply("u_b1", "t2", "Hiện tại mình đang ở đâu?")["response"])
    assert "huế" in strict_ans and "đà lạt" not in strict_ans

    # Low threshold (0.3): hedged location IS persisted (before/after contrast)
    lenient_cfg = make_config(tmp_path / "lenient", confidence_threshold=0.3)
    lenient_agent = AdvancedAgent(lenient_cfg, force_offline=True)
    lenient_agent.reply("u_b1", "t1", "Mình đang sống ở Huế.")
    lenient_agent.reply("u_b1", "t1", hedged_msg)
    lenient_ans = _norm(lenient_agent.reply("u_b1", "t2", "Hiện tại mình đang ở đâu?")["response"])
    assert "đà lạt" in lenient_ans


def test_bonus_memory_decay_removes_stale_unreinforced_facts() -> None:
    """Bonus B2: deterministic decay drops stale single-mention facts while keeping reinforced ones."""

    facts_meta = {
        "name": {"value": "Lan Anh", "last_seen_turn": 1, "mentions": 3},
        "favorite_drink": {"value": "trà đào", "last_seen_turn": 2, "mentions": 1},
        "location": {"value": "Huế", "last_seen_turn": 18, "mentions": 1},
    }
    kept, decayed = apply_memory_decay(
        facts_meta,
        current_turn=25,
        max_age_turns=20,
        min_mentions_to_pin=2,
    )
    assert decayed == ["favorite_drink"]
    assert "name" in kept  # old, but reinforced (>= 2 mentions) -> pinned
    assert "location" in kept  # recent (age 7 <= 20) -> kept
    assert "favorite_drink" not in kept  # stale (age 23 > 20) and only 1 mention -> decayed
