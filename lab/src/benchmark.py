from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
import tempfile
from typing import Any
import unicodedata

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read JSON conversations from disk."""

    return json.loads(path.read_text(encoding="utf-8"))


def recall_points(answer: str, expected: list[str]) -> float:
    """Return 1.0 if all expected substrings appear, 0.5 if partial, 0.0 if none or empty expected."""

    if not expected:
        return 0.0
    norm_answer = _norm(answer)
    hits = sum(1 for item in expected if _norm(item) in norm_answer)
    if hits == len(expected):
        return 1.0
    if hits > 0:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Transparent offline quality heuristic in [0.0, 5.0].

    Formula:
    - Fact coverage: 3.5 * recall_points(answer, expected)  (0.0 - 3.5)
    - Conciseness:   1.0 if 10 <= len(clean) <= 350 else 0.5 (if non-empty)
    - Substantive:   0.5 if answer is not a refusal/unknown message
    Note: This is a deterministic substring/length heuristic, NOT a semantic LLM judge.
    """

    clean = (answer or "").strip()
    if not clean:
        return 0.0

    coverage = 3.5 * recall_points(clean, expected)
    conciseness = 1.0 if 10 <= len(clean) <= 350 else 0.5
    lower = _norm(clean)
    refusal_cues = ("chưa có thông tin", "không biết", "chưa biết")
    substantive = 0.0 if any(cue in lower for cue in refusal_cues) else 0.5
    score = min(5.0, max(0.0, coverage + conciseness + substantive))
    return round(score, 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Evaluate one agent over a suite of conversations using the unified protocol."""

    unique_users: list[str] = []
    for conv in conversations:
        uid = conv["user_id"]
        if uid not in unique_users:
            unique_users.append(uid)

    initial_sizes = {uid: agent.memory_file_size(uid) for uid in unique_users}
    seen_threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv_idx, conv in enumerate(conversations):
        user_id = conv["user_id"]
        conv_id = str(conv.get("id", f"conv-{conv_idx}"))
        train_thread = f"{conv_id}::train::{conv_idx}"
        seen_threads.append(train_thread)

        for turn in conv.get("turns", []):
            agent.reply(user_id, train_thread, turn)

        for q_idx, item in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{conv_id}::recall::{conv_idx}::{q_idx}"
            seen_threads.append(recall_thread)
            result = agent.reply(user_id, recall_thread, item["question"])
            answer = str(result.get("response", ""))
            expected = list(item.get("expected_contains", []))
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    agent_tokens = sum(agent.token_usage(tid) for tid in seen_threads)
    prompt_tokens = sum(agent.prompt_token_usage(tid) for tid in seen_threads)
    compactions = sum(agent.compaction_count(tid) for tid in seen_threads)
    memory_growth = sum(
        max(0, agent.memory_file_size(uid) - initial_sizes[uid]) for uid in unique_users
    )

    avg_recall = round(sum(recall_scores) / len(recall_scores), 4) if recall_scores else 0.0
    avg_quality = round(sum(quality_scores) / len(quality_scores), 2) if quality_scores else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens,
        prompt_tokens_processed=prompt_tokens,
        recall_score=avg_recall,
        response_quality=avg_quality,
        memory_growth_bytes=memory_growth,
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows as a markdown table with all 6 required metrics."""

    headers = (
        "| Agent | Agent tokens only | Prompt tokens processed | "
        "Cross-session recall | Response quality | Memory growth (bytes) | Compactions |"
    )
    sep = "|---|---:|---:|---:|---:|---:|---:|"
    lines = [headers, sep]
    for r in rows:
        lines.append(
            f"| {r.agent_name} | {r.agent_tokens_only} | {r.prompt_tokens_processed} | "
            f"{r.recall_score:.4f} | {r.response_quality:.2f} | "
            f"{r.memory_growth_bytes} | {r.compactions} |"
        )
    return "\n".join(lines)


def _run_suite(title: str, conversations: list[dict[str, Any]], base_config) -> str:
    with tempfile.TemporaryDirectory(prefix="day18_bench_") as tmp_dir:
        suite_config = replace(base_config, state_dir=Path(tmp_dir))
        baseline = BaselineAgent(suite_config, force_offline=True)
        advanced = AdvancedAgent(suite_config, force_offline=True)

        baseline_row = run_agent_benchmark("Baseline", baseline, conversations, suite_config)
        advanced_row = run_agent_benchmark("Advanced", advanced, conversations, suite_config)

    return f"## {title}\n\n{format_rows([baseline_row, advanced_row])}"


def main() -> None:
    """Run Standard and Long-Context Stress benchmarks with isolated temporary state."""

    root = Path(__file__).resolve().parents[2]
    config = load_config(root)

    standard = load_conversations(config.data_dir / "conversations.json")
    stress = load_conversations(config.data_dir / "advanced_long_context.json")

    print(_run_suite("Standard Benchmark (conversations.json)", standard, config))
    print()
    print(_run_suite("Long-Context Stress Benchmark (advanced_long_context.json)", stress, config))


if __name__ == "__main__":
    main()
