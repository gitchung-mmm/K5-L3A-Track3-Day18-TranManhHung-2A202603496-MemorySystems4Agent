# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- **Họ và tên:** Trần Mạnh Hùng
- **MSSV:** 2A202603496
- **Link repo:** `https://github.com/gitchung-mmm/K5-L3A-Track3-Day18-TranManhHung-2A202603496-MemorySystems4Agent`
- **Commit gốc trước khi nộp:** `fab9df1` *(cập nhật hash commit cuối sau khi commit bài làm)*
- **Môi trường chạy:** Python `3.12.10`, Windows (PowerShell)
- **Lệnh cài đặt và kiểm chứng (từ root repo):**

```powershell
python -m pip install -r lab/config/requirements.txt
python lab/tools/check_frozen.py
python lab/tools/test_lab.py lab/tests/autograder -q 2>&1 | Tee-Object lab/results/pytest-core.txt
python lab/tools/test_lab.py lab/tests/student -q 2>&1 | Tee-Object lab/results/pytest-student.txt
python lab/src/benchmark.py 2>&1 | Tee-Object lab/results/benchmark.txt
python lab/tools/test_lab.py -q
```

---

## Thiết kế CP1–CP3

### 1. Kiến trúc 3 lớp bộ nhớ
- **Short-term (Within-session):**
  - `BaselineAgent` (`lab/src/agent_baseline.py`) lưu toàn bộ lịch sử trong `self.sessions[thread_id].messages` trên RAM, không tạo `User.md`, không chia sẻ lịch sử giữa các `thread_id` khác nhau.
  - `AdvancedAgent` (`lab/src/agent_advanced.py`) kết hợp 3 lớp: short-term + compact qua `CompactMemoryManager`, và hồ sơ bền vững qua `UserProfileStore`.
- **Persistent (`User.md`):**
  - `UserProfileStore` (`lab/src/memory_store.py`) ánh xạ mỗi `user_id` tới `state/profiles/<slug>/User.md`.
  - Hỗ trợ đầy đủ `read_text`, `write_text`, `edit_text` (chỉ thay đúng 1 lần xuất hiện đầu tiên và trả `bool`), `file_size`, cùng helper có cấu trúc `read_facts` và `upsert_facts`.
  - **Bảo vệ đường dẫn (`path_for`):** Chuẩn hóa NFC, từ chối mọi ID rỗng hoặc chứa `..`, `/`, `\`, `:`, `\x00` bằng `ValueError`; với ID hợp lệ có ký tự đặc biệt thì gắn hậu tố SHA-256 rút gọn để không làm 2 user hợp lệ dùng chung file; cuối cùng kiểm tra `candidate.resolve().is_relative_to(root_dir.resolve())`.
- **Compact memory (`CompactMemoryManager`):**
  - Mỗi thread lưu `messages`, `summary`, `compactions`, `_pinned_facts` và `_summary_items`.
  - Khi tổng `estimate_tokens(summary) + sum(estimate_tokens(m["content"]))` vượt `threshold_tokens` và số tin nhắn lớn hơn `keep_messages`, các tin nhắn cũ được chuyển vào `summary` (kế thừa summary trước, giữ các fact ổn định trong `_pinned_facts` để không mất sau nhiều lần nén liên tiếp, đồng thời giới hạn số dòng tường thuật `_summary_items` để độ dài summary có chặn trên), chỉ giữ lại `keep_messages` tin nhắn gần nhất và tăng `compactions` thêm 1.

### 2. Token estimator dùng chung
- `estimate_tokens(text)` (`lab/src/memory_store.py`) chuẩn hóa NFC, loại khoảng trắng thừa; trả về `0` nếu rỗng, ngược lại trả `max(1, (len(cleaned) + 3) // 4)` (xấp xỉ ~4 ký tự/token). Cả `BaselineAgent`, `AdvancedAgent` và `CompactMemoryManager` đều dùng chung hàm này.

### 3. Trích xuất fact, xử lý correction, lọc nhiễu và tách user/thread
- `extract_profile_updates_with_confidence` và `extract_profile_updates` (`lab/src/memory_store.py`) dùng `split_sentences`, `normalize_text`, `find_known_locations` từ `vi_text.py`:
  - **Bỏ câu hỏi:** `_is_question_sentence` lọc các câu kết thúc bằng `?` hoặc cấu trúc nghi vấn (`nhắc lại`, `mình tên gì`, `bạn có biết`...).
  - **Xử lý đính chính (correction):** Với địa điểm (`_extract_location`) và nghề nghiệp (`_extract_profession`), khi câu chứa cặp cũ/mới (`không còn ở X, giờ chuyển sang Y`, `không còn làm X nữa, giờ chuyển sang Y`), hệ thống chấm điểm/tách mệnh đề để loại giá trị bị phủ định và ghi đè bằng giá trị mới trong `User.md`.
  - **Lọc nhiễu:** Loại địa điểm đi họp/công tác/ví dụ cũ (`chỉ là nơi đi họp`, `bay ra họp`, `không sống ở`, `ví dụ cũ`) và nghề nghiệp nói đùa (`chỉ là câu đùa`, `đùa với đồng nghiệp`).
- **Tách biệt user/thread:** `AdvancedAgent._scoped_thread_id(user_id, thread_id)` tạo khóa `f"{user_id}::{thread_id}"` trong `CompactMemoryManager` để hai user dùng chung tên thread không bao giờ rò rỉ lịch sử cho nhau, đồng thời theo dõi `_thread_scopes` để `compaction_count(thread_id)` cộng chính xác.

---

## Hai bảng benchmark CP4

Kết quả chạy thật từ `lab/results/benchmark.txt`:

### Standard Benchmark (`lab/raw-data/conversations.json` — 10 conversations / 101 turns / 14 recall)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 3322 | 14916 | 0.0000 | 1.00 | 0 | 0 |
| Advanced | 3343 | 28335 | 1.0000 | 5.00 | 619 | 0 |

### Long-Context Stress Benchmark (`lab/raw-data/advanced_long_context.json` — 1 conversation / 16 turns / 3 recall)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2716 | 22550 | 0.0000 | 1.00 | 0 | 0 |
| Advanced | 2718 | 9005 | 1.0000 | 5.00 | 424 | 9 |

### Định nghĩa phép đo & tính lặp lại
- **Cross-session recall (`recall_points` trong `lab/src/benchmark.py`):** Chuẩn hóa cả câu trả lời và danh sách `expected_contains` bằng Unicode NFC + `casefold()`. Nếu `expected` rỗng trả `0.0`; khớp toàn bộ trả `1.0`; khớp một phần trả `0.5`; không khớp trả `0.0`. Agent không bao giờ đọc `expected_contains`.
- **Công thức `heuristic_quality` (thang 0–5):**
  - Nếu câu trả lời rỗng: `0.0`.
  - Độ phủ fact (`0.0–3.5`): `3.5 * recall_points(answer, expected)`.
  - Độ ngắn gọn (`0.5–1.0`): `1.0` nếu `10 <= len(clean) <= 350`, ngược lại `0.5`.
  - Tính hữu ích (`0.0–0.5`): `0.0` nếu câu trả lời là từ chối (`chưa có thông tin`, `không biết`, `chưa biết`), ngược lại `0.5`.
  - **Giới hạn:** Đây chỉ là heuristic dựa trên so khớp chuỗi con và độ dài, **không** đánh giá ngữ nghĩa, sắc thái diễn đạt hay khả năng tự phát hiện fact cũ bị lặp kèm fact mới như một LLM judge thực thụ.
- **Phạm vi cộng chỉ số & state sạch:** `run_agent_benchmark` chạy từng conversation trên một training thread riêng, ngay sau đó hỏi từng câu recall trên một thread hoàn toàn mới; tổng `Agent tokens only`, `Prompt tokens processed` và `Compactions` cộng gộp cả training lẫn recall threads. Mỗi suite chạy trong `tempfile.TemporaryDirectory()` riêng nên không rò state giữa suite hay giữa các lần chạy. Chạy `python lab/src/benchmark.py` hai lần liên tiếp cho kết quả giống hệt nhau từng con số.

---

## Phân tích và test CP5

### 1. Phân tích trade-off và giới hạn
- **Recall qua phiên / instance mới:** Baseline đạt `0.0000` ở cả hai suite vì mọi câu recall đều hỏi ở thread mới và Baseline không có persistent storage. Advanced đạt `1.0000` ở cả hai suite nhờ lưu hồ sơ vào `User.md` trên đĩa và đọc lại trực tiếp từ đĩa ở mỗi lượt.
- **Tại sao Advanced tốn prompt tokens hơn ở hội thoại ngắn (Standard)?** Ở Standard benchmark, mỗi conversation chỉ dài ~10 lượt ngắn nên không vượt ngưỡng `600` tokens (0 compactions). Tuy nhiên ở mọi lượt (kể cả 14 lượt recall), Advanced vẫn phải nạp nội dung `User.md` (~619 bytes) vào prompt, khiến `Prompt tokens processed` đạt `28,335` so với `14,916` của Baseline (+90%). Đây là chi phí cố định của việc tiêm hồ sơ dài hạn.
- **Compact memory phát huy tác dụng ở hội thoại dài (Stress):** Ở Stress benchmark với 16 lượt văn bản dài, Baseline phải gửi lại toàn bộ lịch sử phình to ở mỗi lượt (`22,550` prompt tokens). Advanced kích hoạt `9` lần compaction, nén lịch sử cũ vào summary gọn và chỉ giữ `4` tin nhắn gần nhất, kéo `Prompt tokens processed` xuống còn `9,005` (**giảm ~60.1%** so với Baseline) trong khi vẫn giữ `Cross-session recall = 1.0000`.
- **Memory growth & rủi ro:** `User.md` tăng `619` bytes ở Standard và `424` bytes ở Stress. Nếu không có cơ chế ghi đè correction hoặc giới hạn kích thước, hồ sơ sẽ phình dần làm tăng chi phí prompt cho mọi phiên sau. Ngoài ra, summary heuristic khi nén mạnh có thể làm mất các chi tiết phụ ít nổi bật, và extractor dựa trên luật vẫn có thể gặp false positive/false negative với các cách diễn đạt ẩn dụ phức tạp ngoài tập luật.

### 2. Test cá nhân và bằng chứng
- Log kiểm tra cố định: `lab/results/pytest-core.txt` (**27 passed**).
- Log test cá nhân: `lab/results/pytest-student.txt` (**7 passed**), nằm trong `lab/tests/student/test_agents.py`:
  1. `test_user_markdown_read_write_edit`: kiểm tra tạo, đọc, ghi, sửa 1 lần (`edit_text`), kích thước file và tách biệt 2 user.
  2. `test_compact_trigger`: kiểm tra kích hoạt compaction nhiều lần trên thread dài, giữ recent messages và không mất fact tên đã nêu từ đầu.
  3. `test_cross_session_recall`: kiểm tra Baseline nhớ cùng thread nhưng quên thread mới; Advanced nhớ sau khi khởi tạo instance mới + thread mới.
  4. `test_compact_reduces_prompt_load_on_long_thread`: đối chứng trực tiếp `prompt_token_usage` giữa Baseline và Advanced trên 24 lượt dài.
  5. `test_out_of_dataset_correction_and_noise_isolation`: ca ngoài dataset với tên/thành phố/nghề mới (`Gia Khang`, `Vinh -> Quy Nhơn`, `QA -> SRE`, nhiễu `Tokyo`/`Designer`, và user thứ hai dùng trùng `thread_id`).
  6. `test_bonus_confidence_threshold_filters_uncertain_facts` (Bonus B1).
  7. `test_bonus_memory_decay_removes_stale_unreinforced_facts` (Bonus B2).
- Kiểm tra toàn bộ repo: `python lab/tools/test_lab.py -q` (**54 passed**) và `python lab/tools/check_frozen.py` (`FROZEN OK: 39/39 protected files match`).

### 3. Lỗi thực tế đã phát hiện và khắc phục
- **Lỗi 1 (CP3 recall intent):** Khi chạy `test_advanced_recalls_after_instance_restart` với câu hỏi `"Tên mình và nơi mình đang sống là gì?"`, agent chỉ trả về tên mà bỏ sót nơi ở vì danh sách từ khóa intent `location` chưa có `"nơi mình"` / `"đang sống"`. Sau khi bổ sung, test pass ngay.
- **Lỗi 2 (CP4 extraction regex):** Lần chạy benchmark đầu tiên chỉ đạt recall `0.7857` (Standard) và `0.6667` (Stress). Khi kiểm tra hồ sơ trích xuất được, phát hiện 2 lỗi regex trong `lab/src/memory_store.py`:
  1. Mẫu `\bnghề\s+...` khớp nhầm vào cụm `"nghề nghiệp hiện tại"` (bắt thành `"nghiệp hiện"` / `"nghiệp mới"`).
  2. Mẫu `đồ uống yêu thích(?:\s+của mình)?(?:\s+là)?\s+...` để từ `"là"` tùy chọn nên bắt nhầm cụm `"của mình"` và `"và style trả lời"` trong các câu liệt kê.
  - **Cách sửa:** Dùng negative lookahead `(?!nghiệp\b|cũ\b|mới\b|hiện\b|của\b)` cho mẫu `nghề` và bắt buộc có `là|:` cho mẫu đồ uống/món ăn yêu thích.
  - **Bằng chứng kiểm lại:** Chạy lại `python lab/src/benchmark.py` — recall tăng từ `0.7857` → `1.0000` (Standard) và `0.6667` → `1.0000` (Stress), toàn bộ 54 test đều pass.

---

## Bonus và tự đánh giá

### Phần Bonus đã thực hiện
- **B1 — Confidence threshold có tác dụng (+3/3):**
  - Triển khai `extract_profile_updates_with_confidence` gán điểm tin cậy thấp (`0.45`) cho câu khẳng định do dự (`có thể mình sẽ`, `chắc là`, `hình như`, `đang cân nhắc`...) và điểm cao (`0.90–0.95`) cho khẳng định/đính chính rõ ràng. `AdvancedAgent` lọc theo `self.config.confidence_threshold`.
  - Đối chứng bằng `test_bonus_confidence_threshold_filters_uncertain_facts`: với câu `"Có thể mình sẽ chuyển sang sống ở Đà Lạt."`, ngưỡng mặc định `0.7` chặn không ghi đè `"Huế"`, trong khi hạ ngưỡng xuống `0.3` sẽ ghi `"Đà Lạt"` vào `User.md`.
- **B2 — Memory decay có kiểm soát (+3/3):**
  - Triển khai `apply_memory_decay(facts_meta, current_turn, max_age_turns, min_mentions_to_pin)` trong `lab/src/memory_store.py`.
  - Test xác định `test_bonus_memory_decay_removes_stale_unreinforced_facts` chứng minh: ở lượt 25 với `max_age_turns=20`, fact cũ chỉ nhắc 1 lần (`favorite_drink`, turn 2) bị loại bỏ, còn fact cũ nhưng được củng cố nhiều lần (`name`, 3 lần) và fact mới (`location`, turn 18) được giữ lại.
  - **Đánh đổi:** Decay giúp kiểm soát kích thước `User.md` và giảm nhiễu cũ, nhưng có rủi ro quên các fact thật ít khi được lặp lại (như quê quán, dị ứng) nếu ngưỡng tuổi quá ngắn.
- **B3 — Live mode (+4/4):**
  - Đã triển khai đầy đủ `_maybe_build_langchain_agent` + `_reply_live` sử dụng `build_chat_model(self.config.model)` và `input_tokens_from_usage` từ `model_provider.py` trong cả `BaselineAgent` và `AdvancedAgent`.
  - Đã chạy đối chứng thật giữa **Offline** và **Live** qua **OpenRouter (`openai/gpt-4o-mini`)** trên cùng kịch bản 3 lượt học/đính chính/nhiễu (`Minh Khôi`, `Đà Nẵng → Huế`, `backend → MLOps engineer`, nhiễu `Hà Nội`/`product manager`) + 1 lượt recall ở thread mới sau khi khởi tạo lại instance. Log đã loại bỏ hoàn toàn secret lưu tại `lab/results/live-demo.txt`:

| Chế độ & Agent | Recall | Agent tokens | Prompt tokens | Memory (bytes) | Độ trễ (4 lượt) |
|---|---:|---:|---:|---:|---:|
| Offline — Baseline | 0.00 | 133 | 178 | 0 | 0.00s |
| Offline — Advanced | 1.00 | 131 | 324 | 176 | 0.02s |
| Live (`openrouter/openai/gpt-4o-mini`) — Baseline | 0.00 | 229 | 429 | 0 | 11.52s |
| Live (`openrouter/openai/gpt-4o-mini`) — Advanced | 1.00 | 194 | 1943 | 176 | 13.19s |

  - **So sánh Offline vs Live:**
    - Câu trả lời Live tự nhiên hơn hẳn (ví dụ Advanced Live: *"Tên của bạn là Minh Khôi, bạn đang sống ở Huế và nghề nghiệp hiện tại của bạn là MLOps engineer."*), vẫn bảo toàn chính xác kết quả đính chính và lọc nhiễu sau khi khởi tạo lại instance.
    - `Prompt tokens` thực tế từ provider cao hơn đáng kể so với ước lượng offline (`1943` vs `324` trên 4 lượt) vì ngoài `User.md` và lịch sử, lời gọi API thật còn gánh thêm system prompt và schema của 2 tool (`read_user_profile`, `update_user_profile`).
    - Độ trễ Live (`~11.5–13.2s` cho 4 lượt) cao hơn hàng trăm lần so với Offline (`<0.02s`).
  - **Chi phí & rủi ro:** Tốn phí API theo token (ước tính `< $0.002` cho phiên demo 8 lượt với `gpt-4o-mini`, nhưng sẽ tăng nhanh nếu chạy benchmark dài), phụ thuộc mạng/rate limit, đầu ra có thể không hoàn toàn xác định giữa các lần gọi, và có rủi ro lộ PII hoặc API key nếu không tách `.env` khỏi Git. Toàn bộ 100 điểm core và 54 test vẫn chạy **100% offline** (`force_offline=True`), không yêu cầu người chấm có API key.

### Tự đánh giá theo Rubric
- **Điểm bắt buộc:** `100/100` (C1: 5/5, C2: 10/10, C3: 15/15, C4: 10/10, C5: 15/15, C6: 10/10, C7: 10/10, C8: 10/10, C9: 5/5, C10: 10/10).
- **Điểm bonus:** `10/10` (B1: 3/3, B2: 3/3, B3: 4/4).

---

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI đã sử dụng:** Antigravity (Gemini) để rà soát yêu cầu rubric, hỗ trợ thiết kế cấu trúc code cho CP1–CP5, viết ca kiểm thử và chẩn đoán lỗi regex trích xuất fact.
- **Cách tự kiểm chứng:** Tự chạy và kiểm tra kết quả thực tế qua `python lab/tools/check_frozen.py`, `pytest` (autograder + student tests = 54 passed), chạy `python lab/src/benchmark.py` hai lần để đối chiếu tính lặp lại, và kiểm tra trực tiếp nội dung `User.md` trích xuất được để hiểu rõ từng quyết định thiết kế.
- **Tài liệu tham khảo:** Các tài liệu chính thức trong thư mục `docs/` (`RUBRIC.md`, `CHECKPOINTS.md`, `contracts.md`, `RULES.md`, `SUBMISSION.md`) và helper `lab/src/vi_text.py`, `lab/src/config.py`, `lab/src/model_provider.py`.
- **Khó khăn gặp phải:** Xử lý tiếng Việt tự nhiên có cả câu đính chính lẫn thông tin nhiễu trong cùng một đoạn dài mà không hardcode theo dataset; cân bằng giữa việc nén summary đủ nhỏ để giảm prompt tokens mạnh ở stress test mà vẫn không làm rơi mất fact cũ sau 20 lần nén liên tiếp.
