# Kế hoạch: chấm điểm buổi phỏng vấn dưới nền (worker) và thông báo khi xong

Trạng thái: **đã triển khai bước 0–5 (28/11), chưa commit; còn bước 6 (chạy 6 kịch bản Docker thật)**. Code nằm trên working tree của `feat/vision-confidence` (cả hai repo); nhánh `feat/background-evaluation` sẽ tách khi commit. Migration `20261128_0047` đã chạy trên DB dev; service `worker-interview` đã được thêm vào `docker-compose.yml`.

Thay đổi so với kế hoạch trong lúc làm:

- Module job đặt ở `jobs/evaluation_job.py` (không phải `agents/evaluator/`) để giữ ranh giới import của `agents/`; thông báo ứng viên ở `agents/evaluator/report_notifications.py`.
- Trạng thái job dùng bảng `interview_evaluation_jobs` với `attempt_count` được phép bằng 0 (job mới xếp hàng).
- Reconciler chỉ đẩy lại job `FAILED` tạm thời khi `next_retry_at` đã quá 3 phút (retry của Celery bị mất), không đẩy lại job `attempts_exhausted` (đã `permanent`).
- Phiên không bao giờ vào phỏng vấn (không có tin nhắn nào của ứng viên) thì không tạo job và không thông báo; trang kết quả đã giải thích "không khởi tạo được".
- Admin "Chấm lại" chạy qua cùng `run_evaluation_job` (1 lần thử, kết quả và thông báo giống worker).

Quyết định đã chốt (28/11):

- Không có cờ bật/tắt. Chấm nền là hành vi cố định.
- Worker Celery riêng `worker-interview`, queue `interview-evaluation`.
- Trạng thái job lưu bằng migration trên bảng `interview_evaluation_jobs`; API phiên trả thêm `evaluationStatus`.
- Lỗi do logic thì sửa ngay và chạy test (mục 2). Lỗi do yếu tố ngoài (LLM, mạng, DB) thì báo cả admin lẫn ứng viên.
- Ứng viên thoát đột ngột (không bấm kết thúc, không hoàn thành): giữ phiên tối đa **10 phút** và đóng băng mọi chi phí AI; quá 10 phút thì tự đóng và chấm.

## 1. Vấn đề

Báo cáo chỉ được chấm khi **trang kết quả gọi `POST /sessions/{id}/evaluate`**, đồng bộ, 30 s đến 3 phút (router.py:1327 → `graph/runtime.py` `score` → `evaluate_closed_session`). Admin có thể chấm lại (`admin_actions.py:150`).

- Ứng viên đóng tab trong lúc chấm thì request vẫn chạy trên API; nếu lỗi, không ai biết, không thử lại.
- Lỗi tạm thời (LLM quá tải, timeout) hiện thành "Bộ chấm điểm đang bận"; ứng viên phải tự bấm "Chấm lại".
- Phiên do reaper đóng (ứng viên bỏ đi, hết giờ) không bao giờ được chấm trừ khi ứng viên mở lại trang kết quả.
- `interview_evaluation_jobs` ghi `FAILED` nhưng chỉ admin thấy; không thử lại, không thông báo.

## 2. Rà soát các nguyên nhân chấm thất bại

Dữ liệu dev DB (bảng `interview_evaluation_jobs` và `interview_pipeline_events`) tới 28/11:

| Lỗi | Số lần | Nguyên nhân | Loại | Xử lý |
|---|---|---|---|---|
| `Không chấm được lượt 4 (SQL)` | 4 phiên chấm, 1 session | LLM trả `NO_ATTEMPT` với `points: []`, validator loại cả 3 vote | **logic** | **đã sửa** (`_no_attempt_as_missing`, test trong `test_checklist_grading.py`) |
| `NoGradableTurnsError` | 3 sessions | lượt chuyên môn duy nhất bị grader gán `UNINTELLIGIBLE` (2 phiên 26/11 trước fix recheck; 1 phiên 27/11 bản STT thật sự nát, recheck vẫn UNINTELLIGIBLE) | dữ liệu | thành trạng thái kết thúc `NOT_GRADABLE` (mục 4), không phải lỗi; ứng viên được báo lý do, không có nút "Chấm lại" vô ích |
| `chưa có lượt trả lời chuyên môn nào` | 1 | phiên chỉ có WARM_UP | dữ liệu | như trên, lý do `nothing_to_grade` |

Rà code (`grading.py`, `rubric_grading.py`, `report.py`) tìm thêm lỗi lặp lại được:

| Điểm | Khi nào hỏng | Loại | Xử lý |
|---|---|---|---|
| Holistic: `"score" not in data` → `ValueError` ×2 → `graded=False` → fail cả báo cáo | grader trả `NO_ATTEMPT`/`UNINTELLIGIBLE` mà bỏ trống `score`; cùng prompt thì lần nào cũng bỏ | **logic** | **đã sửa**: `_holistic_score` đọc số dạng chuỗi ("8,5/10") và mặc định 0 cho hai trạng thái trên; 2 test mới trong `test_evaluation_engine.py` |
| Holistic: `float(data["score"])` với chuỗi | grader trả `"8.5/10"` | logic | đã sửa cùng trên |
| Checklist: key của grader không khớp `stable_key` | chưa thấy trong dữ liệu | — | không sửa; theo dõi qua `ChecklistOutputError` trong log |
| LLM trả text không phải JSON | model/endpoint trục trặc | ngoài | thử lại có giới hạn rồi báo |
| 401/403/400/404 từ provider | sai key, model không tồn tại | ngoài, vĩnh viễn | dừng ngay, báo admin + ứng viên |
| 429/5xx/timeout/connection | provider quá tải | ngoài, tạm thời | backoff, hết lượt thì báo admin + ứng viên |
| DB/broker mất kết nối | hạ tầng | ngoài, tạm thời | như trên |
| Worker chết giữa chừng | hạ tầng | ngoài | Celery acks late, giao lại; reconciler nhặt job hết lease |
| Tổng hợp báo cáo (recruiter_summary) lỗi | LLM | ngoài | đã có fallback văn bản, không fail |
| Ràng buộc DB (`score` 0–10, unique turn) | — | — | điểm đã clamp; `results` keyed theo turn_id, không trùng |

## 3. Kiến trúc tổng quan

```
phiên đóng ──► schedule_evaluation(sid) ──► job QUEUED (DB, commit) ──► send_task
 (chat / voice / text / reaper)                                            │
                                                                           ▼
                worker-interview ──► run_evaluation_job(sid, attempt)
                                     ├─ evaluate_closed_session  (giữ nguyên)
                                     ├─ after_report: question suggestions + memory job
                                     ├─ DONE + notify_user "report_ready"       (cùng 1 transaction)
                                     ├─ NOT_GRADABLE + notify_user "report_not_gradable"
                                     ├─ lỗi tạm thời  → FAILED (transient) → self.retry(backoff)
                                     └─ lỗi vĩnh viễn → FAILED (permanent) → notify_user "report_failed"
                                                                             + admin (alert grading_failed có sẵn)

reconciler (API, mỗi 60 s) ──► phiên CLOSED chưa có job, hoặc job kẹt ──► dispatch lại
trang kết quả ──► GET /evaluation (404) ──► GET /evaluation/status, poll 5 s ──► hiện báo cáo
```

Theo mẫu job memory ([memory/extraction_job.py](memory/extraction_job.py), [workers/tasks/interview_memory.py](../../workers/tasks/interview_memory.py)): mỗi chuyển trạng thái là một câu SQL có guard; ghi `QUEUED` và commit **trước** `send_task`; advisory lock theo session; acks late; reconciler định kỳ.

## 4. Trạng thái job (PostgreSQL)

Dùng lại `interview_evaluation_jobs` vì admin đã đọc bảng này (`admin_actions.py`, `pipeline_board.py`, `pipeline_health.py`, `pipeline_view.py`).

**Migration `0xxx_evaluation_job_background`:**

| Thay đổi | Mục đích |
|---|---|
| CHECK `status` thêm `'QUEUED'`, `'NOT_GRADABLE'` | đã đẩy đi chưa ai nhận; kết thúc không có báo cáo |
| `permanent BOOLEAN NOT NULL DEFAULT false` | không thử lại nữa |
| `failure_reason VARCHAR(32)` | `transient`, `rejected`, `grading_failed`, `attempts_exhausted`, `dispatch_exhausted`, `nothing_to_grade`, `unreadable_transcript` |
| `dispatch_count INTEGER NOT NULL DEFAULT 0` | giới hạn số lần reconciler đẩy lại |
| `next_retry_at TIMESTAMPTZ NULL` | trang kết quả hiện "thử lại lúc …" |
| `notified_at TIMESTAMPTZ NULL` | kiểm tra vận hành; chống trùng thật nằm ở `dedupe_key` |
| index `(status, updated_at)` | reconciler |

`attempt_count` (`CHECK > 0`, mặc định 1) giữ nguyên nghĩa: chỉ tăng khi claim.

**Trạng thái báo cáo (`evaluationStatus`) trả về cho frontend**, suy ra từ job + bảng `interview_evaluations`:

| `evaluationStatus` | Nghĩa |
|---|---|
| `NONE` | phiên chưa đóng, hoặc chưa có job |
| `PENDING` | job `QUEUED` hoặc `PROCESSING` |
| `GRADED` | đã có report |
| `FAILED` | job `FAILED`; kèm `permanent`, `nextRetryAt` |
| `NOT_GRADABLE` | không có gì để chấm, hoặc toàn bộ bản chép không đọc được; kèm `reason` |

Có mặt ở `GET /sessions/{id}/evaluation/status` (mới), `GET /sessions/{id}` và danh sách lịch sử (`_session_summaries`).

**Chuyển trạng thái:**

| Từ | Sang | Ai | Guard |
|---|---|---|---|
| (chưa có), `FAILED` không vĩnh viễn | `QUEUED` | `schedule_evaluation`, reconciler | không đè `DONE`/`NOT_GRADABLE`; không hồi sinh `permanent` trừ chấm lại thủ công |
| `QUEUED`, `FAILED`, `PROCESSING` hết lease | `PROCESSING` | claim trong `evaluate_closed_session` (thêm `QUEUED` vào WHERE) | lease 10 phút |
| `PROCESSING` | `DONE` | `evaluate_closed_session` | cùng transaction với report và `notify_user` |
| `PROCESSING` | `NOT_GRADABLE` | worker, khi `EvaluationServiceError`/`NoGradableTurnsError` | không đè `DONE` |
| `PROCESSING` | `FAILED` | worker | không đè `DONE` |

Chấm lại thủ công (ứng viên hoặc admin) được hồi sinh job `permanent` và `NOT_GRADABLE`: đặt lại `permanent=false`, `dispatch_count=0`. Ứng viên bị `interview_rate_limiter` giới hạn.

## 5. Backend

### 5.1 `agents/evaluator/evaluation_job.py` (mới)

- `mark_queued(db, sid, *, reason, manual=False)`: một UPSERT có guard rồi commit; `None` khi đã `DONE`/`NOT_GRADABLE`/`permanent` (trừ `manual`).
- `enqueue_evaluation(sid) -> bool`: `send_task`; lỗi broker trả `False`.
- `schedule_evaluation(db, sid, *, reason)`: kiểm tra có gì để chấm (5.2) → `mark_queued` → `enqueue`. Broker từ chối thì để reconciler lo, **không** chấm ngay trong request.
- `run_evaluation_job(db, sid, *, attempt, max_attempts)`: gọi `evaluate_closed_session`, phân loại:

  | Lỗi | Kết quả |
  |---|---|
  | `EvaluationServiceError` "chưa có lượt trả lời chuyên môn", `NoGradableTurnsError` | `NOT_GRADABLE`, thông báo ứng viên lý do |
  | `EvaluationGradingError("Báo cáo đang được tổng hợp")` (claim trả `None`) | `RETRY` sau 60 s, không ghi FAILED |
  | `EvaluationGradingError` "Không chấm được lượt N" | tạm thời; hết `max_attempts` thì vĩnh viễn `attempts_exhausted` |
  | lỗi provider/mạng | `classify()` dùng chung với job memory |

- `after_report(db, sid, result)`: tách từ `graph/runtime.py` `score`: enqueue question suggestions + `mark_queued`/`enqueue` job memory. API và worker cùng gọi.
- `notify_report_ready / notify_report_failed / notify_report_not_gradable`: `notify_user` với `type_="interview_report"`, `dedupe_key="interview-report:{sid}:{kind}:{attempt}"`, `data={"kind", "sessionId", "link": "/interview/results/{sid}"}`. `report_ready` ghi **trong cùng transaction với `DONE`** qua hook `on_done` trong `evaluate_closed_session` ngay trước `commit` (report.py:691).
- Admin: `admin_notifier` đã tạo thông báo `grading_failed` cho mọi job `FAILED` trong `FAILED_LOOKBACK_HOURS`; chỉ cần `pipeline_board` không coi `NOT_GRADABLE` là `grading_failed`.
- Tách `classify`, `retry_delay_seconds`, `_try_lock` từ `extraction_job.py` ra `jobs/retry_policy.py`; refactor không đổi hành vi.

### 5.2 "Có gì để chấm"

Cùng quy tắc trang kết quả đang dùng (`page.tsx:103–143`): ít nhất một `CANDIDATE_ANSWER` thuộc lượt không phải `WARM_UP`/`CLOSING`. Viết thành một câu SQL. Không có thì ghi `NOT_GRADABLE` `nothing_to_grade` ngay, không đẩy job, không gọi LLM; vẫn thông báo ứng viên vì họ đang chờ.

### 5.3 Celery task `workers/tasks/interview_evaluation.py`

- Tên `interview.evaluation.grade_session`, queue `interview-evaluation`, `include` + `task_routes` trong `celery_app.py`.
- `RETRY` → `self.retry(countdown=60)`; tạm thời → `self.retry(countdown=retry_delay_seconds(attempt))`; vĩnh viễn/NOT_GRADABLE → task trả về thành công.
- `max_retries = INTERVIEW_EVALUATION_MAX_ATTEMPTS - 1` (mặc định 4 lần thử: ~30 s, 1', 2'); `soft_time_limit=540`, `time_limit=600` khớp lease.
- `docker-compose.yml`: service `worker-interview`, cùng image/env với `worker`, `--concurrency=2 --queues=interview-evaluation`. Worker cũ giữ nguyên queue.

### 5.4 Reconciler `reconcile_evaluations`

Trong lifespan API, cạnh `_memory_reconcile_loop`, mỗi 60 s, advisory lock mỗi lượt. Chọn phiên `CLOSED`, `ended_at` trong 6 giờ và cũ hơn 30 s, chưa có `interview_evaluations`, có gì để chấm, và job: chưa có; `QUEUED`/`PROCESSING` quá lease; `FAILED` tạm thời có `next_retry_at` đã qua. Tối đa 20 phiên/lượt. Quá `MAX_DISPATCHES` (5) → `permanent`, `dispatch_exhausted`, thông báo thất bại. Job đã `attempts_exhausted` không được đẩy lại. Script `scripts/ops/reconcile_evaluations.py --hours --dry-run`.

### 5.5 Gọi `schedule_evaluation` sau khi commit đóng phiên

| Nơi | File |
|---|---|
| lượt cuối, agent kết thúc | `session/chat_runtime.py` `_close_session` (2657) |
| ứng viên bấm kết thúc, hết giờ | `session/chat_runtime.py` `complete_chat_session` (2951) |
| text runtime | `session/text_runtime.py` (221) |
| reaper | `session/session_reaper.py` với các id trong `RETURNING id` |

Mỗi lời gọi `try/except`, chỉ log: **đẩy job không bao giờ làm hỏng việc đóng phiên**.

### 5.6 Ứng viên thoát đột ngột: giữ 10 phút, đóng băng

Hiện trạng: voice agent thấy ứng viên rời phòng → chờ 20 s → `POST /runtime/left` (đánh dấu `candidate_left_at`) → agent rời phòng, không còn LLM/TTS. Chat: trang gửi "left" khi đóng, heartbeat mỗi phút. Reaper đóng sau `CANDIDATE_LEFT_GRACE_MINUTES = 5` với lý do `CANDIDATE_LEFT`.

Thay đổi:

- `CANDIDATE_LEFT_GRACE_MINUTES` 5 → **10**; `LiveKitInterviewRoom.tsx:549` đang hard-code 5 → đọc từ API/hằng số dùng chung; test `test_chat_presence.py:38` và các mock frontend cập nhật.
- Reaper gọi `schedule_evaluation` cho phiên nó vừa đóng (5.5), nên phiên `CANDIDATE_LEFT` được chấm và thông báo nếu có câu trả lời.
- Trong 10 phút đó không có chi phí AI nào phát sinh (agent đã rời; chat không có tin nhắn). Ứng viên quay lại thì xoá mốc và tiếp tục.
- **Đồng hồ dừng khi vắng mặt** (quyết định 28/11). Mọi nơi tính thời gian còn lại đều lấy từ `interview_sessions.started_at` (`session_deadline.py`, `context.py:181–203`, `chat_runtime.py:608/795`, reaper, frontend `ChatInterviewProgress`, voice agent qua runtime). Vì vậy cách gọn nhất: khi ứng viên quay lại, **dời `started_at` tới trước đúng bằng thời gian vắng** trong cùng câu UPDATE xoá mốc; lưu `metadata.paused_seconds` (cộng dồn) và `metadata.first_started_at` (mốc thật, ghi lần đầu) để báo cáo và admin còn biết giờ bắt đầu thật. Điểm quay lại: chat là heartbeat `POST presence state=here` (router.py:1252; vắng = `now - candidate_left_at`, hoặc `now - candidate_seen_at - 60 s` khi mất mạng mà `candidate_seen_at` cũ hơn 150 s); voice là `POST /livekit/runtime/start` (lab.py:337, `_set_candidate_left(left=False)`). Thời gian vắng tối đa được bù là 10 phút (sau đó reaper đã đóng).

### 5.7 API

- `GET /sessions/{id}/evaluation/status` (mới, chủ phiên): `{status, permanent, reason, attempt, nextRetryAt, gradable}`; không lộ `last_error`.
- `POST /sessions/{id}/evaluate`: có report → 200 như cũ. Chưa có → `mark_queued(manual=True)` + `enqueue` → **202** kèm trạng thái. Broker từ chối → chấm đồng bộ như cũ, để "Chấm lại" luôn có tác dụng.
- `GET /sessions/{id}` và danh sách lịch sử thêm `evaluationStatus`.

### 5.8 Cấu hình

```
INTERVIEW_EVALUATION_MAX_ATTEMPTS=4
RABBITMQ_INTERVIEW_EVALUATION_QUEUE=interview-evaluation
```

## 6. Frontend

### 6.1 Trang kết quả `app/(interview-fullscreen)/interview/results/[id]/page.tsx`

Khi `GET /evaluation` 404 và phiên có câu trả lời chấm được, gọi `GET /evaluation/status`:

| Trạng thái | Hiển thị | Hành động |
|---|---|---|
| `PENDING` | "Đang chấm… **Bạn có thể rời trang, hệ thống sẽ báo ở chuông thông báo khi xong.**" + `ProcessStatus` | poll 5 s; `GRADED` → `getEvaluation` |
| `FAILED` tạm thời | "Bộ chấm đang bận, sẽ tự thử lại lúc HH:MM" | tiếp tục poll; nút "Chấm lại ngay" |
| `FAILED` vĩnh viễn | "Chưa chấm được buổi này. Đội ngũ đã được báo." | nút "Chấm lại" |
| `NOT_GRADABLE` | lý do (không có câu trả lời / bản ghi âm không đọc được) | "Bắt đầu buổi mới"; "Chấm lại" chỉ với `unreadable_transcript` |
| `NONE` | gọi `POST /evaluate`; 202 → poll | |

Poll dừng khi tab ẩn, chạy lại khi hiện; sau 10 phút giãn ra 30 s; `PENDING` quá 10 phút hiện thêm nút "Chấm ngay" (POST `/evaluate?inline=1`).

### 6.2 Service, i18n, chuông

- `interviewReport.service.ts`: `getEvaluationStatus`; `evaluateSession` nhận 200 lẫn 202.
- i18n `report.page.*`: `queued`, `canLeave`, `retryAt`, `failedPermanent`, `notGradable.*`.
- `CandidateNotificationBell` đọc `data.link` (`useAdminNotifications.ts:51`); kiểm tra click mở `/interview/results/{id}`; thêm `interview_report` nếu có lọc theo `type`.
- Lịch sử/dashboard (`UserDashboardHome.tsx:268`): nhãn theo `evaluationStatus` ("Đang chấm", "Không chấm được") thay vì "Chưa có điểm".

## 7. Kiểm thử

**Core** (`tests/modules/interviews/evaluator/test_evaluation_job.py`, fake DB như test job memory):

- `mark_queued` không đè `DONE`/`NOT_GRADABLE`, không hồi sinh `permanent` trừ `manual=True`.
- `run_evaluation_job`: DONE + `report_ready` một commit; claim `None` → RETRY không ghi FAILED; `EvaluationServiceError`/`NoGradableTurnsError` → NOT_GRADABLE + thông báo lý do; `EvaluationGradingError` lần 1–3 tạm thời, lần 4 vĩnh viễn + thông báo; 401 → vĩnh viễn ngay.
- Thông báo không trùng khi job chạy hai lần.
- Reconciler: grace, cửa sổ 6 giờ, không có gì để chấm, hết lease, `dispatch_exhausted`, không đẩy lại `attempts_exhausted`, compare-and-set.
- `schedule_evaluation` ở 4 chỗ đóng phiên; broker lỗi không hỏng việc đóng.
- `after_report` được gọi đúng một lần cả hai đường.
- Router: `/evaluation/status` chỉ chủ phiên, không có `last_error`; `POST /evaluate` 202 / đồng bộ khi broker lỗi; `evaluationStatus` trong lịch sử.
- Celery task: ánh xạ retry và lỗi vĩnh viễn.
- Reaper: 10 phút; gọi schedule với id đã đóng.
- `pipeline_board`: `NOT_GRADABLE` không là `grading_failed`.

**Frontend** (vitest): reducer trang kết quả cho 5 trạng thái; dừng poll khi tab ẩn.

**Docker thật:**

1. Kết thúc buổi voice rồi đóng tab ngay → trong 3 phút có thông báo, click mở báo cáo.
2. Rời phòng giữa chừng, không quay lại → sau 10 phút phiên đóng `CANDIDATE_LEFT`, được chấm, có thông báo. Trong 10 phút không có `ai_call_logs` mới.
3. Tắt `worker-interview` khi job `PROCESSING`, bật lại → job được giao lại hoặc reconciler nhặt; một report, một thông báo.
4. `LLM_API_KEY` sai → 401 vĩnh viễn ngay, thông báo ứng viên + admin, không vòng lặp.
5. Dừng RabbitMQ khi phiên đóng → job `QUEUED`; bật lại → reconciler đẩy, `DONE`.
6. Phiên chỉ có WARM_UP → `NOT_GRADABLE` ngay, không gọi LLM, có thông báo.

Theo dõi số lần gọi LLM mỗi phiên ở 3 và 5: không chấm hai lần.

## 8. Thứ tự triển khai

| Bước | Nội dung |
|---|---|
| 0 | ✅ sửa lỗi logic chấm điểm (mục 2) |
| 1 | migration; `jobs/retry_policy.py`; `evaluation_job.py` (state, run, notify); unit test |
| 2 | Celery task, queue, `worker-interview`; `after_report`; hook `on_done` |
| 3 | `schedule_evaluation` ở 4 chỗ; reaper 10 phút; reconciler + script ops |
| 4 | API status, `POST /evaluate` 202, `evaluationStatus` trong lịch sử; `pipeline_board` |
| 5 | Frontend: poll, trạng thái, i18n, chuông, lịch sử |
| 6 | 6 kịch bản Docker; cập nhật `ARCHITECTURE.md` |

## 9. Rủi ro

- **Chấm trùng**: claim lease + advisory lock + `already_evaluated`. Ứng viên bấm "Chấm lại" khi worker đang chấm → claim `None` → 202 "đang chấm".
- **Lỗi cố định bị thử lại tốn tiền**: tối đa 4 lần thử; reconciler không đẩy lại job `attempts_exhausted`.
- **Worker không chạy**: job `QUEUED`; trang hiện "Chấm ngay" sau 10 phút; `pipeline_health` cảnh báo `QUEUED` quá 5 phút.
- **Thông báo đến khi ứng viên vẫn ở trang**: chấp nhận, chỉ là một mục trong chuông.
