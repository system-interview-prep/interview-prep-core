# Kế hoạch: chấm điểm buổi phỏng vấn dưới nền (worker) và thông báo khi xong

Trạng thái: **kế hoạch, chưa triển khai**. Nhánh đề xuất: `feat/background-evaluation`, tách từ `feat/vision-confidence`.

## 1. Vấn đề

Hiện tại báo cáo chỉ được chấm khi **trang kết quả gọi `POST /sessions/{id}/evaluate`**. Request đó chạy đồng bộ, mất 30 s đến 3 phút (router.py:1327 → `graph/runtime.py` `score` → `evaluate_closed_session`). Ngoài ra admin có thể bấm chấm lại (`admin_actions.py:150`).

Hệ quả:

- Ứng viên đóng tab trong lúc chấm thì request vẫn chạy trên API. Nếu nó lỗi, không ai biết và không có gì thử lại.
- Lỗi tạm thời (LLM quá tải, timeout) được hiện thành màn "Bộ chấm điểm đang bận". Ứng viên phải tự bấm "Chấm lại".
- Phiên bị đóng bởi reaper (ứng viên bỏ đi, hết giờ) sẽ không bao giờ được chấm, trừ khi ứng viên mở lại trang kết quả.
- Bảng `interview_evaluation_jobs` có ghi `FAILED`, nhưng chỉ admin thấy. Không có cơ chế thử lại và không có thông báo.

## 2. Mục tiêu và phạm vi

**Mục tiêu**

1. Mọi phiên `CLOSED` có câu trả lời chấm được sẽ được chấm trên worker, dù ứng viên còn ở trang hay không.
2. Lỗi tạm thời được tự thử lại với backoff, có giới hạn số lần. Lỗi lặp lại được dừng hẳn và báo admin.
3. Chấm xong thì có thông báo ở chuông thông báo của ứng viên, kèm link đến báo cáo. Nếu thất bại hẳn cũng có thông báo.
4. Trang kết quả chỉ chờ (poll trạng thái), không tự gọi chấm. Nút "Chấm lại" vẫn còn.

**Không làm trong đợt này**

- Email hoặc push notification. Chỉ dùng thông báo trong app (bảng `notifications`).
- Đổi logic chấm điểm.
- Backfill các phiên cũ. Reconciler chỉ quét trong một cửa sổ ngắn (xem mục 5.4).

## 3. Kiến trúc tổng quan

```
phiên đóng ──► schedule_evaluation(sid) ──► job QUEUED (DB, commit) ──► send_task
 (chat / voice / reaper)                                                   │
                                                                           ▼
                       Celery worker "interview" ──► run_evaluation_job(sid, attempt)
                                                     ├─ evaluate_closed_session  (giữ nguyên)
                                                     ├─ after_report: question suggestions + memory job
                                                     ├─ DONE + notify_user "report_ready"  (cùng 1 transaction)
                                                     ├─ lỗi tạm thời  → FAILED transient → self.retry(backoff)
                                                     └─ lỗi vĩnh viễn → FAILED permanent → notify_user "report_failed" + admin

reconciler (API, mỗi 60 s) ──► phiên CLOSED chưa có report/job, hoặc job kẹt ──► dispatch lại
trang kết quả ──► GET /evaluation (404) ──► GET /evaluation/status, poll 5 s ──► hiện báo cáo
```

Làm theo đúng mẫu của job trích xuất memory, đã chạy thật trên RabbitMQ:

- mỗi lần chuyển trạng thái là một câu SQL có guard;
- ghi `QUEUED` và commit **trước** khi gọi `send_task`;
- dùng advisory lock theo session;
- Celery chạy với acks late và reject khi worker chết;
- có reconciler định kỳ.

Tham khảo [memory/extraction_job.py](memory/extraction_job.py) và [src/workers/tasks/interview_memory.py](../../workers/tasks/interview_memory.py).

## 4. Trạng thái job (PostgreSQL)

Dùng lại bảng `interview_evaluation_jobs` thay vì lưu vào `metadata`, vì các màn admin đã đọc bảng này:

- `admin_actions.py`
- `pipeline_board.py`
- `pipeline_health.py`
- `pipeline_view.py`

**Migration mới `0xxx_evaluation_job_background`:**

| Thay đổi | Mục đích |
|---|---|
| CHECK `status` thêm `'QUEUED'` | đã đẩy đi, chưa có worker nhận |
| `permanent BOOLEAN NOT NULL DEFAULT false` | không thử lại nữa |
| `failure_reason VARCHAR(32)` | `transient`, `grading_failed`, `nothing_to_grade`, `attempts_exhausted`, `dispatch_exhausted` |
| `dispatch_count INTEGER NOT NULL DEFAULT 0` | giới hạn số lần reconciler đẩy lại |
| `next_retry_at TIMESTAMPTZ NULL` | để trang kết quả hiện "thử lại lúc …" |
| `notified_at TIMESTAMPTZ NULL` | dùng cho kiểm tra vận hành; khoá chống trùng thật nằm ở `dedupe_key` |
| index `(status, updated_at)` | cho reconciler |

`attempt_count` hiện có `CHECK > 0` và mặc định là 1. Khi đẩy job, `attempt_count` giữ nguyên; nó chỉ tăng khi claim, đúng như code hiện tại.

**Các trạng thái và cách chuyển:**

| Từ | Sang | Ai làm | Guard |
|---|---|---|---|
| (chưa có), `FAILED` không vĩnh viễn | `QUEUED` | `schedule_evaluation`, reconciler | không đè `DONE`; không hồi sinh job `permanent`, trừ khi là chấm lại thủ công |
| `QUEUED`, `FAILED`, `PROCESSING` hết lease | `PROCESSING` | claim trong `evaluate_closed_session` (giữ nguyên câu `INSERT … ON CONFLICT`, thêm `QUEUED` vào WHERE) | lease 10 phút |
| `PROCESSING` | `DONE` | `evaluate_closed_session` | cùng transaction ghi report và `notify_user` |
| `PROCESSING` | `FAILED` (`permanent` true hoặc false) | worker | không đè `DONE` |

**Chấm lại thủ công** (ứng viên bấm nút, hoặc admin) được phép hồi sinh job `permanent`: đặt lại `permanent=false` và `dispatch_count=0`. Ứng viên bị giới hạn bởi `interview_rate_limiter` đang có.

## 5. Backend

### 5.1 Module mới `agents/evaluator/evaluation_job.py`

Viết theo cấu trúc của `extraction_job.py`:

- **`mark_queued(db, sid, *, reason, manual=False)`**: một câu UPSERT có guard, rồi commit. Trả `None` nếu job đã `DONE` hoặc đã `permanent` (khi không phải chấm lại thủ công).
- **`enqueue_evaluation(sid) -> bool`**: gọi `celery_app.send_task(EVALUATE_TASK_NAME, …)`. Lỗi broker thì trả `False`.
- **`schedule_evaluation(db, sid, *, reason)`**: kiểm tra phiên có gì để chấm (mục 5.2), gọi `mark_queued`, rồi `enqueue`. Nếu broker từ chối thì để reconciler xử lý, **không** chạy chấm ngay trong request.
- **`run_evaluation_job(db, sid, *, attempt, max_attempts)`**: gọi `evaluate_closed_session` rồi phân loại lỗi:

  | Lỗi | Phân loại | Kết quả |
  |---|---|---|
  | `EvaluationServiceError`, `NoGradableTurnsError` | vĩnh viễn | `nothing_to_grade` hoặc `grading_failed` |
  | `EvaluationGradingError("Báo cáo đang được tổng hợp")` (claim trả `None`) | **không phải lỗi** | `RETRY` sau 60 s, vì đã có worker hoặc request khác đang chấm |
  | `EvaluationGradingError` "Không chấm được lượt N" | tạm thời | thử lại cho đến `max_attempts`, sau đó vĩnh viễn với lý do `attempts_exhausted` |
  | lỗi LLM hoặc mạng | qua `classify()` dùng chung | như job memory |

  Lỗi "Không chấm được lượt N" vừa có thể do LLM đang sập, vừa có thể do bug cố định như lỗi NO_ATTEMPT đã sửa. Vì không phân biệt được, ta cho nó một số lần thử có hạn rồi dừng và báo admin. Đây đúng là trường hợp cần dừng lại.
- **`after_report(db, sid, result)`**: tách khỏi `graph/runtime.py` `score` các bước chạy sau khi có report: enqueue question suggestions và `mark_queued`/`enqueue` cho job memory. Cả `score` (API) lẫn worker đều gọi hàm này, để hai đường không lệch nhau.
- **`notify_report_ready(db, sid, user_id)`** và **`notify_report_failed(...)`**: gọi `notify_user` với:
  - `type_="interview_report"`;
  - `dedupe_key="interview-report:{sid}:ready"` hoặc `":failed:{attempt_count}"`;
  - `data={"kind": "report_ready" | "report_failed", "sessionId": sid, "link": f"/interview/results/{sid}"}`.

  `report_ready` phải được ghi **trong cùng transaction với `DONE`**: thêm hook `on_done` vào `evaluate_closed_session` ngay trước `commit` ở dòng 691. Nhờ vậy không thể có thông báo mà không có report, hoặc ngược lại.
- **Báo admin khi thất bại vĩnh viễn**: phát `trace_event("interviewer", "evaluation_job_failed", permanent=True, …)`. Cần kiểm tra `admin_notifier` có tự biến sự kiện này thành thông báo cho admin không; nếu không thì gọi `notify_role(db, "admin", …)`.

Phần dùng chung với `extraction_job.py` gồm `classify`, `retry_delay_seconds` và `_try_lock`. Tách chúng ra `src/modules/interviews/jobs/retry_policy.py` và cho `extraction_job.py` import lại; đây là refactor không đổi hành vi.

### 5.2 Khi nào coi là "có gì để chấm"

Dùng cùng quy tắc trang kết quả đang dùng (`page.tsx` dòng 103–143): có ít nhất một tin nhắn `CANDIDATE_ANSWER` thuộc một lượt không phải `WARM_UP` hoặc `CLOSING`. Viết thành một câu SQL trong `evaluation_job.py`.

- Phiên không có gì để chấm (ví dụ `TECHNICAL_FAILURE` ngay từ đầu) thì **không tạo job và không gửi thông báo**.
- Trường hợp sót lọt vẫn được `evaluate_closed_session` chặn bằng `EvaluationServiceError` ở dòng 402. Khi đó job thành `permanent`, `nothing_to_grade`, và cũng không gửi thông báo.

### 5.3 Celery task `src/workers/tasks/interview_evaluation.py`

- Tên task là `interview.evaluation.grade_session`, chạy trên queue mới **`interview-evaluation`**.
- Ánh xạ kết quả sang Celery giống `interview_memory.py`:
  - `RETRY` dẫn đến `self.retry(countdown=60)`;
  - lỗi tạm thời dẫn đến `self.retry(countdown=retry_delay_seconds(attempt))`;
  - lỗi vĩnh viễn thì task trả về thành công, vì job đã ghi `FAILED` và đã gửi thông báo.
- `max_retries` lấy từ `INTERVIEW_EVALUATION_MAX_ATTEMPTS` (mặc định 4). Với base 30 s, các lần thử cách nhau khoảng 30 s, 1 phút, 2 phút, tổng dưới 5 phút.
- `soft_time_limit=540` và `time_limit=600`, khớp với lease 10 phút.
- Đăng ký task trong `celery_app.py`: thêm vào `include` và route `"interview.evaluation.*": {"queue": settings.rabbitmq_interview_evaluation_queue}`.

**Worker riêng.** Worker hiện có chạy `--concurrency=1` và dùng chung cho CV, JD, matching và memory (docker-compose.yml:140). Một lần chấm 1–3 phút sẽ chặn parse CV. Vì vậy thêm service `worker-interview` trong `docker-compose.yml`:

```yaml
command: ["celery", ..., "worker", "--concurrency=2", "--queues=interview-evaluation"]
```

Service này dùng cùng image và env với worker kia.

### 5.4 Reconciler `reconcile_evaluations`

Chạy trong lifespan của API (`main.py`), cạnh `_memory_reconcile_loop`, mỗi 60 s, có advisory lock cho mỗi lượt quét.

Phiên được chọn khi thoả tất cả các điều kiện sau:

- `status='CLOSED'` và `ended_at` nằm trong 6 giờ gần nhất (cửa sổ ngắn, tránh backfill tốn tiền LLM cho phiên cũ);
- `ended_at` cũ hơn 30 s (cho dispatch thường kịp chạy);
- chưa có `interview_evaluations`;
- có gì để chấm (mục 5.2);
- job thuộc một trong các trường hợp: chưa có; `QUEUED` hoặc `PROCESSING` quá lease; `FAILED` không vĩnh viễn mà `next_retry_at` đã qua.

Mỗi lượt xử lý tối đa 20 phiên, phiên được thử lâu nhất xếp trước. Phiên đã đẩy lại quá `MAX_DISPATCHES` (5) lần thì chuyển `permanent`, lý do `dispatch_exhausted`, rồi gửi thông báo thất bại.

Reconciler là **lưới an toàn duy nhất cho các phiên reaper đóng**. Cũng có thể cho `reap_abandoned_sessions` gọi `schedule_evaluation` với các id nó trả về; xem mục 5.5.

Script vận hành `scripts/ops/reconcile_evaluations.py` có `--hours` và `--dry-run`, giống script của memory.

### 5.5 Nơi gọi `schedule_evaluation`, luôn **sau khi** commit việc đóng phiên

| Nơi đóng phiên | File |
|---|---|
| lượt cuối, agent kết thúc | `session/chat_runtime.py` `_close_session` (dòng 2657) |
| ứng viên bấm kết thúc, hết giờ | `session/chat_runtime.py` `complete_chat_session` (dòng 2951) |
| text runtime | `session/text_runtime.py` (dòng 221) |
| reaper | `session/session_reaper.py`: dùng danh sách id trong `RETURNING id` |

Phòng voice đóng qua các command ở trên, nên không cần sửa thêm. Mỗi lời gọi bọc trong `try/except` và chỉ ghi log khi lỗi: **việc đẩy job không bao giờ được làm hỏng việc đóng phiên**.

### 5.6 API

- **`GET /sessions/{id}/evaluation/status`** (mới, chỉ chủ phiên gọi được). Trả về:

  ```json
  {"status": "NONE|QUEUED|PROCESSING|DONE|FAILED",
   "permanent": false, "reason": null, "attempt": 2,
   "nextRetryAt": "...", "gradable": true}
  ```

  Không lộ `last_error` cho ứng viên.
- **`POST /sessions/{id}/evaluate`** chạy theo cờ `INTERVIEW_EVALUATION_BACKGROUND`:
  - **cờ bật**: nếu đã có report thì trả 200 kèm report như hiện nay. Nếu chưa, gọi `mark_queued(manual=True)` và `enqueue`, rồi trả **202** kèm trạng thái. Nếu broker từ chối thì chạy chấm đồng bộ như hiện nay, để nút "Chấm lại" luôn có tác dụng.
  - **cờ tắt**: giữ nguyên hành vi đồng bộ hiện tại.
- `GET /sessions/{id}/evaluation` không đổi.

### 5.7 Cấu hình (`.env.example`, `core/config.py`)

```
INTERVIEW_EVALUATION_BACKGROUND=0          # bật chấm nền
INTERVIEW_EVALUATION_MAX_ATTEMPTS=4
RABBITMQ_INTERVIEW_EVALUATION_QUEUE=interview-evaluation
```

## 6. Frontend

### 6.1 Trang kết quả `app/(interview-fullscreen)/interview/results/[id]/page.tsx`

Khi `GET /evaluation` trả 404 và phiên có câu trả lời chấm được, gọi `GET /evaluation/status` rồi xử lý theo trạng thái:

| Trạng thái | Hiển thị | Hành động |
|---|---|---|
| `QUEUED`, `PROCESSING` | "Đang chấm buổi phỏng vấn… **Bạn có thể rời trang, hệ thống sẽ báo trong chuông thông báo khi xong.**" Giữ `ProcessStatus` | poll 5 s; khi thấy `DONE` thì gọi `getEvaluation` |
| `FAILED`, không vĩnh viễn | "Bộ chấm đang bận, hệ thống sẽ tự thử lại lúc HH:MM" | tiếp tục poll; vẫn có nút "Chấm lại ngay" |
| `FAILED`, vĩnh viễn | "Chưa chấm được buổi này. Đội ngũ đã được báo." | nút "Chấm lại" (POST /evaluate) |
| `NONE` (phiên cũ, hoặc cờ tắt) | như hiện nay | gọi `POST /evaluate`; nếu nhận 202 thì chuyển sang poll |

Thêm hai quy tắc cho việc poll:

- dừng poll khi tab ẩn (`visibilitychange`), và poll lại ngay khi tab hiện lại;
- sau 10 phút thì giãn ra 30 s một lần.

### 6.2 Service và i18n

- `interviewReport.service.ts`: thêm `getEvaluationStatus(sessionId)`. Sửa `evaluateSession` để nhận cả 200 (có report) lẫn 202 (có trạng thái).
- i18n `report.page.*`: thêm các key `queued`, `canLeave`, `retryAt`, `failedPermanent`.

### 6.3 Chuông thông báo

- `CandidateNotificationBell` đã đọc `data.link` (`useAdminNotifications.ts:51`). Cần kiểm tra click điều hướng được đến `/interview/results/{id}`; nếu có lọc theo `type` thì thêm `interview_report`.
- Lịch sử phỏng vấn và dashboard (`UserDashboardHome.tsx:268`): phiên đang chấm hiện nhãn "Đang chấm" thay vì "Chưa có điểm". Phần này tuỳ chọn, làm nếu còn thời gian.

## 7. Kiểm thử

**Unit, core** (`tests/modules/interviews/evaluator/test_evaluation_job.py`), dùng fake DB như test của job memory:

- `mark_queued` không đè `DONE` và không hồi sinh `permanent`, trừ khi `manual=True`.
- `run_evaluation_job`:
  - thành công: `DONE` và `report_ready` nằm trong một commit;
  - claim trả `None`: `RETRY`, không ghi `FAILED`;
  - `EvaluationServiceError`: vĩnh viễn, không gửi thông báo;
  - `EvaluationGradingError`: lần 1 đến 3 là tạm thời và raise; lần 4 là vĩnh viễn, gửi thông báo thất bại và phát sự kiện cho admin.
- Thông báo không bị trùng khi job chạy hai lần (`dedupe_key`).
- Reconciler:
  - bỏ qua phiên trong thời gian grace;
  - bỏ qua phiên ngoài cửa sổ 6 giờ;
  - bỏ qua phiên không có gì để chấm;
  - đẩy lại job hết lease;
  - chuyển `dispatch_exhausted` đúng lúc;
  - compare-and-set khi bị tranh chấp.
- Gọi `schedule_evaluation` ở cả 4 chỗ đóng phiên; broker lỗi không làm hỏng việc đóng phiên.
- `score` qua API và qua worker cùng gọi `after_report`, nên question suggestions và job memory chỉ được đẩy một lần.
- Router:
  - `/evaluation/status` chỉ chủ phiên gọi được, không có `last_error`;
  - `POST /evaluate` trả 202 khi cờ bật, đồng bộ khi cờ tắt, đồng bộ khi broker lỗi.
- Test Celery task: ánh xạ retry và lỗi vĩnh viễn, như `test_interview_memory_task`.

**Frontend** (vitest):

- reducer trạng thái của trang kết quả: poll dẫn đến DONE, FAILED tạm thời, FAILED vĩnh viễn, và NONE rồi 202;
- dừng poll khi tab ẩn.

**Chạy thật trong Docker**, cờ bật:

1. Kết thúc một buổi voice rồi đóng tab ngay. Trong vòng 3 phút phải có thông báo ở chuông, click vào mở được báo cáo.
2. Rời phòng giữa chừng để reaper đóng phiên sau 5 phút. Phiên phải được chấm và có thông báo.
3. Tắt container `worker-interview` khi job đang `PROCESSING`, rồi bật lại. Job phải được giao lại hoặc reconciler nhặt lại, và vẫn chỉ có một report và một thông báo.
4. Tạm đổi `LLM_API_KEY` thành key sai. Lỗi 401 phải thành vĩnh viễn ngay, gửi thông báo thất bại cho ứng viên và admin, không có vòng lặp thử lại.
5. Dừng RabbitMQ khi phiên đóng. Job phải ở `QUEUED`; bật broker lại thì reconciler đẩy đi và job thành `DONE`.

Theo dõi chi phí: đếm số lần gọi LLM cho mỗi phiên trong các kịch bản 3 và 5. Không được chấm hai lần.

## 8. Thứ tự triển khai

| Bước | Nội dung | Ước lượng |
|---|---|---|
| 1 | Migration; tách `jobs/retry_policy.py`; `evaluation_job.py` gồm state, run, notify; unit test | 1 ngày |
| 2 | Celery task, queue và service `worker-interview`; `after_report`; hook `on_done` trong `evaluate_closed_session` | 0,5 ngày |
| 3 | `schedule_evaluation` ở 4 chỗ đóng phiên; reconciler và script ops | 0,5 ngày |
| 4 | API `/evaluation/status`; `POST /evaluate` theo cờ | 0,5 ngày |
| 5 | Frontend: poll, các trạng thái, i18n, kiểm tra chuông thông báo | 0,5–1 ngày |
| 6 | Chạy 5 kịch bản thật trong Docker; cập nhật `ARCHITECTURE.md` | 0,5 ngày |

Bật cờ `INTERVIEW_EVALUATION_BACKGROUND=1` trên môi trường dev sau bước 6. Cờ tắt thì hệ thống chạy y như hiện nay.

## 9. Rủi ro

- **Chấm trùng, tốn tiền gấp đôi**: đã có ba lớp chặn.
  1. Claim lease trong `evaluate_closed_session` vẫn giữ nguyên.
  2. Advisory lock.
  3. Câu kiểm tra `already_evaluated` ở dòng 196.

  Rủi ro còn lại: ứng viên đang ở trang và bấm "Chấm lại" đúng lúc worker đang chấm. Khi đó claim trả `None`, API trả 202 "đang chấm", và không có lần chấm thứ hai.
- **Lỗi cố định bị thử lại tốn tiền**: tối đa 4 lần thử, sau đó tối đa 5 lần reconciler đẩy lại, mỗi lần đều bị giới hạn. Nếu cần chặt hơn, khi reconciler gặp job đã `attempts_exhausted` thì không đẩy lại nữa. **Đề xuất làm vậy**: reconciler chỉ đẩy lại job hết lease hoặc chưa từng được đẩy, không đẩy lại job đã `FAILED` sau đủ số lần thử.
- **Worker không chạy** (dev quên bật `worker-interview`): job nằm ở `QUEUED`. Trang kết quả hiện "đang chấm" mãi. Cách giảm thiểu:
  - sau 10 phút ở `QUEUED`, trang hiện nút "Chấm ngay", gọi POST `/evaluate?inline=1`;
  - admin `pipeline_health` cảnh báo số job `QUEUED` quá 5 phút.
- **Thông báo đến khi ứng viên vẫn đang ở trang**: chấp nhận được, vì đây chỉ là một mục trong chuông thông báo.

## 10. Câu hỏi cần chốt trước khi làm

1. **Worker riêng `worker-interview`** (đề xuất), hay dùng chung worker hiện có (chặn CV)?
2. **Thông báo khi thất bại hẳn** gửi cho ứng viên ("Chưa chấm được, bạn có thể bấm chấm lại") và admin (đề xuất), hay chỉ cho admin?
3. **Phiên do reaper đóng** (ứng viên bỏ đi giữa chừng) có chấm và thông báo không? Đề xuất là có, nếu phiên có câu trả lời chấm được.
4. **Migration** thêm cột vào `interview_evaluation_jobs` (đề xuất), hay lưu trạng thái trong `metadata` như job memory để tránh migration?
