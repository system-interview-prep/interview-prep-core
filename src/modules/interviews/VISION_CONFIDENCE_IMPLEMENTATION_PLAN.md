# Kế hoạch triển khai phân tích tự tin thể hiện qua camera

**Trạng thái:** Đã triển khai giai đoạn B + D sau feature flag (chưa có TCN); xem mục 8  
**Phạm vi:** Phỏng vấn luyện tập có camera; phản hồi cho chính ứng viên  
**Tên điểm hiển thị:** Tự tin thể hiện qua hình ảnh (ước lượng từ tín hiệu camera)

## 1. Mục tiêu và giới hạn

Phân tích tín hiệu nhìn thấy được khi ứng viên luyện phỏng vấn: có người trong khung hình, hướng nhìn gần camera, tín hiệu cười và mẫu chuyển động theo thời gian. Trả điểm cùng bằng chứng và gợi ý luyện tập.

Điểm này không khẳng định trạng thái tâm lý thật, tính cách, sự trung thực hay năng lực nghề nghiệp. Không dùng điểm camera để xếp hạng hoặc loại ứng viên trong tuyển dụng. Khi không đủ hình ảnh, trả trạng thái `insufficient_data`; không thay bằng điểm 0.

## 2. Rubric camera v1

### 2.1 Điều kiện hợp lệ và hiện diện

- Trước khi bắt đầu, phát hiện được một khuôn mặt liên tục trong 3 giây và ứng viên xác nhận đã vào vị trí.
- Trong phiên, nếu mất khuôn mặt liên tục 5 giây: nhắc kiểm tra khung hình. Nếu mất 15 giây: tạm dừng phần chấm camera và yêu cầu xác nhận/điều chỉnh. Các ngưỡng này là giá trị khởi đầu, cần tinh chỉnh sau thử nghiệm.
- Chỉ tính điểm khi khuôn mặt hợp lệ trong ít nhất 80% frame thuộc các cửa sổ được chấm và đạt số frame tối thiểu đã cấu hình.
- Mất hình do ánh sáng, thiết bị, quyền camera hoặc lỗi inference không được xem là ứng viên vắng mặt. Ghi riêng `camera_quality` và `presence_status`.

### 2.2 Hướng nhìn về camera — 60% điểm

Ước lượng từ iris/điểm mắt và hướng đầu sau bước hiệu chỉnh ngắn; không đòi hỏi mắt bất động nhìn vào ống kính. Chấm trên frame hợp lệ trong lúc ứng viên trả lời, bỏ các frame bị che mặt hoặc độ tin cậy thấp.

| Điểm thành phần | Tỷ lệ frame hợp lệ hướng gần camera |
|---:|---:|
| 4 | ≥ 70% |
| 3 | 55–69% |
| 2 | 35–54% |
| 1 | 15–34% |
| 0 | < 15% |

Ánh nhìn đi khỏi camera trong lúc suy nghĩ không tự động tạo sự kiện tiêu cực. Kết quả mô tả tỷ lệ quan sát được, ví dụ: “Hướng nhìn gần camera trong 63% thời gian trả lời.”

### 2.3 Tín hiệu cười — 40% điểm

Đo blendshape `mouthSmileLeft` và `mouthSmileRight` sau hiệu chỉnh biểu cảm trung tính của chính người dùng. Một sự kiện cười được ghi khi điểm vượt ngưỡng hiệu chỉnh liên tục ít nhất 0,5 giây. Không thưởng thêm cho việc cười liên tục hoặc cười mạnh.

Đánh giá tối đa ba cửa sổ: chào hỏi/mở đầu, lúc lắng nghe AI ở một số lượt, và kết thúc. Mỗi cửa sổ hợp lệ có sự kiện cười rõ tính một dấu mốc.

| Điểm thành phần | Dấu mốc có tín hiệu cười rõ |
|---:|---:|
| 4 | 3/3 cửa sổ |
| 3 | 2/3 cửa sổ |
| 2 | 1/3 cửa sổ |
| 1 | Có tín hiệu nhưng chỉ thoáng qua hoặc dưới ngưỡng ổn định |
| 0 | Không ghi nhận tín hiệu cười trong cửa sổ hợp lệ |

Không đánh giá cảm xúc hay “nụ cười thật/giả”. Nếu thiếu frame ở một cửa sổ, bỏ cửa sổ đó khỏi mẫu số; nếu còn quá ít cửa sổ thì trả `insufficient_data`.

### 2.4 Công thức và cách báo cáo

```text
camera_confidence_score =
    60 * (gaze_level / 4) +
    40 * (smile_level / 4)
```

Điểm cuối nằm trong khoảng 0–100. Lưu và hiển thị riêng điểm hướng nhìn, điểm tín hiệu cười, tỷ lệ frame hợp lệ và trạng thái dữ liệu. Nhãn “cần luyện thêm / đang hình thành / khá tự tin / thể hiện tốt” chỉ được bật sau khi hiệu chỉnh trên dữ liệu luyện tập; trước đó chỉ hiển thị điểm cùng mô tả quan sát.

## 3. Logic xử lý theo trạng thái phỏng vấn

1. **Chuẩn bị:** xin quyền camera, hiển thị hướng dẫn đặt camera gần vị trí người phỏng vấn, kiểm tra mặt/ánh sáng và hiệu chỉnh hướng nhìn, biểu cảm trung tính.
2. **Ứng viên trả lời:** lấy mẫu MediaPipe ở nhịp khởi đầu 2–4 frame/giây; ưu tiên hướng nhìn, cử chỉ mặt và chuyển động thân trên.
3. **AI đang nói:** lấy mẫu thấp hơn, khởi đầu 1 frame/giây; dùng cho hiện diện và cửa sổ lắng nghe/cười.
4. **Chuyển lượt/mở đầu/kết thúc:** lấy mẫu ngắn ở nhịp đủ để kiểm tra các cửa sổ rubric.
5. **Điều chỉnh thiết bị yếu:** giảm độ phân giải rồi giảm frame rate; bỏ frame cũ nếu inference bận, không xếp hàng làm tăng trễ. Nếu vẫn không đạt, giữ phỏng vấn thoại, báo camera score không đủ dữ liệu và không phạt điểm câu trả lời.
6. **Tổng hợp:** TCN xử lý chuỗi feature có timestamp; Behavior Events tạo sự kiện quan sát được; bộ rubric tính điểm theo cửa sổ. Sự kiện không tự thay đổi điểm nếu chưa có quy tắc rubric tương ứng.

## 4. Kiến trúc kỹ thuật

### Frontend

- Tận dụng camera/WebRTC và trạng thái lượt nói/phát tiếng AI hiện có.
- Chạy MediaPipe trong Web Worker để inference không chặn giao diện; thử GPU delegate rồi CPU/WASM theo khả năng trình duyệt.
- V1 dùng Face Landmarker cho mặt, hướng đầu/điểm mắt và blendshape cười. Chỉ thêm Pose/Hand Landmarker khi rubric cử chỉ thân/tay được chốt; không bật Holistic mặc định vì tăng tải không cần thiết.
- Tạo feature theo frame: timestamp, face-visible, chất lượng phát hiện, góc đầu, gaze estimate, smile scores; feature pose/hand chỉ thêm nếu có tiêu chí được duyệt.
- Điều khiển sample rate theo `candidate_speaking`, `assistant_speaking`, `opening`, `closing`; đặt giới hạn hàng đợi tối đa một frame đang xử lý và một frame mới nhất.

### Backend

- Nhận feature đã chuẩn hóa qua kênh dữ liệu realtime hoặc endpoint nội bộ đã xác thực; không gửi video thô trong luồng mặc định.
- TCN chạy CPU trên chuỗi feature có timestamp, theo cửa sổ thời gian và phiên; giới hạn số thread và xử lý bất đồng bộ để không chặn API/voice runtime.
- Behavior Events áp dụng ngưỡng/thời lượng, làm mượt và chống phát lặp. Ví dụ event: `face_missing`, `gaze_toward_camera_ratio`, `smile_detected`; không tạo nhãn suy diễn như `dishonest`, `anxious`.
- Rubric scorer chỉ dùng feature/event đã được quy định tại mục 2. Mỗi kết quả lưu phiên bản rubric/model để có thể tái lập.

### Hợp đồng dữ liệu dự kiến

```json
{
  "schema_version": 1,
  "session_id": "…",
  "turn_id": "…",
  "timestamp_ms": 0,
  "face_visible": true,
  "detection_quality": 0.0,
  "head_yaw": 0.0,
  "head_pitch": 0.0,
  "gaze_camera_score": 0.0,
  "smile_left": 0.0,
  "smile_right": 0.0,
  "interview_state": "candidate_speaking"
}
```

Đây là schema đề xuất, chưa phải API contract. Không gửi landmark khuôn mặt đầy đủ, face embedding, ảnh/video hoặc transcript vào event store nếu chưa có nhu cầu được duyệt.

## 5. Vị trí file trong hai repo

MediaPipe chạy ở trình duyệt trên local camera track. TCN, Behavior Events và rubric là backend service độc lập trong `interviews/vision/`. Không đặt model vision vào `adapters/video_calls/api/`: đó là đường video API cũ, không phải luồng LiveKit room hiện tại.

```text
interview-prep-frontend/src/features/interview/
|-- components/LiveKitInterviewRoom.tsx       # gắn hook vision vào phòng video
|-- hooks/useLiveKitRoom.ts                   # publish batch feature trên topic riêng
`-- vision/
    |-- useInterviewVision.ts                 # vòng đời, state, điều khiển theo lượt
    |-- vision.worker.ts                      # worker; không block UI
    |-- mediapipeRuntime.ts                   # khởi tạo Face/Pose/Hand tasks
    |-- featureExtractor.ts                    # landmarks/blendshapes -> feature đã chuẩn hóa
    |-- samplePolicy.ts                        # 2-4 fps khi ứng viên nói; giảm khi AI nói
    |-- visionChannel.service.ts               # đóng gói/gửi feature, schema version
    `-- types.ts                               # payload phía frontend

interview-prep-core/src/modules/interviews/
|-- realtime/runtime.py                       # chỉ dispatch topic vision vào service
`-- vision/
    |-- __init__.py
    |-- contracts.py                           # payload và event models
    |-- ingest.py                              # xác thực/thứ tự/timestamp feature
    |-- sequence_buffer.py                     # cửa sổ chuỗi theo session/turn
    |-- causal_tcn.py                           # load/run TCN trên CPU
    |-- behavior_events.py                      # phát hiện sự kiện quan sát được
    |-- confidence_rubric.py                    # rubric 60/40 và dữ liệu hợp lệ
    |-- session_service.py                      # lifecycle, tổng hợp, lưu/xóa
    `-- repository.py                           # persistence của summary/events
```

Điểm tích hợp dự kiến:

- Frontend thêm `useInterviewVision()` vào `LiveKitInterviewRoom`; `useLiveKitRoom` cung cấp hàm gửi batch lên topic `intervia.vision.features`, không gửi ảnh/video.
- Backend bổ sung dispatch topic vision trong `realtime/runtime.py`; handler gọi `interviews/vision/session_service.py`. Không đặt TCN hoặc luật rubric trực tiếp trong worker audio.
- Khi lệnh `score` chạy trong `graph/runtime.py`, đọc `vision_assessment` riêng và trả nó cạnh report câu trả lời. `agents/evaluator/grading.py` tiếp tục chỉ chấm nội dung câu trả lời.
- Artifact trọng số TCN không đặt trong source tree. Dùng model registry/object storage có version; `causal_tcn.py` chỉ chứa loader/inference adapter.
- Nếu cần bảng dữ liệu, migration đặt trong `interview-prep-core/migrations/versions/`; chỉ lưu aggregate score/events tối thiểu theo session.

Test file dự kiến nằm tại `interview-prep-core/tests/modules/interviews/vision/` và `interview-prep-frontend/src/features/interview/vision/__tests__/`.

## 6. Checklist triển khai

### Giai đoạn A — Chốt rubric và dữ liệu

- [ ] Chốt mục đích: phản hồi luyện tập cho chính người dùng; không phải điểm tuyển dụng.
- [ ] Chốt ngưỡng hiện diện, 80% coverage, cửa sổ cười và cách hiệu chỉnh theo người dùng.
- [ ] Viết bộ ví dụ/clip có đồng thuận và gán nhãn riêng cho gaze gần camera, tín hiệu cười, mất mặt và chất lượng hình.
- [ ] Kiểm tra rubric trên nhiều góc camera, ánh sáng, màu da, kính, thiết bị và cách giao tiếp khác nhau.
- [ ] Đặt tiêu chí `insufficient_data`; tuyệt đối không quy dữ liệu thiếu thành điểm 0.

### Giai đoạn B — MediaPipe trên thiết bị

- [ ] Thêm preflight camera và luật chờ mặt ổn định 3 giây.
- [ ] Tạo Worker, khởi tạo Face Landmarker và kiểm tra giải phóng tài nguyên khi kết thúc phiên.
- [ ] Đo thời gian inference, dropped frames, tải CPU/GPU và độ trễ camera trên Android/iPhone/laptop.
- [ ] Thêm bộ điều khiển frame rate theo trạng thái cuộc phỏng vấn và fallback giảm tải.
- [ ] Kiểm tra camera/audio không bị khựng khi inference chạy.

### Giai đoạn C — TCN và Behavior Events

- [ ] Chốt tập feature đầu vào, chuẩn hóa tọa độ/góc và xử lý timestamp thiếu/không đều.
- [ ] Huấn luyện/đánh giá TCN chỉ trên nhãn hành vi quan sát được và dữ liệu đã được phép dùng.
- [ ] Chạy TCN trên CPU, đặt giới hạn thread, queue và timeout; frame cũ được bỏ khi quá hạn.
- [ ] Viết event schema có `start_ms`, `end_ms`, `confidence`, `evidence_count`, `model_version`.
- [ ] Kiểm tra event không phát lặp và không dùng từ ngữ suy diễn tâm lý.

### Giai đoạn D — Scoring, API và UI

- [ ] Triển khai công thức 60/40 và bảng mức điểm thành phần đúng rubric.
- [ ] Trả `score: null` cùng lý do khi thiếu dữ liệu; phân biệt `camera_missing`, `low_quality`, `inference_unavailable`.
- [ ] Hiển thị score, hai thành phần, coverage và ví dụ theo mốc thời gian.
- [ ] Có cảnh báo trước khi bắt đầu và chỉ rõ camera feature phục vụ phản hồi luyện tập.
- [ ] Không để score camera thay đổi score nội dung câu trả lời.

### Giai đoạn E — Đánh giá và phát hành

- [ ] So sánh điểm hệ thống với đánh giá độc lập của người xem theo cùng rubric; báo cáo độ đồng thuận và độ lệch theo nhóm thiết bị/điều kiện.
- [ ] Chạy thử có đồng thuận trên điện thoại cấu hình thấp, điện thoại tầm trung và máy tính.
- [ ] Đo p50/p95 inference, event latency, tỷ lệ frame rơi, coverage, lỗi và mức ảnh hưởng tới audio/video.
- [ ] Đặt ngưỡng phát hành sau khi có baseline voice-only; rollback/disable flag nếu audio/video latency tăng quá ngưỡng sản phẩm.
- [ ] Chỉ lưu score tổng hợp và events tối thiểu; đặt thời hạn xóa, quyền truy cập và cơ chế xóa dữ liệu phiên.
- [ ] Phát hành sau feature flag; theo dõi `insufficient_data`, lỗi camera và phản hồi người dùng.

## 7. Tiêu chí nghiệm thu v1

- Camera hiện diện được yêu cầu trước khi bắt đầu; mất mặt gây nhắc/tạm dừng theo ngưỡng, không tự biến thành confidence score thấp.
- Với dữ liệu hợp lệ, score tái lập được từ hai thành phần 60/40 và rubric version.
- Không lưu video thô hoặc face embedding trong luồng mặc định.
- Voice interview vẫn hoạt động nếu vision inference lỗi; điểm camera chuyển sang `insufficient_data`.
- Chưa công bố nhãn mức điểm cho tới khi rubric được đối chiếu với đánh giá con người và kiểm tra độ lệch.

## 8. Ghi chú triển khai (2026-11-28)

Đã làm giai đoạn B + D; giai đoạn A, C (TCN) và E chưa làm. Những chỗ khác hoặc cụ thể hơn so với các mục trên:

- **Bật/tắt:** worker `INTERVIEW_VISION_ENABLED=1`, frontend `NEXT_PUBLIC_INTERVIEW_VISION_ENABLED=1`. Khi bật, phỏng vấn **video** bắt buộc qua preflight camera: có quyền camera, mặt ổn định 3 giây, ứng viên xác nhận. Phỏng vấn voice không đổi. Nếu bộ phân tích không tải được trên thiết bị, vẫn cho phỏng vấn và điểm camera trả `inference_unavailable`.
- **Nơi tính điểm:** voice worker (một process cho mỗi phòng) giữ buffer và chấm rubric (`vision/session_service.py`). Worker POST bản tóm tắt lên `POST /ai/voice-lab/livekit/runtime/vision` mỗi `INTERVIEW_VISION_FLUSH_SECONDS` giây và một lần cuối khi phòng tắt.
- **Lưu trữ:** không thêm bảng. Bản tóm tắt nằm ở `interview_sessions.metadata.vision_assessment` và được gắn vào report khi đọc (`GET /sessions/{id}/evaluation` và lệnh `score`). Vì vậy bản tóm tắt đến sau khi chấm vẫn hiện, và chấm lại câu trả lời không động tới nó.
- **TCN:** `causal_tcn.py` chỉ là chỗ đặt (identity). Event dùng luật cố định, `model_version = "rules-v1"`.
- **Cửa sổ cười:** *mở đầu* tính từ lúc vào phòng tới lần đầu ứng viên nói (tối đa 60 giây). *Lắng nghe* là mọi frame lúc AI nói sau phần mở đầu. *Kết thúc* tính từ sự kiện `interview.closing` mà worker phát ngay trước câu kết. Khi ứng viên tự bấm kết thúc thì không có cửa sổ kết thúc, cửa sổ này bị loại khỏi mẫu số. Với 2 cửa sổ hợp lệ: 2/2 → mức 4, 1/2 → mức 2.
- **Ngưỡng khởi đầu** (`vision/contracts.py`, `RubricConfig`): frame hợp lệ khi `detection_quality ≥ 0,5`; chấm hướng nhìn cần ≥ 20 frame hợp lệ lúc trả lời; "gần camera" khi `gaze_camera_score ≥ 0,5`, tức nằm trong ±15° yaw, ±12° pitch, ±0,12 iris ngang, ±0,2 iris dọc so với mức hiệu chỉnh. Ngưỡng cười = baseline trung tính + max(0,2; 3·độ lệch), kẹp trong [0,3; 0,85].
- **Lấy mẫu:** 3 fps khi trả lời/mở đầu/kết thúc, 1 fps khi AI nói hoặc rảnh. Thiết bị chậm: khung 480 → 320 px, rồi giảm nhịp còn ~1,7 fps. Mỗi lúc chỉ một frame đang xử lý; frame đến khi worker còn bận thì bỏ.
- **Tài nguyên MediaPipe:** WASM lấy từ jsDelivr, model lấy từ Google Storage (đổi được bằng `NEXT_PUBLIC_VISION_WASM_BASE`, `NEXT_PUBLIC_VISION_MODEL_URL`). Tự host thì tránh lộ IP người dùng cho bên thứ ba.

## 9. Tài liệu tham khảo kỹ thuật

- [MediaPipe Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker)
- [MediaPipe Pose Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker)
- [MediaPipe Hand Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker)
