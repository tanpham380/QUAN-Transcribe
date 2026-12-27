# Production CPU & GPU: đối chiếu kiến trúc và lộ trình

Báo cáo này đối chiếu cơ chế của repo với vLLM, SGLang, speaches và sherpa-onnx, rồi đề
xuất lộ trình Production chia P0/P1/P2 cho cả CPU và GPU. Đọc cùng `docs/rules/engine.md`
(bất biến scheduler) và `docs/research/vllm-embedding-gemma2.md` (hình dạng graph và cửa sổ).

## 0. Kết luận và hướng đã chốt

Hướng đã chốt: một kiến trúc thống nhất Go + ONNX Runtime cho cả CPU và GPU, không tách Python
sidecar. CPU dùng ORT CPU (INT8 ở P1); GPU dùng ORT CUDA EP ngay ở P0, tiến lên Mixed Precision
+ Bucketing ở P1 và TensorRT EP ở P2.

Đã làm: graph ONNX FP32 export và parity xanh trên noise và audio thật; `Stream`/`StreamChunks`
đã nối vào graph; chọn provider qua `ONNX_PROVIDER` (cpu/cuda/tensorrt) và rơi về `DEVICE=cuda`;
hai ảnh Docker CPU (`latest-onnx`) và CUDA (`latest-gpu-onnx`). Còn thiếu để lên Production:
gộp chéo các phiên live, chồng lớp CPU/GPU trong lúc forward, cache state thay vì recompute cửa
sổ, warmup + metrics RTF/latency, và bộ benchmark chuẩn.

## 1. Xác minh lại (không chấp nhận "xanh giả")

Parity cũ chạy trên noise nên cửa sổ in ra 0 token; phép khớp argmax là vô nghĩa. Đã đổi sang
audio tiếng Việt thật (`samples/sales-call-72s.mp3`, 12 s đầu) và in text giải mã thực tế.

Audio thật: `samples/sales-call-72s.mp3`, toàn bộ 72 s. Parity 5/5 xanh.

| Cửa sổ | Số token | WER so với full | logit rel (chunk mới nhất) | argmax khớp |
|---|---|---|---|---|
| full | 258 | - | - | - |
| 10 chunk | ~10 | 0.9690 | 0.1423 | 1.0000 |
| 15 chunk | ~16 | 0.9380 | 0.1838 | 1.0000 |

Cửa sổ chỉ thấy phần đuôi (10 chunk ~4.8 s, 15 chunk ~7.2 s) nên WER so với bản full cao là
đúng: nó không nhìn thấy phần đầu. Chunk mới nhất khớp argmax 1.0 ở cả hai, nên với live (chỉ
phát chunk mới nhất mỗi bước) cửa sổ 10 chunk là đủ.

Con số logit_rel của 15 chunk (0.184) cao hơn 10 chunk (0.142) không phải hồi quy: graph offline
có reader attention toàn cục, nên cắt cửa sổ làm đổi ngữ cảnh trái của chunk mới nhất và
logit_rel là max-abs trên 12 frame chia span, bị chi phối bởi một frame duy nhất nên nó dao động
phi đơn điệu theo độ dài cửa sổ. Phép đo đáng tin là argmax agreement (1.0) và WER, không phải
max-abs.

Reader conv: `pos_conv` (kernel 15, groups=d) chạy **một lần** trước 6 block
(`quan_transcribe/model.py:146-152`), không phải 6 lần. Cache state của nó là 14 x 768, đã sửa
trong `vllm-embedding-gemma2.md`. Receptive field của chunk mới nhất: attention 8 chunk trái,
cộng halo conv 14 frame, tổng 110 frame trái; cửa sổ thực dụng left+2 = 10 chunk.

## 2. Bảng đối chiếu cơ chế

Cột: Cơ chế | Nguồn | Trạng thái hiện tại | Cách áp dụng Production (CPU & GPU).

### 2.1 Từ vLLM

| Cơ chế | Nguồn | Trạng thái hiện tại | Cách áp dụng |
|---|---|---|---|
| Continuous batching nhiều phiên live | vLLM scheduler | Bulk gộp theo decode signature; mỗi phiên live là một interactive request riêng, không gộp chéo | Gộp các phiên live cùng signature vào một forward chiều dọc; thêm hàng đợi chờ gộp có timeout |
| Paged/pooled memory | vLLM PagedAttention | Đã có paged pool trang 16000 mẫu, hot path không cấp phát | Giữ; thêm trang cho state cache khi chuyển sang stateful |
| Priority + backpressure | vLLM preemption | Đã có interactive/bulk, 503 + Retry-After kẹp 1..30 s | Giữ; đo queue-wait histogram |
| CUDA Graph theo shape bucket | vLLM | Chưa | GPU: capture graph theo bucket độ dài cố định để tránh re-capture mỗi batch |
| Prometheus TTFT/first-partial/RTF/queue | vLLM metrics | Một phần: queue-time, preemption, pool trên /metrics | Thêm TTFT, first-partial latency, RTF và histogram độ trễ hàng đợi |

### 2.2 Từ SGLang

| Cơ chế | Nguồn | Trạng thái hiện tại | Cách áp dụng |
|---|---|---|---|
| Overlap CPU/GPU scheduling | SGLang | Scheduler tuần tự: VAD, resample, KenLM chạy trước/sau forward | Chạy VAD/resample/KenLM song song trong lúc GPU forward; tách vòng decode khỏi vòng tiền xử lý |
| Prefix/state caching | SGLang radix cache | Chưa; live dùng windowed recompute 10 chunk | Stateful Conv + K/V cache ~1.6 MB/phiên thay vì recompute; reset khi ngắt kết nối |

### 2.3 Từ speaches

| Cơ chế | Nguồn | Trạng thái hiện tại | Cách áp dụng |
|---|---|---|---|
| Silero VAD v5, cắt file >30 s | speaches | Đã có VAD silero, chưa cắt file dài tự động | Nâng v5; tự cắt file >30 s thành đoạn và gộp transcript |
| Giải mã đa định dạng an toàn | speaches | Đã có internal/formats cho nhiều dạng | Giữ; thêm fuzz test định dạng lỗi |
| Chuẩn OpenAI API | speaches | Có /v1/audio/transcriptions và WS stream; thiếu /v1/realtime | Thêm /v1/realtime tương thích OpenAI поверх WS hiện có |
| Word timestamps | speaches | Có cờ timestamp_granularities nhưng chưa trả về mảng timestamp | Hoàn thiện: trả segment/word timestamp từ CTC frame |
| Tách Docker cpu vs cuda | speaches | Có Dockerfile.cpu, Dockerfile, Dockerfile.onnx | Đặt tag rõ :latest-cpu và :latest-cuda; onnx dùng chung runtime |
| Lifecycle/warmup | speaches | Có PRELOAD để nạp model trước khi nhận request | Giữ; thêm warmup forward nhỏ trong /readyz trước khi báo sẵn sàng |

### 2.4 Từ sherpa-onnx / ONNX Runtime

| Cơ chế | Nguồn | Trạng thái hiện tại | Cách áp dụng |
|---|---|---|---|
| INT8 cho lớp Linear trên CPU | sherpa-onnx | Chưa; graph là FP32 | Quant INT8 các Linear (tận dụng use_clipped_linears); giữ LogMel/Conv/Attention FP32 |
| Multi-session worker pool trên CPU | sherpa-onnx | Một session duy nhất, nghẽn trên nhiều nhân | N session × IntraOpNumThreads theo số core; chia batch theo session |
| CUDA EP + IOBinding/arena | sherpa-onnx | Chưa | GPU: bật CUDA EP, dùng IOBinding và memory arena để bỏ copy |
| TensorRT EP | sherpa-onnx | Chưa | GPU: xuất thêm engine TensorRT cho batch cố định |
| Mixed precision FP16/BF16 | sherpa-onnx | Chưa; toàn bộ FP32 để tránh tràn -1e9 | GPU: FP16/BF16 cho Linear/Conv, khóa LogMel/Attention/Softmax ở FP32 |
| Length bucketing cố định | sherpa-onnx | Một phần qua coalescing theo signature | Bucket độ dài cố định để CUDA graph và batch đều shape |

## 3. Lộ trình Production

### P0 (bắt buộc trước go-live)

- [x] `Stream`/`StreamChunks` nối vào graph ONNX thật (một forward, greedy theo từng chunk).
- [x] Chọn provider trong `onnx.go`: `ONNX_PROVIDER` cpu/cuda/tensorrt, rơi về `DEVICE=cuda`.
- [x] Tách Docker CPU (`latest-onnx`) và CUDA (`latest-gpu-onnx`).
- [ ] Warmup forward khi khởi động để `/ready` phản ánh đúng và request đầu không chậm.
- [ ] Metrics RTF và latency trên `/metrics`.
- [ ] Graceful drain WebSocket: đóng nhận audio mới, chờ các phiên hiện tại kết thúc trong
  SHUTDOWN_DRAIN_SECONDS rồi mới thoát.
- [ ] Soak test chống rò rỉ bộ nhớ CGo: chạy 24 h với N phiên live, đo RSS và số tensor còn sống.
- [ ] Bộ benchmark chuẩn (mục 4) chạy xanh trên CPU và GPU trước khi gắn cờ go-live.

### P1 (tối ưu tốc độ và chi phí)

- CPU: INT8 cho các lớp Linear (tận dụng `use_clipped_linears`) + multi-session worker pool.
- GPU: Mixed Precision FP16/BF16 (giữ LogMel/Attention/Softmax FP32) + length bucketing cố định.
- Gộp chéo các phiên live cùng signature (continuous batching chiều dọc).
- Chồng lớp CPU/GPU: tiền xử lý và KenLM chạy song song với forward.
- Stateful Conv + K/V cache cho live tải cao, thay windowed recompute.

### P2 (mở rộng và vận hành)

- TensorRT EP cho batch cố định trên GPU.
- /v1/realtime tương thích OpenAI và word timestamps đầy đủ.
- Auto-scaling theo hàng đợi: thêm replica khi queue-wait vượt ngưỡng.
- Bật VAD v5 và cắt file dài tự động như mặc định cho file upload.

## 4. Bộ benchmark chuẩn

Chỉ số đo: TTFT (thời gian đến partial đầu tiên), RTF (thời gian giải mã / thời lượng audio),
p50/p95 độ trễ hàng đợi, throughput (giây audio / giây tường minh), RSS và số tensor CGo còn
sống, WER trên tập chuẩn.

Kịch bản: (a) một file 30 s buffered; (b) 8 phiên live đồng thời, mỗi phiên đẩy 480 ms mỗi
0.48 s; (c) burst 64 request bulk; (d) soak 24 h với (b). Chạy cả CPU (multi-session) và GPU
(CUDA EP), ghi lại bảng số và so với ngưỡng P0.