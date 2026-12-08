# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

| Thành viên | MSSV | Phụ trách |
|---|---|---|
| Nguyễn Hữu Thịnh | 2A202603726 | Người 1: chuẩn bị môi trường, Task 1 — KV calculator và Task 4 — Open-loop sweep |
| Phạm Tuấn Anh | 2A202603503 | Người 2: Task 2 — Thứ tự prompt, Task 3 — Quant ladder và gate; kiểm tra chéo báo cáo |

Nhóm: DanEmcuaAnhTrong · Máy: AMD Ryzen 5 5500U (6 nhân / 12 luồng, Radeon Graphics + GeForce GTX 1650 4 GB), RAM 15.34 GiB, Windows 11 AMD64, Python 3.13.17 · Engine + phiên bản: llama.cpp b12977 (commit 1579b0254, CPU AVX2 backend, llama-server)
Model: Qwen3-1.7B (`--tier 8gb`: Q4_K_M + Q8_0; dùng cỡ 1.7B thay cho 8B do RAM khả dụng và VRAM 4 GB hạn chế) · Ngày đo: 08/12/2026

## Khuyến nghị

Về chất lượng, chọn **`Qwen3-1.7B-Q8_0.gguf`** với `llama-server` (`llama.cpp b12977`, backend CPU AVX2): đây là bản duy nhất qua hai cửa bắt buộc của lab (`mean KLD = 0,002389 ≤ 0,05`, `same-top = 96,716% ≥ 90%`, tiếng Việt `22/30`). Q4_K_M nhanh hơn nhưng trượt same-top (`89,657% < 90%`). Đặt khối `system + luật + 18 tool` cố định ở đầu prompt: Task 2 trên **Q4_K_M** đo A có TTFT trung vị thấp hơn B `16,37 lần`; sweep Q8_0 cũng sử dụng bố cục A, nhưng không đo lại tỷ số A/B trên Q8_0.

**Chưa có cấu hình phục vụ đạt SLO đã chốt** (`TTFT p95 ≤ 2,0 s`, `ITL ≤ 100 ms`): cả `-np 1, 2, 4` đều có `knee_rate = None` trong dải đã đo; điều này không xác định công suất đạt SLO bằng 0 ở mọi tải chưa đo. Nếu chỉ thử nghiệm ở tải nhẹ và ưu tiên nhịp token, chọn tạm **`-np 1`**, có ITL p50 `87,9–94,4 ms` nhưng không bảo đảm ITL của mọi request dưới 100 ms; tại rate `0,181 req/s`, throughput đạt `0,164 req/s`, TTFT p95 `14,99 s` và goodput `0,0082 req/s`. `-np 4` giảm TTFT p95 xuống `6,12–6,20 s` tại rate `0,181–0,227 req/s`, đổi lại ITL p50 `312,7–326,5 ms`; không coi đây là cấu hình đạt SLO. Throughput cao nhất quan sát được của bốn slot là `0,237 req/s` khi gửi `0,363 req/s`, chưa đủ bằng chứng khẳng định tải này ổn định lâu dài.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | `Qwen3-1.7B-Q8_0.gguf` (qua gate Cửa 1 và 3) | `results/quant.json` |
| Số slot (-np) | Chưa có mức đạt SLO; `1` là lựa chọn thử nghiệm ưu tiên ITL trung vị, `4` giảm TTFT tại một số mức tải nhưng làm ITL tăng | `results/sweep.json` |
| Knee dưới SLO (req/s) | `None` cho cả ba mức slot: chưa tìm thấy knee trong dải đã đo, không quy đổi thành công suất bằng 0 | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms | Ghi cố định trước khi chạy Task 4 |

## 1 · KV calculator

Công thức tính bộ nhớ KV cache cho mỗi token với kiến trúc Grouped-Query Attention (GQA) chuẩn:

$$\text{bytes/token} = 2 \times \text{layers} \times \text{kv\_heads} \times \text{head\_dim} \times \text{bytes\_per\_element}$$

Trong đó hệ số `2` đại diện cho hai vector K và V; `bytes_per_element = 2` với `f16` và `34 / 32 = 1.0625` với `q8_0` (mỗi block 32 phần tử `int8` kèm 1 hệ số scale `fp16` 2 byte).

**Bảng tính lý thuyết từ `data/configs/*.json` (KV `f16`):**

| Config | Layers | Q heads | KV heads | `head_dim` | Bytes/token (`f16`) | KiB/token | KV @ `-c 4096` (MiB) | KV @ `32k` (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3-0.6B.json` | 28 | 16 | 8 | 128 | 114,688 | 112.0 | 448.00 | 3,584.0 |
| `Qwen3-1.7B.json` | 28 | 16 | 8 | 128 | 114,688 | 112.0 | 448.00 | 3,584.0 |
| `Qwen3-4B.json` | 36 | 32 | 8 | 128 | 147,456 | 144.0 | 576.00 | 4,608.0 |
| `Qwen3-8B.json` | 36 | 32 | 8 | 128 | 147,456 | 144.0 | 576.00 | 4,608.0 |
| `Qwen3-14B.json` | 40 | 40 | 8 | 128 | 163,840 | 160.0 | 640.00 | 5,120.0 |

**Đối chiếu thực tế với `llama-server` (`b12977`, model `Qwen3-1.7B-Q4_K_M.gguf`, `-c 4096 -np 1 -v`):**

| Kiểu KV (`-ctk` / `-ctv`) | Công thức tính (MiB) | `llama-server` cấp phát (MiB) | Chi tiết K / V trong log | Sai lệch |
|---|---:|---:|---|---:|
| `f16` | 448.00 | 448.00 | `K (f16): 224.00 MiB, V (f16): 224.00 MiB` | **0.00 %** |
| `q8_0` (`-fa on`) | 238.00 | 238.00 | `K (q8_0): 119.00 MiB, V (q8_0): 119.00 MiB` | **0.00 %** |

**Giải thích:** Ở `b12977`, `llama-server` với cờ `-v` in dòng `llama_kv_cache` hai lần — lần đầu `0.00 MiB` là lượt thử `fit` bộ nhớ, lần thứ hai mới là dung lượng buffer thật trên thiết bị (`CPU KV buffer size = 448.00 MiB` cho `f16` và `238.00 MiB` cho `q8_0`). Cả hai phép đối chiếu đều lệch **0.00 %** (đạt mục tiêu `≤ 2 %`), đồng thời lượng tử hóa KV sang `q8_0` giúp giảm **46.88 %** bộ nhớ KV. Lý do khớp tuyệt đối là họ `Qwen3` sử dụng full causal GQA đồng nhất ở mọi layer (không có sliding-window attention, không pha layer tuyến tính kiểu hybrid Gated DeltaNet như Qwen3.5/Qwen4 và không nén latent MLA như DeepSeek), đồng thời `head_dim = 128` là bội số chẵn của kích thước block `32` trong `q8_0` nên không phát sinh byte đệm (padding).

## 2 · Thứ tự prompt

### Kỳ vọng trước phép đo trên máy nhóm

Chuẩn bị ngày 08/12/2026; chưa chạy benchmark trong phần chuẩn bị này. Kỳ vọng dưới đây có tham khảo hướng dẫn và kết quả mẫu của giảng viên, không phải dự đoán độc lập chưa biết kết quả mẫu.

- A đặt system + luật + tool schema cố định ở đầu, thời gian và câu hỏi ở cuối. Kỳ vọng A có TTFT thấp hơn B, cache_n cao hơn và prompt_n thấp hơn vì tái sử dụng được phần lớn prefix.
- B đưa thời gian thay đổi theo lượt lên đầu. Kỳ vọng thay đổi sớm làm prefix khớp ngắn đi, khiến phần lớn khối cố định phải prefill lại. Giả thuyết để kiểm tra: TTFT trung vị B/reuse 0 ít nhất gấp 5 lần A/reuse 0. Đây là mốc kiểm tra đặt trước, không phải số đo hay điều kiện chấm đạt.
- Với B/reuse 256, kỳ vọng không khôi phục được cache cho khối phía sau token thời gian đã đổi trên bản b12977 được mô tả trong lab; TTFT vẫn cùng bậc với B/reuse 0. Phải kiểm tra lại trên đúng phiên bản engine của nhóm.

### Thiết lập đo và kết quả

Đo một slot, 20 lượt được tính cho mỗi biến thể A:0, B:0, B:256; mỗi biến thể có một lượt warm-up riêng không tính vào kết quả. Giữ cùng model và cấu hình máy; starter mặc định sinh tối đa 8 token mỗi lượt để tập trung đo TTFT. Không chạy benchmark khác đồng thời.

| Biến thể | Số lượt đã đo | TTFT trung vị (ms) | cache_n trung vị | prompt_n trung vị |
|---|---:|---|---|---|
| A · reuse 0 | 20 | 3457 | 2990 | 42,5 |
| B · reuse 0 | 20 | 56571 | 14 | 3018,5 |
| B · reuse 256 | 20 | 56521 | 14 | 3018,5 |

TTFT là thời gian từ gửi request tới token đầu tiên; cache_n là số token lấy từ cache; prompt_n là số token phải tính lại. Bảng đổi giây sang ms bằng cách nhân 1.000. Tỷ số so sánh dùng TTFT trung vị B/reuse 0 chia A/reuse 0; số token cache được dùng để giải thích chênh lệch và đối chiếu kỳ vọng ban đầu.

Đã đo đủ 60 lượt chính thức, cả 60 request đều thành công; ba lượt warm-up không tính vào bảng. Số liệu lấy từ results/prompt_order.json; TTFT đổi sang ms và làm tròn, còn trung vị prompt_n có thể là số lẻ vì lấy trung bình hai phần tử giữa của 20 mẫu.

B/reuse 0 chậm hơn A 16,37 lần (56,570953 / 3,456511 giây), phù hợp kỳ vọng trước đo là ít nhất 5 lần. A tái sử dụng trung vị 2990 token và chỉ tính lại 42,5 token; cả hai biến thể B chỉ dùng lại 14 token và phải tính lại 3018,5 token. B/reuse 256 có TTFT 56,521442 giây, chênh khoảng 0,09% so với B/reuse 0 và không cải thiện cache_n: không có bằng chứng ở thí nghiệm này rằng reuse 256 cứu được B. Kết quả phù hợp mô tả b12977 trong tài liệu: reuse có thể bỏ qua phần thừa trong cache, nhưng không bỏ qua token mới đã đổi ở đầu prompt để tìm lại khối cố định phía sau.

Với workload này, nên đặt system/luật/tool schema cố định trước và thời gian/câu hỏi biến đổi sau. Số TTFT trên là kết quả Task 2 một slot, không thay thế phép đo knee và SLO của Task 4. Các kiểm tra Task 2 của verify.py đều PASS: đủ A/B, đủ 20 lượt mỗi biến thể và có cache_n.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

### Tiêu chí đặt trước phép đo

Các ngưỡng được chuẩn bị trong submission/gate.json ngày 08/12/2026, trước benchmark của phần việc này:

| Tiêu chí | Điều kiện đạt |
|---|---|
| Mean KLD so với base 16 bit | ≤ 0,05 |
| Same-top: tỷ lệ trùng token top-1 với base | ≥ 90% |
| Giảm điểm tiếng Việt so với bản tham chiếu | ≤ 5 điểm phần trăm |

Lý do: dùng các ngưỡng minh hoạ trong README để giới hạn sai lệch phân phối và mức suy giảm tác vụ thực tế. Với 30 câu, một câu tương ứng khoảng 3,33 điểm phần trăm; giảm một câu vẫn đạt ngưỡng 5, giảm hai câu thì không. Các ngưỡng là tiêu chí lab, chưa đủ chứng minh model phù hợp triển khai thực tế. Không thay ngưỡng sau khi xem kết quả để hợp thức hoá bản quant.

### Thiết lập benchmark và baseline

Đã đánh giá Q4_K_M và Q8_0 của Qwen3-1.7B trên CPU AVX2, llama.cpp b12977 theo bàn giao của người 1. Mỗi bản được đo kích thước, prefill pp512 và decode tg128 với 3 lần lặp, báo mean ± stddev. KLD dùng cùng base logits, context 512 và 8 chunk cho cả hai bản. Đã chạy đủ 30 task tiếng Việt mỗi bản với temperature 0, seed 0 và n_predict 32 như starter; cả 60 request chất lượng đều không có lỗi kết nối/request.

Do chưa có file giảng viên cấp, nhóm tự tạo models/Qwen3-1.7B-base.kld từ Qwen3-1.7B-BF16.gguf, cùng data/logix/kld_text.txt, 8 chunk × 512 token. Log xác nhận xử lý đủ 8 chunk; file base có 619.931.604 byte. Nguồn BF16: [unsloth/Qwen3-1.7B-GGUF](https://huggingface.co/unsloth/Qwen3-1.7B-GGUF), dung lượng 3.447.349.568 byte; SHA256 đã kiểm khớp metadata nguồn:

```text
BF16: 3412cc86f04dd7b49cb5fe05249690a95d643ee0f1f980cd5e777a8f40eb37f9
kld_text.txt: b4b5459782a9a14223dc70978b1f5c497699e82a4b1ea97fc0e25b0d8a0ab08c
```

Lệnh tạo baseline (đường dẫn executable lấy từ LLAMA_BIN_DIR):

```powershell
& "$env:LLAMA_BIN_DIR\llama-perplexity.exe" -m models/Qwen3-1.7B-BF16.gguf -f data/logix/kld_text.txt -c 512 --chunks 8 --kl-divergence-base models/Qwen3-1.7B-base.kld
```

Nguồn, hash, lệnh và thời điểm tạo base đã lưu trong base_provenance của results/quant.json. Model BF16 và file .kld nằm trong models/ và được .gitignore loại khỏi commit; đây là baseline tự tạo, không phải file giảng viên cung cấp.

Phân biệt hai tham chiếu: KLD so với base logits 16 bit; điểm tiếng Việt mặc định so với file lớn nhất trong danh sách --models. Nếu chỉ đánh giá Q4_K_M và Q8_0, tham chiếu tiếng Việt là Q8_0, không phải BF16. Base logits đơn thuần không cung cấp điểm tiếng Việt của BF16.

| Bản quant | GiB | pp512 tok/s ± std | tg128 tok/s ± std | Mean KLD | Same-top % | PPL ratio | Đúng /30 | Gate |
|---|---|---|---|---|---|---|---|---|
| Qwen3-1.7B-Q4_K_M.gguf | 1,03 | 123,1 ± 2,9 | 28,4 ± 2,2 | 0,020843 | 89,657 | 1,019495 | 22 | Trượt cửa 1 |
| Qwen3-1.7B-Q8_0.gguf | 1,71 | 62,6 ± 1,4 | 19,9 ± 0,1 | 0,002389 | 96,716 | 1,003436 | 22 | Qua cửa 1 và 3 |

Cửa 1 chỉ đạt khi đồng thời thoả KLD và same-top. Cửa 3 chỉ đạt khi mức giảm điểm tiếng Việt không vượt ngưỡng. Cửa 2 về context dài chưa đo và là tuỳ chọn trong lab; phải ghi rõ phạm vi gate khi kết luận.

### Phân tích và quyết định gate

Q4_K_M nhỏ hơn Q8_0 39,63%, decode nhanh hơn 42,43% và prefill nhanh hơn 96,60% theo mean của benchmark. Như vậy trên CPU AVX2 của nhóm, quant Q4 nhanh hơn cả hai pha; không quan sát được mẫu prefill gần như không đổi như ví dụ MacBook M4 trong tài liệu. Chưa đo riêng kernel, nhiệt độ hoặc tần số CPU nên chưa xác định nguyên nhân của khác biệt giữa hai bản; không suy rộng kết quả này sang GPU hoặc máy khác. Độ lệch chuẩn decode Q4 khoảng 7,83% mean, cao hơn Q8 khoảng 0,59%, nên cần đọc cả mean và stddev.

| Bản | KLD ≤ 0,05 | Same-top ≥ 90% | Giảm điểm VN ≤ 5 điểm % | Kết luận |
|---|---|---|---|---|
| Q4_K_M | Đạt: 0,020843 | Không đạt: 89,657% | Đạt: giảm 0 điểm % | Trượt gate |
| Q8_0 | Đạt: 0,002389 | Đạt: 96,716% | Đạt: giảm 0 điểm % so với chính bản tham chiếu | Qua gate |

Cả hai bản đạt 22/30 câu (73,33%), nhưng không đúng/sai hoàn toàn cùng một tập câu: Q8 sửa được vi10 mà Q4 trả 2846 thay vì 1846; Q8 lại sai vi27 khi trả 171 thay vì 716, còn Q4 đúng câu này. Hai bản cùng sai vi00, vi03, vi13, vi15, vi19, vi23 và vi29. Đầu ra sai đã kiểm tra là các số hoặc câu có/không sai đáp án, không có request lỗi; không có bằng chứng các câu này bị trừ chỉ vì định dạng. Các lỗi chủ yếu liên quan số học và áp dụng ngưỡng/quy tắc.

Không hạ ngưỡng 90% để làm Q4 qua gate dù chỉ thiếu 0,343 điểm phần trăm. Đã bàn giao cho người 1 **Qwen3-1.7B-Q8_0.gguf** để chạy Task 4: đây là bản duy nhất qua hai cửa bắt buộc của lab. Qua gate tương đối không có nghĩa độ chính xác tuyệt đối đã đủ cao: bản tham chiếu vẫn sai 8/30 câu và chưa được đánh giá context dài. Kết quả đo số slot và knee sau bàn giao được trình bày ở mục 4.

### Dữ liệu tiếng Việt và cách chấm đã kiểm tra

data/logix/vi_tasks.jsonl có 30 câu, gồm 10 dạng, mỗi dạng 3 câu:

| kind | Năng lực được kiểm tra |
|---|---|
| weight_sum | Cộng khối lượng các kiện |
| plate | Trích biển số xe |
| depot_city | Tra thành phố theo mã kho |
| cod_rule | Áp dụng ngưỡng COD |
| status | Trích trạng thái đơn |
| overload | Kiểm tra điều kiện tải trọng |
| count | Đếm đơn chờ xe |
| phone3 | Trích ba số cuối điện thoại, giữ số 0 đầu |
| time_add | Cộng thời gian và trả giờ đến |
| medical | Áp dụng quy tắc vận chuyển y tế |

Mỗi câu có id, kind, note, question, answer và accept. gate_prompt yêu cầu một dòng đáp án, không giải thích, và tắt thinking bằng khối think rỗng. gate_correct chấm theo giá trị được extract từ dòng không rỗng đầu tiên, không phải đánh giá tự do bằng một LLM khác:

- Chuẩn hoá chữ thường, khoảng trắng, một số dấu câu và cách viết hủy/huỷ.
- Dạng có/không kiểm tra từ đầu tiên; giờ, biển số và số được trích theo quy tắc của từng dạng, thường lấy giá trị cuối trong dòng đầu.
- Trạng thái cần nhận diện được đúng một trạng thái. Thành phố cần chứa tên được chấp nhận và đúng một thành phố trong danh sách kiểm tra.
- Đối chiếu với accept; request lỗi hoặc không trích được đáp án bị tính sai. Vì vậy cần xem error và output của từng câu sai trước khi quy toàn bộ suy giảm cho quant.

Không sửa câu hỏi, đáp án hay bộ chấm để nâng điểm sau khi xem output.

### Môi trường đã nhận và lệnh thực hiện

- Máy benchmark đã bàn giao rảnh; chạy lần lượt từng thí nghiệm trên máy chung.
- Hai model: models/Qwen3-1.7B-Q4_K_M.gguf và models/Qwen3-1.7B-Q8_0.gguf.
- Engine: models/llama-bin, llama.cpp b12977, backend CPU AVX2. Cấu hình máy theo đầu báo cáo.
- Base logits đã tự tạo tại models/Qwen3-1.7B-base.kld từ BF16 đúng model, 8 chunk × 512 token.

Các lệnh dành cho cấu hình Qwen3-1.7B đã bàn giao:

```powershell
$env:LLAMA_BIN_DIR = "$PWD\models\llama-bin"
python steps/2_prompt_order.py --model models/Qwen3-1.7B-Q4_K_M.gguf --turns 20 --variants A:0 B:0 B:256
python steps/3_quant.py --models models/Qwen3-1.7B-Q4_K_M.gguf models/Qwen3-1.7B-Q8_0.gguf --kld-base models/Qwen3-1.7B-base.kld --ctx 512 --chunks 8 --repeats 3
```

Đầu ra người 2: results/prompt_order.json, results/prompt_order.svg, results/quant.json, results/quant.svg; ngưỡng giữ nguyên trong submission/gate.json. Task 2 có 20 lượt mỗi biến thể; Task 3 có 3 lần lặp tốc độ, 8 chunk KLD và 30 task tiếng Việt mỗi bản. JSON ghi lại từng request/câu và mẫu tốc độ để đối chiếu. Nếu chạy lại, lưu bản kết quả trước vì starter ghi vào cùng tên file.

Task 4 đã được người 1 thực hiện theo bàn giao: dùng models/Qwen3-1.7B-Q8_0.gguf trên cùng CPU AVX2/llama.cpp b12977, prompt cố định ở đầu, giữ nguyên SLO đã ghi và các mức -np 1 2 4. Tốc độ tg128 của llama-bench không thay thế số đo ITL hoặc knee dưới tải; kết quả mục 4 xác nhận ứng viên qua gate vẫn chưa đạt SLO trong dải thử nghiệm.

![Quant ladder](../results/quant.svg)

## 4 · Knee

### SLO và thiết lập đo (ghi trước khi chạy Task 4)

- **SLO mục tiêu:** `TTFT p95 ≤ 2,0 s` và `ITL ≤ 100 ms` (`0,1 s`).
- **Thiết lập thực nghiệm:** Chạy `steps/4_sweep.py` trên bản duy nhất qua gate là `models/Qwen3-1.7B-Q8_0.gguf` (`llama.cpp b12977`, CPU AVX2). Tải **open-loop Poisson** (`burstiness = 1,0`, `seed = 22` dùng chung một mẫu thời điểm đến cho mọi mức tải và mọi `-np`), `20` request mỗi mức rate, độ dài đầu ra cố định `32` token (`ignore_eos = True`), bố cục prompt A (`shared` prefix ~3k token).
- **Warm-up và cấp phát context theo slot:** Đặt `-c = 4096 × np` (`4.096`, `8.192`, `16.384` token) để mỗi slot đều giữ đủ `4.096` cell riêng, và gửi `2 × np` request warm-up trước khi đo để nạp sẵn prefix chung vào cache của **tất cả các slot** (`cache_n = 2.986` token ở lượt kiểm tra đơn lẻ). Dải tốc độ đến tự động chọn từ thời gian phục vụ đơn lẻ của `-np 1` (`TTFT = 2,56 s`, `e2e = 5,51 s` → `μ ≈ 0,181 req/s`): `[0,091; 0,136; 0,181; 0,227; 0,272; 0,363; 0,454; 0,544]` req/s. Tất cả `360/360` request trên 18 điểm đo đều hoàn thành (`n_err = 0`).

### Bảng kết quả open-loop sweep theo số slot

Trong starter, ITL được tính trung bình trên các khoảng token của từng request; hai cột ITL dưới đây là p50/p95 của các giá trị trung bình đó, không phải p50/p95 gộp mọi khoảng token. Goodput đếm request vừa có TTFT ≤ 2 s vừa có ITL trung bình ≤ 100 ms. Cột stable giữ nguyên cờ heuristic của starter, có dung sai cho thời gian xả hàng chờ sau lượt đến cuối; không phải phép chứng minh ổn định dài hạn.

| `-np` (`-c`) | Rate đặt (req/s) | TTFT p50 (s) | TTFT p95 (s) | ITL p50 (ms) | ITL p95 (ms) | Throughput (tok/s) | Xong thực tế (req/s) | Goodput (req/s) | Cờ `stable` của starter |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **1** (`4096`) | 0,091 | 2,79 | 10,78 | 94,4 | 105,6 | 2,84 | 0,089 | 0,0000 | Có |
| **1** (`4096`) | 0,136 | 5,16 | 11,49 | 89,8 | 108,3 | 4,17 | 0,131 | 0,0065 | Có |
| **1** (`4096`) | 0,181 | 7,93 | 14,99 | 87,9 | 94,4 | 5,22 | 0,164 | 0,0082 | Có |
| **1** (`4096`) | 0,227 | 20,77 | 28,40 | 91,6 | 117,6 | 5,23 | 0,164 | 0,0000 | **Không** (dài ra) |
| **1** (`4096`) | 0,272 | 18,29 | 32,43 | 92,3 | 101,6 | 5,64 | 0,177 | 0,0088 | **Không** (dài ra) |
| **2** (`8192`) | 0,091 | 3,22 | 14,27 | 250,0 | 329,6 | 2,83 | 0,088 | 0,0000 | Có |
| **2** (`8192`) | 0,136 | 5,03 | 18,60 | 239,0 | 341,2 | 4,15 | 0,130 | 0,0000 | Có |
| **2** (`8192`) | 0,181 | 10,72 | 18,36 | 263,4 | 282,4 | 5,10 | 0,159 | 0,0000 | Có |
| **2** (`8192`) | 0,227 | 15,29 | 23,31 | 258,9 | 282,2 | 5,57 | 0,174 | 0,0000 | Có |
| **2** (`8192`) | 0,272 | 20,26 | 29,56 | 254,0 | 277,8 | 6,03 | 0,188 | 0,0000 | Có |
| **2** (`8192`) | 0,363 | 24,14 | 52,42 | 265,7 | 314,8 | 5,63 | 0,176 | 0,0000 | **Không** (dài ra) |
| **4** (`16384`) | 0,091 | 2,72 | 7,64 | 221,1 | 398,3 | 2,83 | 0,088 | 0,0000 | Có |
| **4** (`16384`) | 0,136 | 3,47 | 7,11 | 335,8 | 456,1 | 4,14 | 0,129 | 0,0000 | Có |
| **4** (`16384`) | 0,181 | 2,64 | 6,12 | 312,7 | 478,8 | 5,39 | 0,168 | 0,0000 | Có |
| **4** (`16384`) | 0,227 | 2,83 | 6,20 | 326,5 | 490,0 | 6,74 | 0,211 | 0,0000 | Có |
| **4** (`16384`) | 0,272 | 8,31 | 15,03 | 355,4 | 432,1 | 7,37 | 0,230 | 0,0000 | Có |
| **4** (`16384`) | 0,363 | 17,64 | 23,69 | 340,1 | 443,1 | 7,60 | 0,237 | 0,0000 | Có |
| **4** (`16384`) | 0,454 | 71,60 | 87,76 | 435,6 | 697,8 | 4,62 | 0,144 | 0,0000 | **Không** (dài ra) |

### Xác định knee và phân tích đánh đổi khi thêm slot

1. **Knee dưới SLO (`TTFT p95 ≤ 2,0 s`):**
   - Cả ba cấu hình `-np 1`, `-np 2` và `-np 4` đều cho **`knee_rate = None`**: không điểm nào trong dải đã đo đạt TTFT p95 ≤ 2 s. TTFT p95 nhỏ nhất quan sát được là `6,12 s` tại `-np 4`, rate `0,181 req/s`, vẫn vượt SLO. Không suy ra kết quả cho tải thấp hơn mức nhỏ nhất đã đo `0,091 req/s`.
   - Lượt kiểm tra một request lúc server rảnh cũng có TTFT `2,56 s` (`-np 1`), `2,87 s` (`-np 2`), `2,48 s` (`-np 4`). Đây là ba mẫu đơn lẻ, không phải ước lượng p95 ở tải bằng 0. Workload này chỉ prefill lại phần đuôi trên nền cache khoảng 3k token, khác bài pp512 bắt đầu từ context trống; vì vậy không dùng tốc độ pp512 để dự đoán trực tiếp TTFT. Batch nhỏ, xử lý KV và băng thông bộ nhớ là các giả thuyết giải thích độ trễ, chưa được xác nhận bằng profiling phần cứng.

2. **Thêm slot giúp được gì và giới hạn của cờ stable:**
   - Với **`-np 1`**, một request đơn lẻ có e2e khoảng `5,51 s`. Các request đến trong khi slot bận phải chờ. Tại rate `0,181 req/s`, achieved_rps là `0,164 req/s`; tại `0,227` và `0,272 req/s`, cờ stable chuyển False và TTFT p95 tăng lên `28,40–32,43 s`.
   - Với **`-np 2`**, starter còn gắn stable=True tại `0,272 req/s`, nhưng throughput thực tế chỉ `0,188 req/s`, khoảng 69% offered rate. Không gọi `0,272 req/s` là trần tải bền vững. Ở tải thấp `0,091–0,181 req/s`, TTFT p95 `14,27–18,60 s` còn cao hơn một slot: thêm slot không tự động giảm độ trễ trên máy này.
   - Với **`-np 4`**, tại rate `0,227 req/s`, TTFT p95 là `6,20 s`, thấp hơn khoảng `4,58 lần` so với `28,40 s` của một slot. Throughput cao nhất quan sát được là `0,237 req/s` (`7,60 tok/s`) tại offered rate `0,363 req/s`; dù stable=True, máy chỉ hoàn thành khoảng 65% offered rate tính trên toàn cửa sổ. Chưa đủ cơ sở khẳng định hàng chờ ổn định lâu dài tại mức này. Ở rate `0,454 req/s`, TTFT p95 tăng lên `87,76 s` và stable=False.
   - Cờ stable dùng dung sai phụ thuộc e2e trung vị để trừ thời gian xả hàng chờ. Khi e2e tăng nhiều do chờ đợi, dung sai có thể làm cờ này quá lạc quan. Đường p95 cũng có dao động với 20 mẫu: bốn slot có p95 giảm từ `7,64 s` ở `0,091 req/s` xuống `6,12 s` ở `0,181 req/s`; chưa đủ bằng chứng coi đây là xu hướng giảm độ trễ khi tăng tải.

3. **Thêm slot làm chậm nhịp sinh token (`ITL`) và tốn bộ nhớ thế nào:**
   - **`-np 1` có ITL p50 dưới 100 ms** ở mọi mức đã đo (`87,9–94,4 ms`), nhưng ITL p95 còn vượt 100 ms tại bốn trong năm mức tải (`101,6–117,6 ms`), nên không tuyên bố toàn bộ request đạt SLO ITL. Tại rate `0,181 req/s`, cả ITL p50/p95 là `87,9/94,4 ms`, nhưng TTFT p95 vẫn `14,99 s` nên cấu hình vẫn trượt SLO tổng thể. Goodput lớn nhất trong các điểm có stable=True là `0,0082 req/s`; giá trị `0,0088 req/s` thuộc điểm `0,272 req/s` đã có stable=False. Các mức có goodput dương đều chỉ có `1/20` request đồng thời đạt hai điều kiện theo cách tính starter.
   - Khi tăng lên **`-np 2`**, `ITL p50` tăng vọt ~`2,7 lần` lên **`239,0–265,7 ms`** (`ITL p95 = 277,8–341,2 ms`).
   - Khi tăng lên **`-np 4`**, ITL p50 là `221,1–355,4 ms` tại rate `0,091–0,363 req/s` và `435,6 ms` ở mức `0,454 req/s`; ITL p95 là `398,3–697,8 ms`. Goodput bằng 0 tại mọi điểm đã đo của hai và bốn slot. KV cache f16 được cấp phát tăng từ `448 MiB` lên `1.792 MiB = 1,75 GiB` khi tăng từ một lên bốn slot. Chia sẻ tài nguyên CPU, xử lý KV và prefill xen kẽ là các giả thuyết phù hợp với nhịp token chậm hơn, chưa phải nguyên nhân đã được đo tách riêng.

![Knee](../results/sweep.svg)

## Giới hạn

Đã xác định trước phép đo cho phần người 2: dữ liệu tổng hợp chỉ có 30 câu, mỗi dạng 3 câu, nên độ phân giải điểm là khoảng 3,33 điểm phần trăm/câu và chưa đại diện đầy đủ hội thoại vận hành thực tế. Bộ chấm phụ thuộc quy tắc trích đáp án và dòng đầu, nên có thể tính sai một câu trả lời có nội dung đúng nhưng định dạng không phù hợp. Giới hạn 32 token hoặc lỗi request cũng có thể ảnh hưởng điểm. Cần phân biệt các nguyên nhân này khi phân tích; chưa thể quy mọi câu sai cho quant. Ba lần lặp tốc độ và benchmark trên một máy cho bằng chứng hạn chế; cần ghi điều kiện máy và stddev. Cửa context dài chưa được đánh giá. Kỳ vọng prompt đã tham khảo tài liệu mẫu, không độc lập với thông tin giảng viên công bố.

Quan sát sau đo của người 2: chỉ dùng CPU AVX2, không benchmark GPU; các phép đo chạy tuần tự, BF16 chỉ tải/tạo base sau khi Task 2 kết thúc. Chưa theo dõi nhiệt độ, tần số CPU hoặc tác động các ứng dụng nền, nên chưa tách được ảnh hưởng của trạng thái máy trong chuỗi benchmark kéo dài. KLD chỉ dùng 8 chunk × 512 token văn bản LogiX tổng hợp; tham chiếu tiếng Việt là Q8_0, chưa chấm BF16 trên 30 task. Cả hai bản chỉ đạt 73,33% trên tập này; gate không có ngưỡng độ chính xác tuyệt đối, nên kết quả qua gate không đủ chứng minh khả năng triển khai thực tế.

Quan sát bổ sung từ phần Người 1 (Task 1 và Task 4):
- **Cỡ model và phần cứng thực thi:** Với RAM vật lý `15,34 GiB` và VRAM rời `4 GB`, nhóm chọn Qwen3-1.7B (`--tier 8gb`) thay cho 8B để phù hợp tài nguyên. Theo ghi nhận chuẩn bị môi trường của người 1, driver `457.34` bị treo khi khởi tạo Vulkan ICD nên phép đo dùng CPU AVX2. Chưa benchmark Qwen3-8B hoặc backend GPU trong bài nộp này, do đó không suy ra số knee hay mức tăng tốc của các cấu hình đó.
- **Kích thước mẫu và kịch bản tải Task 4:** Mỗi điểm chỉ có 20 request, p95 nearest-rank là mẫu thứ 19 theo thứ tự tăng dần; cửa sổ đo dài khoảng `84–226 giây`. Cờ stable có dung sai xả hàng chờ, không xác nhận tính ổn định lâu dài. Chưa đo rate thấp hơn `0,091 req/s`, nên knee=None chỉ có nghĩa chưa tìm thấy mức đạt SLO trong dải đã đo. Sweep chỉ dùng shared prefix đã warm-up và KV f16; chưa đo unique prefix để định lượng mức giảm hiệu năng khi cache miss.
- **Phạm vi kiểm tra chéo:** Đã đối chiếu công thức và log KV, tính lại TTFT p50/p95 từ 360 request và kiểm tra knee=None. sweep.json không giữ ITL của từng request hay đầy đủ cờ timeout/stop-factor của lần chạy, nên chưa thể tính độc lập lại goodput từ toàn bộ dữ liệu thô hoặc tái tạo chính xác cấu hình dừng chỉ từ JSON. ITL trong báo cáo theo đúng cách tổng hợp của starter. Biểu đồ sweep được vẽ lại từ JSON với trục Y tự động để hiển thị đủ điểm cao nhất `87,76 s`; không sửa các số đo gốc.
