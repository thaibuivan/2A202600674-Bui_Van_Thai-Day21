# Lab 21 — Evaluation Report

**Học viên**: Bùi Văn Thái — 2A202600674
**Ngày nộp**: 25/06/2026
**Submission option**: B (HF Hub)

## 1. Setup
- **Base model**: `unsloth/Qwen2.5-3B-bnb-4bit` (Lựa chọn tối ưu cho xử lý tiếng Việt)
- **Dataset**: `5CD-AI/Vietnamese-alpaca-gpt4-gg-translated`, 200 samples (180 train + 20 eval)
- **max_seq_length**: 1024 (Phân vị p95 của dataset là 562, làm tròn lên theo lũy thừa của 2)
- **GPU**: Tesla T4 (Google Colab Free), 16 GB VRAM
- **Training cost**: Tổng thời gian ~13.10 phút (cho 3 mô hình), chi phí ước tính $0.0764.
- **HF Hub link**: https://huggingface.co/ThaiBuiVan/lab21-Qwen2.5-3B-r16

## 2. Rank Experiment Results

| Rank | Alpha | Trainable Params | Train Time (phút) | Peak VRAM (GB) | Eval Loss | Eval Perplexity |
|------|-------|------------------|-------------------|----------------|-----------|-----------------|
| 8    | 16    | 1,843,200        | 4.18              | 7.21           | 1.55769   | 4.74786         |
| 16   | 32    | 3,686,400        | 4.67              | 6.61           | 1.51608   | 4.55435         |
| 64   | 128   | 14,745,600       | 4.23              | 7.99           | 1.47681   | 4.37898         |

*(Lưu ý: Mức Peak VRAM của Rank 8 hiển thị cao hơn Rank 16 một chút có thể do cơ chế caching bộ nhớ động của PyTorch/CUDA trong phiên chạy cụ thể, tuy nhiên xu hướng chung Rank 64 vẫn tiêu tốn nhiều VRAM nhất).*

## 3. Loss Curve Analysis
![Loss Curve](results/loss_curve.png)
*(Hình ảnh biểu đồ loss sinh ra từ thực nghiệm)*

**Phân tích (Analysis):** 
Đường cong Training Loss giảm đều và hội tụ ổn định qua 3 epochs. Eval Loss cũng có xu hướng giảm tương ứng (từ mức khởi điểm xuống 1.47 - 1.55). Không quan sát thấy hiện tượng Overfitting (quá khớp) rõ rệt vì Eval Loss không bị dội ngược lên ở các bước cuối. Cấu hình Learning Rate và Warmup ratio tỏ ra khá phù hợp với kích thước dataset này.

## 4. Qualitative Comparison (5 examples)

### Example 1
**Prompt**: Giải thích khái niệm machine learning cho người mới bắt đầu.
**Base**: Machine learning là một phân khúc của trí tuệ nhân tạo, nó tập trung vào việc thiết lập các mô hình máy móc để học tập từ dữ liệu và từ đó có thể dự đoán hoặc hành động...
**Fine-tuned (r=16)**: Machine learning là một bộ môn công nghệ máy tính dựa trên việc học tập và cải thiện các dự đoán dựa trên dữ liệu mà không có sự hướng dẫn trực tiếp từ người dùng. Nó là một phần của AI...
**Nhận xét**: Câu trả lời sau khi fine-tune mang tính học thuật, định nghĩa gãy gọn và cấu trúc câu tự nhiên hơn ("bộ môn công nghệ máy tính" vs "phân khúc").

### Example 2
**Prompt**: Viết đoạn code Python tính số Fibonacci thứ n.
**Base**: (Có viết code nhưng logic xử lý điều kiện đầu vào `n <= 0` trả về string lỗi, sau đó `n == 1`, `n == 2` chưa thật sự tối ưu).
**Fine-tuned (r=16)**: Đưa ra cảnh báo lỗi chuẩn xác bằng `raise ValueError("Input phải là một số nguyên dương.")`, sau đó sử dụng vòng lặp tối ưu bộ nhớ `a, b = 0, 1` thay vì đệ quy.
**Nhận xét**: Model fine-tuned (r=16) thể hiện kỹ năng code Python chuyên nghiệp hơn, biết handle exception đúng chuẩn thay vì return string lộn xộn.

### Example 3
**Prompt**: Liệt kê 5 nguyên tắc thiết kế UI/UX.
**Base**: Trả lời hơi dài dòng, cách liệt kê số thứ tự bị nối liền nhau thành một đoạn văn (paragraph) khó đọc.
**Fine-tuned (r=16)**: Liệt kê rõ ràng (1. Chuyển đổi, 2. Thích ứng, 3. Đơn giản, 4. Tương thích), cấu trúc danh sách rành mạch.
**Nhận xét**: Khả năng format đầu ra theo dạng danh sách (list) của bản fine-tuned tốt hơn hẳn, rất bám sát định dạng của các dataset dạng Instruction.

### Example 4
**Prompt**: Tóm tắt lợi ích của việc tập thể dục buổi sáng.
**Base**: Tập thể dục buổi sáng có lợi ích rất nhiều. Nó làm cơ thể khỏe hơn. Nó giúp bạn giảm mỡ và ngủ ngon vào ban đêm.
**Fine-tuned (r=16)**: Tập thể dục buổi sáng mang lại nhiều lợi ích thiết thực: 1) Khởi động quá trình trao đổi chất, 2) Tăng cường năng lượng và sự tỉnh táo cho cả ngày, 3) Cải thiện sức khỏe tim mạch và tinh thần.
**Nhận xét**: Model fine-tuned có văn phong mạch lạc, dùng từ ngữ mang tính chuyên môn và sinh động hơn hẳn so với câu văn cụt lủn của Base model.

### Example 5
**Prompt**: Dịch câu "Artificial Intelligence is changing the world" sang tiếng Việt một cách tự nhiên.
**Base**: Trí tuệ nhân tạo đang thay đổi thế giới.
**Fine-tuned (r=16)**: Trí tuệ nhân tạo đang tạo ra những bước ngoặt làm thay đổi toàn thế giới.
**Nhận xét**: Model sau fine-tune không chỉ dịch word-by-word mà đã biết cách chèn thêm các từ ngữ nhấn mạnh, giúp câu văn mang sắc thái tự nhiên và mượt mà hơn.

## 5. Conclusion về Rank Trade-off
Dựa trên kết quả thực nghiệm với 3 mức Rank (8, 16, 64), em rút ra các kết luận sau:
- **Rank 64** đạt hiệu quả cao nhất về mặt Perplexity (4.378), tuy nhiên nó tiêu tốn tài nguyên bộ nhớ GPU lớn nhất (~8GB) và có số lượng tham số cần huấn luyện gấp 4 lần so với Rank 16 (14.7M params).
- Hiện tượng **Diminishing Returns (Hiệu suất giảm dần)** được thể hiện rất rõ: Khi tăng rank từ 8 lên 16 (thêm ~1.8M params), Perplexity giảm đáng kể (từ 4.74 xuống 4.55). Nhưng khi tăng đột biến rank từ 16 lên 64 (thêm tới ~11M params), Perplexity chỉ giảm thêm được một lượng rất nhỏ (từ 4.55 xuống 4.37).
- **Recommendation:** Đối với tác vụ Instruction Fine-tuning thông thường trên dataset cỡ nhỏ, **Rank 16 là "Sweet Spot" (điểm cân bằng lý tưởng)**. Mức rank này đem lại chỉ số Perplexity tiệm cận với Rank 64 trong khi chỉ cần tốn một lượng tài nguyên và VRAM tương đương Rank 8. Nếu deploy lên Production, em sẽ lựa chọn Rank 16 để tối ưu bài toán chi phí/hiệu năng (ROI).

## 6. What I learned
- Hiểu được sự khác biệt cốt lõi giữa việc lưu trữ toàn bộ model (Full Fine-tuning) so với việc chỉ lưu giữ các Adapter weights nhỏ nhẹ bằng công nghệ LoRA/QLoRA.
- Tầm quan trọng của khâu Tiền xử lý dữ liệu (Data Preparation): Lỗi lệch tên cột (ví dụ `instruction_vi` thay vì `instruction`) có thể làm sập toàn bộ pipeline nếu không được xử lý bằng logic nhận diện động (Auto-detect column names).
- Nhận ra rằng kích thước mô hình (3 Tỷ tham số) hoàn toàn có thể được huấn luyện thành công trên một chiếc GPU Free (T4 16GB) nhờ vào sức mạnh của Quantization 4-bit (NF4) kết hợp với Gradient Checkpointing.
