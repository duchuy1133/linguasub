# Test Cases & Quality Assurance - VibeSub Extractor

Tài liệu thiết lập danh sách các ca kiểm thử cốt lõi cho ứng dụng VibeSub Extractor, tập trung vào các trường hợp biên và xử lý lỗi hệ thống.

---

## Bảng Danh Sách Ca Kiểm Thử Ban Đầu (Test Cases Suite)

| ID | Tên Ca Kiểm Thử | Dữ Liệu Đầu Vào (Input) | Kết Quả Kỳ Vọng (Expected Output) | Kết Quả Thực Tế (Actual) | Trạng Thái (Status) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **TC001** | Trích xuất video không có kênh âm thanh (No Audio Stream) | File video `silent_video.mp4` được tạo không chứa track âm thanh. | - Ứng dụng hiển thị thông báo lỗi rõ ràng: "Không tìm thấy dữ liệu âm thanh trong video này".<br>- Tiến trình dừng an toàn, không crash app.<br>- Xóa các file tạm đã tạo. | *Chưa thực hiện* | **PENDING** |
| **TC002** | Xử lý video định dạng lạ / codec lỗi (Unsupported Codec) | File video `.flv` hoặc `.ogg` bị lỗi mã hóa đầu vào. | - FFmpeg trả về lỗi giải mã.<br>- Ứng dụng bắt được lỗi qua stderr của subprocess.<br>- Log ghi nhận lỗi và UI hiển thị: "Định dạng video hoặc codec không hỗ trợ". | *Chưa thực hiện* | **PENDING** |
| **TC003** | Thiếu công cụ FFmpeg trong hệ thống (Missing FFmpeg) | Xóa file `ffmpeg.exe` trong thư mục `/bin` và xóa khỏi biến môi trường Windows PATH. | - Ứng dụng kiểm tra và phát hiện thiếu FFmpeg khi khởi động hoặc khi nhấn trích xuất.<br>- Hiện thông báo popup: "Không tìm thấy FFmpeg. Vui lòng cấu hình đường dẫn FFmpeg trong cài đặt".<br>- Vô hiệu hóa nút trích xuất. | *Chưa thực hiện* | **PENDING** |
| **TC004** | Xử lý video có dung lượng lớn (Large Video File) | File video `.mp4` có dung lượng `1.5 GB` (thời lượng khoảng 2 tiếng). | - Ứng dụng chạy trích xuất WAV tạm bình thường (nhờ đọc stream thay vì load cả file vào RAM).<br>- Progress bar hiển thị tiến độ chính xác.<br>- UI phản hồi bình thường, không bị đơ giao diện.<br>- Trích xuất thành công file phụ đề đầy đủ. | *Chưa thực hiện* | **PENDING** |
| **TC005** | Đường dẫn chứa ký tự tiếng Việt có dấu và khoảng trắng | File video nằm ở đường dẫn: `D:\Phim Bộ Trung Quốc\Tập 01 - Tiêu Đề Có Dấu.mp4` | - Subprocess của FFmpeg và Faster-Whisper nhận dạng đúng đường dẫn file nhờ chuẩn hóa qua thư viện `pathlib.Path` và mảng đối số.<br>- Đọc và ghi file phụ đề thành công cùng thư mục. | *Chưa thực hiện* | **PENDING** |
| **TC006** | Lỗi kết nối mạng khi tải Model AI lần đầu (Network Timeout) | Máy tính ngắt kết nối Internet (hoặc chặn tường lửa), chọn tải model `Medium` lần đầu tiên. | - Ứng dụng phát hiện không thể kết nối tới máy chủ tải model của Hugging Face.<br>- Hiển thị popup lỗi thân thiện: "Không có kết nối mạng để tải mô hình. Vui lòng kết nối Internet hoặc copy mô hình thủ công vào thư mục /models".<br>- Tiến trình tải dừng lại an toàn. | *Chưa thực hiện* | **PENDING** |
| **TC007** | Lỗi hết bộ nhớ GPU (CUDA Out of Memory) | Máy tính có card đồ họa VRAM 2GB, thực hiện cấu hình chạy model `large-v3` trên thiết bị `cuda`. | - Python bắt được ngoại lệ `torch.cuda.OutOfMemoryError` hoặc lỗi tương ứng từ CTranslate2.<br>- Hiển thị cảnh báo: "Bộ nhớ đồ họa (VRAM) không đủ để chạy model này. Ứng dụng sẽ tự động chuyển sang chạy trên CPU hoặc sử dụng model nhỏ hơn".<br>- Tự động fallback sang chạy CPU hoặc giải phóng RAM/VRAM an toàn. | *Chưa thực hiện* | **PENDING** |
| **TC008** | Nhấn dừng khẩn cấp (Cancel Task) khi đang xử lý | Người dùng nhấn nút "Cancel" khi tiến trình trích xuất Whisper đang chạy ở mức 40%. | - Luồng worker nhận tín hiệu hủy tác vụ qua luồng Threading Event.<br>- Tiến trình con FFmpeg/Inference dừng lập tức.<br>- Giao diện reset về trạng thái ban đầu.<br>- File tạm được dọn dẹp sạch sẽ. | *Chưa thực hiện* | **PENDING** |

---

## Hướng dẫn Kiểm Thử Thủ Công Giao Diện (Manual UI Checklist)

Người thực hiện kiểm thử (QA Tester) cần thực hiện các thao tác thủ công sau để đảm bảo giao diện đạt tiêu chuẩn chất lượng cao:
1.  **Kiểm tra tính phản hồi của cửa sổ (Window Responsiveness):** Khi ứng dụng đang thực hiện nhận diện Whisper (đặc biệt ở các phân đoạn dài), click thử vào thanh tiêu đề, kéo giãn kích thước cửa sổ ứng dụng. Nếu cửa sổ xuất hiện chữ `(Not Responding)` hoặc màn hình bị đục mờ trắng, kiểm thử **THẤT BẠI** (Lỗi khóa luồng UI).
2.  **Kiểm tra tính tương thích Dark/Light Mode:** Chuyển đổi qua lại giữa Dark Mode và Light Mode trong sidebar cài đặt. Kiểm tra xem có nhãn chữ (Label) nào bị trùng màu nền dẫn tới không đọc được chữ hay không.
3.  **Kiểm tra phím tắt và Focus:** Sử dụng phím `Tab` để di chuyển qua các nút bấm, kiểm tra xem viền Focus có hiển thị rõ ràng và nhấn `Enter` có kích hoạt được hành động hay không (Hỗ trợ người dùng thao tác nhanh).
