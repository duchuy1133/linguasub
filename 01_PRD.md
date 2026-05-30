# Product Requirement Document (PRD) - VibeSub Extractor

Ứng dụng desktop offline chuyên xuất phụ đề từ video, tối ưu hóa cho tiếng Trung, hỗ trợ mở rộng tiếng Anh, Nhật, Hàn.

---

## 1. Mục tiêu dự án
*   **Tên ứng dụng:** VibeSub Extractor
*   **Mục tiêu chính:** Cung cấp một công cụ desktop chạy local hoàn toàn trên hệ điều hành Windows, cho phép người dùng trích xuất âm thanh từ video và chuyển đổi thành văn bản/phụ đề (.SRT, .TXT) một cách nhanh chóng, chính xác bằng công nghệ AI (Faster-Whisper), đi kèm giải pháp OCR dự phòng cho hardsub.
*   **Giá trị cốt lõi:**
    *   **Offline 100%:** Bảo mật dữ liệu tuyệt đối, không gửi video hay audio lên đám mây. Không phát sinh chi phí API hàng tháng.
    *   **Hiệu năng vượt trội:** Sử dụng Faster-Whisper tối ưu hóa tốc độ dịch thuật trên cả GPU và CPU.
    *   **Trải nghiệm mượt mà:** Giao diện hiện đại, trực quan, không bị treo đơ (Not Responding) trong quá trình xử lý nặng.

## 2. Chân dung người dùng (User Persona)
### Anh Huy - Vibe Coder & Subtitler chuyên nghiệp
*   **Đặc điểm:** Thường xuyên phải làm việc với các video tiếng Trung (phim ngắn, video Tiktok, tài liệu kỹ thuật). Anh cần dịch nhanh để hiểu nội dung và biên tập phụ đề.
*   **Vấn đề gặp phải:**
    *   Các công cụ dịch trực tuyến thường giới hạn dung lượng video, yêu cầu kết nối mạng mạnh và có nguy cơ rò rỉ thông tin nội bộ.
    *   Các công cụ offline khác quá phức tạp để cài đặt (yêu cầu cấu hình dòng lệnh Python, cài CUDA driver thủ công rất rắc rối).
    *   Khi chạy các phần mềm dịch nặng, máy tính thường bị đơ giao diện, không thể làm việc khác song song.
    *   Đôi khi video có âm thanh cực kỳ kém, rè hoặc nhạc nền quá to khiến AI Speech-to-Text không nhận diện được, cần quét chữ trực tiếp trên video (hardsub) để đối chiếu.
*   **Kỳ vọng:** Một ứng dụng có giao diện đồ họa đẹp mắt (GUI), cài đặt một lần là chạy, xử lý tốc độ cao và xuất ra file phụ đề chuẩn có mốc thời gian.

---

## 3. User Stories

| ID | Vai trò | Mong muốn | Lý do / Mục tiêu |
| :--- | :--- | :--- | :--- |
| **US-01** | Người dùng | Kéo thả trực tiếp video vào ứng dụng | Tiết kiệm thời gian tìm file qua hộp thoại chọn file truyền thống |
| **US-02** | Người dùng | Lựa chọn ngôn ngữ nguồn (Tiếng Trung, Anh, Nhật, Hàn) | Đảm bảo AI Whisper sử dụng đúng bộ từ điển và mô hình ngôn ngữ phù hợp |
| **US-03** | Người dùng | Chọn kích thước mô hình AI (Tiny, Base, Small, Medium, Large) | Phù hợp với cấu hình phần cứng của máy tính (máy yếu dùng model nhỏ, máy mạnh dùng model lớn) |
| **US-04** | Người dùng | Xem tiến trình dịch thuật (Progress Bar, % hoàn thành, thời gian còn lại) | Biết được khi nào tác vụ hoàn thành và yên tâm ứng dụng vẫn đang chạy ổn định |
| **US-05** | Người dùng | Xem được log chi tiết và preview phụ đề ngay trên ứng dụng | Kiểm tra chất lượng bản dịch sơ bộ trước khi xuất file chính thức |
| **US-06** | Người dùng | Sử dụng OCR dự phòng quét phụ đề cứng trên video | Lấy text khi âm thanh quá nhiễu hoặc không có âm thanh nhưng có chữ |
| **US-07** | Người dùng | Xuất phụ đề định dạng `.SRT` và văn bản `.TXT` | Dễ dàng import vào các phần mềm dựng video như Premiere, CapCut, DaVinci Resolve |

---

## 4. Danh sách tính năng (MoSCoW)

### MUST HAVE (Bắt buộc phải có)
*   **Import Video:** Hỗ trợ kéo thả các định dạng phổ biến như `.mp4`, `.mkv`, `.avi`, `.mov`.
*   **Trích xuất Audio:** Tự động tách luồng âm thanh từ video sang định dạng WAV tạm thời bằng FFmpeg local.
*   **Faster-Whisper Engine:** Tích hợp bộ thư viện Faster-Whisper để nhận dạng giọng nói ngoại tuyến.
*   **Xuất File Phụ Đề:** Lưu kết quả dưới dạng file phụ đề SubRip (`.srt`) có đầy đủ timestamp chuẩn và file text (`.txt`) chứa nội dung thô thuần túy.
*   **Xử lý Đa luồng (Multi-threading):** Đảm bảo quá trình xử lý AI và FFmpeg chạy dưới background thread, giữ cho UI CustomTkinter luôn phản hồi và có thể nhấn "Cancel" bất kỳ lúc nào.
*   **Quản lý Cấu hình Local:** Lưu cài đặt ngôn ngữ mặc định, thư mục xuất file, thiết bị chạy (CPU/GPU) vào file cấu hình local.

### SHOULD HAVE (Nên có)
*   **Video Preview Widget:** Trình phát video mini tích hợp ngay trong app để xem trước video kèm phụ đề vừa trích xuất.
*   **Auto Device Detection:** Tự động phát hiện xem máy tính có card đồ họa NVIDIA (CUDA) hay không để cấu hình chạy GPU mặc định nhằm tăng tốc độ xử lý.
*   **Log Viewer thời gian thực:** Khung hiển thị các câu thoại vừa nhận diện được kèm theo thời gian để người dùng theo dõi tiến độ trực quan.

### COULD HAVE (Có thể có)
*   **OCR Hardsub Extractor:** Sử dụng thư viện OCR cục bộ PaddleOCR để quét các vùng được chọn trên video nhằm trích xuất text từ phụ đề cứng có sẵn.
*   **VAD (Voice Activity Detection):** Tích hợp Silero VAD để lọc bỏ các đoạn im lặng hoặc nhạc nền trước khi đưa vào Whisper, giúp giảm thiểu hiện tượng lặp từ và tăng tốc độ nhận diện.

### WON'T HAVE (Chưa phát triển trong phiên bản này)
*   **Cloud API Integration:** Không tích hợp các dịch vụ trả phí của OpenAI, Google Cloud hay Microsoft Azure để đảm bảo tính riêng tư và tiết kiệm chi phí cho người dùng.
*   **Dịch thuật tự động bằng dịch máy (Machine Translation):** Chưa tích hợp dịch song ngữ (ví dụ từ Trung sang Việt trực tiếp trong app), chỉ tập trung vào việc trích xuất (transcribe) ngôn ngữ gốc chính xác. Tính năng dịch thuật sẽ phát triển ở các phase sau.

---

## 5. Luồng người dùng (User Flow)

```mermaid
graph TD
    A([Khởi động VibeSub Extractor]) --> B[Giao diện chính app]
    B --> C{Kéo thả hoặc Chọn Video}
    C -->|Thành công| D[Hiển thị thông tin Video]
    C -->|Lỗi định dạng| E[Hiển thị cảnh báo lỗi] --> B
    D --> F[Chọn cấu hình trích xuất]
    F --> F1[Chọn Ngôn ngữ: Trung, Anh, Nhật, Hàn...]
    F --> F2[Chọn Whisper Model: Base, Small, Medium...]
    F --> F3[Chọn thiết bị: GPU hoặc CPU]
    F --> G[Nhấn nút 'Bắt đầu trích xuất']
    G --> H[Khởi chạy Background Worker Thread]
    H --> I[FFmpeg tách âm thanh sang WAV tạm]
    I --> J[Faster-Whisper chạy Speech-to-Text]
    J --> K[Gửi cập nhật Progress Bar & Real-time Log về UI]
    K --> L{Người dùng nhấn Cancel?}
    L -->|Có| M[Hủy tác vụ & Giải phóng tài nguyên] --> B
    L -->|Không / Hoàn thành| N[Gộp dữ liệu thành cấu trúc phụ đề]
    N --> O[Xuất file .SRT và .TXT vào thư mục chỉ định]
    O --> P[Hiển thị thông báo thành công & Preview Video]
    P --> Q([Kết thúc tác vụ])
```
