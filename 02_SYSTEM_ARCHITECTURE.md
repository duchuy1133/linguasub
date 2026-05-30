# System Architecture Document - VibeSub Extractor

Tài liệu thiết kế kiến trúc hệ thống, cấu trúc thư mục, thiết kế module và hướng dẫn giao diện (UI Guidelines) cho ứng dụng VibeSub Extractor.

---

## 1. Tech Stack Chi Tiết

*   **Ngôn ngữ lập trình:** Python 3.10+ (Đảm bảo tính ổn định và tương thích tốt nhất với các thư viện AI).
*   **Giao diện người dùng (GUI):**
    *   `customtkinter`: Thư viện bọc ngoài Tkinter cung cấp giao diện Dark/Light mode hiện đại, các widget bo góc và giao diện phẳng thời thượng.
    *   `tkinter.filedialog`: Xử lý hộp thoại chọn file hệ thống.
*   **Xử lý đa phương tiện:**
    *   `FFmpeg`: Công cụ dòng lệnh mạnh mẽ để giải mã video, trích xuất âm thanh (WAV 16kHz Mono - chuẩn đầu vào tối ưu của Whisper).
    *   `subprocess` hoặc `ffmpeg-python`: Wrapper để gọi và kiểm soát FFmpeg trực tiếp từ Python.
*   **Lõi nhận dạng giọng nói (Speech-to-Text):**
    *   `faster-whisper`: Bản phân phối lại của OpenAI Whisper sử dụng CTranslate2 làm backend suy luận. Tốc độ nhanh gấp 4 lần phiên bản gốc của OpenAI trên cùng một cấu hình phần cứng và sử dụng bộ nhớ VRAM cực kỳ tiết kiệm nhờ định dạng lượng tử hóa float16/int8.
*   **Mô-đun OCR dự phòng (Optical Character Recognition):**
    *   `paddleocr`: Dùng để nhận diện chữ trên màn hình (hardsub) khi âm thanh bị mất hoặc quá ồn.
*   **Đa luồng & Đồng bộ hóa (Concurrency):**
    *   `threading`: Tách luồng xử lý AI/FFmpeg khỏi luồng giao diện (Tkinter Main Loop).
    *   `queue.Queue`: Truyền nhận thông điệp, tiến trình xử lý, văn bản nhận dạng thời gian thực giữa Worker Thread và UI Thread một cách an toàn.

---

## 2. Cấu trúc thư mục dự kiến (Directory Structure)

```text
LINGUASUB-AI/
│
├── config/
│   └── config.json           # File lưu cấu hình người dùng (model, ngôn ngữ, output path)
│
├── core/
│   ├── __init__.py
│   ├── audio_extractor.py    # Module gọi FFmpeg để trích xuất audio (16kHz mono WAV)
│   ├── whisper_engine.py     # Module khởi tạo và chạy inference Faster-Whisper
│   ├── ocr_engine.py         # Module phụ trách chụp khung hình video và OCR hardsub
│   └── subtitle_manager.py   # Quản lý format SRT/TXT, xuất file phụ đề và lưu trữ kết quả
│
├── ui/
│   ├── __init__.py
│   ├── app.py                # Điểm khởi chạy của giao diện chính (MainWindow)
│   ├── styles.py             # Định nghĩa bảng màu, font chữ, layout padding
│   │
│   ├── components/           # Các widget thành phần độc lập
│   │   ├── __init__.py
│   │   ├── sidebar.py        # Thanh điều hướng và lựa chọn model/ngôn ngữ
│   │   ├── video_panel.py    # Khu vực import video, kéo thả file
│   │   ├── video_preview.py  # Trình phát video mini dùng tkinter canvas / opencv
│   │   ├── progress_panel.py # Hiển thị thanh tiến trình và nút Cancel
│   │   └── log_console.py    # Log tiến trình và hiển thị phụ đề thời gian thực
│   │
│   └── themes/               # File JSON định nghĩa giao diện CustomTkinter
│       ├── dark.json
│       └── light.json
│
├── utils/
│   ├── __init__.py
│   ├── helpers.py            # Hàm tiện ích (validate file, định dạng thời gian srt)
│   ├── logger.py             # Thiết lập logging ghi nhận log ra file local và UI
│   └── path_resolver.py      # Xử lý đường dẫn đặc biệt (dấu tiếng Việt, khoảng trắng, Windows path)
│
├── bin/                      # Chứa file thực thi FFmpeg cục bộ (tùy chọn nếu không cài toàn hệ thống)
│   ├── ffmpeg.exe
│   └── ffprobe.exe
│
├── models/                   # Thư mục lưu trữ model Faster-Whisper và OCR đã tải xuống
│
├── tests/                    # Thư mục chứa các script test unit và integration
│   ├── test_audio.py
│   ├── test_whisper.py
│   └── test_ocr.py
│
├── requirements.txt          # Danh sách thư viện cần cài đặt
├── main.py                   # Entry point để chạy ứng dụng
└── README.md                 # Hướng dẫn cài đặt và vận hành hệ thống
```

---

## 3. Thiết kế Component và Luồng dữ liệu (Data Flow)

### 3.1. Sơ đồ kiến trúc phân lớp (Layered Architecture)

```
+-------------------------------------------------------------+
|                          UI Layer                           |
|      (AppWindow, Sidebar, VideoPanel, LogConsole, Theme)    |
+-------------------------------------------------------------+
                               |  Gửi tham số cấu hình & Yêu cầu chạy
                               v  Nhận dữ liệu Log, Progress, Output
+-------------------------------------------------------------+
|                    Thread Coordinator Layer                 |
|   (Background Thread, Task Queue, Callback Mechanisms)      |
+-------------------------------------------------------------+
                               |  Quản lý vòng đời tiến trình
                               v
+-------------------------------------------------------------+
|                         Core Layer                          |
| (Audio Extractor, Whisper Engine, OCR Engine, Subtitle Mgr) |
+-------------------------------------------------------------+
                               |  Gọi dịch vụ hệ thống & Thư viện AI
                               v
+-------------------------------------------------------------+
|                     System & Library Layer                  |
|    (FFmpeg Process, Faster-Whisper, PaddleOCR, CUDA/CPU)    |
+-------------------------------------------------------------+
```

### 3.2. Chi tiết Luồng dữ liệu (Data Flow)

1.  **Giai đoạn 1: Chuẩn bị âm thanh (Audio Extraction)**
    *   Đầu vào: File Video (ví dụ: `video.mp4` chứa trong thư mục có dấu như `D:\Phim Trung Quốc\tap1.mp4`).
    *   `PathResolver` sẽ chuẩn hóa đường dẫn để tránh lỗi encode khi gọi Subprocess.
    *   `AudioExtractor` kích hoạt câu lệnh FFmpeg dưới dạng tiến trình con (subprocess):
        `ffmpeg -i "tap1.mp4" -vn -acodec pcm_s16le -ar 16000 -ac 1 "temp_audio.wav" -y`
    *   Đầu ra: File `temp_audio.wav` định dạng PCM 16-bit, tần số lấy mẫu 16kHz, đơn kênh (Mono).

2.  **Giai đoạn 2: Nhận diện giọng nói (Speech-to-Text Inference)**
    *   Đầu vào: File `temp_audio.wav`.
    *   `WhisperEngine` tải mô hình Faster-Whisper chỉ định từ thư mục `/models` vào RAM hoặc VRAM (CUDA).
    *   Gọi phương thức `model.transcribe()` với các tham số: ngôn ngữ nguồn, nhiệt độ (temperature), định dạng chèn khoảng im lặng.
    *   Trong quá trình xử lý, Whisper Engine trả về một Iterator chứa các `Segment`.
    *   Mỗi khi nhận dạng được một `Segment` mới, engine sẽ đẩy thông tin (`start_time`, `end_time`, `text`) vào `Queue` và ghi nhận lên hệ thống `Logger`.

3.  **Giai đoạn 3: Phản hồi UI (Real-time UI Update)**
    *   `ThreadCoordinator` (trong UI layer) liên tục kiểm tra `Queue` bằng phương thức `.after()` của Tkinter (khoảng 100ms một lần).
    *   Nếu có dữ liệu trong Queue:
        *   Cập nhật `LogConsole` hiển thị câu thoại mới nhất.
        *   Cập nhật `ProgressBar` dựa trên tỷ lệ thời gian của segment hiện tại so với tổng thời lượng video.
    *   Nếu có lỗi phát sinh trong worker thread, lỗi này được đóng gói và gửi về UI để hiển thị MessageBox cảnh báo.

4.  **Giai đoạn 4: Xuất bản phụ đề (Post-processing & Export)**
    *   Khi AI hoàn tất việc đọc audio, `SubtitleManager` sẽ tập hợp tất cả các segment.
    *   Thực hiện chuyển đổi thời gian dạng giây (`12.34`) sang định dạng SRT chuẩn (`00:00:12,340`).
    *   Ghi đè hoặc tạo mới file `.srt` và `.txt` vào thư mục `output_dir`.
    *   Xóa file âm thanh tạm `temp_audio.wav` để giải phóng dung lượng đĩa cứng.

---

## 4. Design System & UI Guidelines

Ứng dụng hướng đến trải nghiệm cao cấp, chuyên nghiệp cho lập trình viên và người dùng công nghệ (Tech-savvy). Giao diện sử dụng phong cách **Glassmorphism** kết hợp với **Material Dark Design**.

### 4.1. Bảng màu (Color Palette)

| Trạng thái | Thuộc tính | Dark Mode | Light Mode | Ý nghĩa sử dụng |
| :--- | :--- | :--- | :--- | :--- |
| **Primary** | Accent | `#8A2BE2` (Purple) | `#6A0DAD` (Deep Purple) | Màu nhấn chủ đạo, nút bấm hoạt động, highlight |
| **Secondary** | Active | `#1F6AA5` (Sleek Blue) | `#145374` (Darker Blue) | Nút phụ, bộ lọc cấu hình hoạt động |
| **Background** | Main Window | `#121212` | `#F5F7FA` | Nền chính của toàn bộ cửa sổ ứng dụng |
| **Card / Frame** | Section | `#1E1E1E` | `#FFFFFF` | Nền của các khung chứa chức năng (Sidebar, Console) |
| **Text Primary** | Main Text | `#FFFFFF` | `#1A1A1A` | Chữ tiêu đề, nội dung log, nội dung chính |
| **Text Secondary** | Sub Text | `#A0A0A0` | `#5F6F81` | Nhãn hướng dẫn, mô tả nhỏ, thông tin metadata |
| **Success** | Status | `#2E7D32` | `#4CAF50` | Hiển thị hoàn thành, trạng thái ổn định |
| **Warning / Error** | Status | `#D32F2F` | `#E53935` | Cảnh báo lỗi, dung lượng quá tải, nút dừng khẩn cấp |

### 4.2. Kiểu chữ (Typography)
*   **Font Family chính:** `Segoe UI`, `Arial` (Đảm bảo font hệ thống Windows hiển thị tiếng Việt và tiếng Trung đẹp, không bị lỗi font/mất nét).
*   **Font Family Code / Log Console:** `Consolas`, `Courier New` (Font đơn khoảng cách - monospace, giúp căn dòng thời gian srt thẳng hàng).
*   **Cỡ chữ chuẩn:**
    *   App Title (Tiêu đề ứng dụng): `18px`, Bold.
    *   Section Header (Tiêu đề nhóm): `14px`, Semibold.
    *   Body Text / Button: `12px`, Regular.
    *   Console Output: `11px`, Regular.

### 4.3. Các nguyên tắc tương tác và bố cục (Layout & Interaction)
*   **Kích thước cửa sổ mặc định (Default Window Size):** `1024 x 680` pixel. Hỗ trợ responsive co giãn mượt mà. Kích thước tối thiểu (Min Size): `800 x 550` pixel để tránh vỡ giao diện.
*   **Bo góc (Corner Radius):** Tất cả các Frame, Button, Entry field đều bo góc từ `6px` đến `10px` để tạo cảm giác mềm mại, hiện đại.
*   **Hiệu ứng Hover:** Tất cả các nút tương tác phải thay đổi nhẹ tông màu (sáng lên 10% ở Dark mode hoặc tối đi 10% ở Light mode) khi rê chuột qua.
*   **Trạng thái Disable:** Khi tiến trình trích xuất đang chạy, các nút cấu hình (Chọn ngôn ngữ, Chọn model) phải bị vô hiệu hóa (disabled) và làm mờ để tránh người dùng thay đổi tham số giữa chừng.
