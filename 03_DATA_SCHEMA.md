# Data Schema & Data Validation - VibeSub Extractor

Tài liệu định nghĩa cấu trúc dữ liệu cấu hình cục bộ (`config.json`), các kiểu dữ liệu và các biện pháp bảo vệ dữ liệu chống lỗi ký tự unicode/đường dẫn trên Windows.

---

## 1. Cấu trúc File Cấu hình Local (`config.json`)

File cấu hình này được lưu mặc định trong thư mục cài đặt ứng dụng hoặc thư mục dữ liệu người dùng (`%APPDATA%/VibeSubExtractor/config.json`) để lưu lại trạng thái lựa chọn của người dùng cho các phiên làm việc sau.

```json
{
  "version": "1.0.0",
  "model_settings": {
    "model_size": "base",
    "device": "auto",
    "compute_type": "float16",
    "download_dir": ""
  },
  "transcribe_settings": {
    "default_language": "zh",
    "beam_size": 5,
    "vad_filter": true,
    "min_speech_duration_ms": 250,
    "max_speech_duration_ms": 30000
  },
  "export_settings": {
    "output_format": "srt",
    "output_dir": "",
    "overwrite_existing": true
  },
  "ocr_settings": {
    "ocr_enabled": false,
    "ocr_engine": "paddle",
    "confidence_threshold": 0.5
  },
  "ui_settings": {
    "theme": "dark",
    "font_size": 12,
    "last_used_video_path": ""
  },
  "system_settings": {
    "ffmpeg_path": "",
    "max_threads": 4
  }
}
```

---

## 2. Định nghĩa chi tiết các trường dữ liệu (Data Fields Definition)

### 2.1. Cấu hình Mô hình (`model_settings`)
*   **`model_size`**:
    *   *Kiểu dữ liệu:* String (Enum).
    *   *Giá trị hợp lệ:* `["tiny", "base", "small", "medium", "large-v1", "large-v2", "large-v3"]`.
    *   *Mô tả:* Kích thước mô hình Faster-Whisper. Model càng lớn độ chính xác càng cao nhưng yêu cầu RAM/VRAM càng nhiều và thời gian chạy lâu hơn.
*   **`device`**:
    *   *Kiểu dữ liệu:* String (Enum).
    *   *Giá trị hợp lệ:* `["cpu", "cuda", "auto"]`.
    *   *Mô tả:* Thiết bị xử lý tính toán. `cuda` yêu cầu máy có GPU Nvidia hỗ trợ CUDA. `auto` sẽ tự chọn GPU nếu phát hiện phần cứng tương thích, ngược lại dùng CPU.
*   **`compute_type`**:
    *   *Kiểu dữ liệu:* String (Enum).
    *   *Giá trị hợp lệ:* `["float16", "int8_float16", "int8"]`.
    *   *Mô tả:* Định dạng lượng tử hóa số học (Quantization). `float16` cho GPU tốc độ tối đa, `int8` giảm tải bộ nhớ RAM/VRAM phù hợp với máy yếu.
*   **`download_dir`**:
    *   *Kiểu dữ liệu:* String (Absolute Path).
    *   *Mô tả:* Thư mục lưu trữ model đã tải về. Mặc định trống (sử dụng thư mục cache mặc định của thư viện).

### 2.2. Cấu hình Trích xuất (`transcribe_settings`)
*   **`default_language`**:
    *   *Kiểu dữ liệu:* String (Enum).
    *   *Giá trị hợp lệ:* `["zh", "en", "ja", "ko", "auto"]`.
    *   *Mô tả:* Ngôn ngữ mặc định của âm thanh đầu vào. Chọn cụ thể ngôn ngữ giúp Whisper bỏ qua bước tự nhận diện ngôn ngữ, tăng tốc độ và tránh dịch sai.
*   **`beam_size`**:
    *   *Kiểu dữ liệu:* Integer.
    *   *Ràng buộc:* `1 <= beam_size <= 10` (Mặc định: `5`).
    *   *Mô tả:* Thuật toán tìm kiếm chùm để dự đoán từ tiếp theo. Số càng cao nhận dạng càng chuẩn nhưng chạy chậm hơn.
*   **`vad_filter`**:
    *   *Kiểu dữ liệu:* Boolean (Mặc định: `true`).
    *   *Mô tả:* Bật/tắt bộ lọc hoạt động giọng nói (Voice Activity Detection) để loại bỏ khoảng lặng nhiễu trước khi chạy Whisper.

### 2.3. Cấu hình Xuất bản (`export_settings`)
*   **`output_format`**:
    *   *Kiểu dữ liệu:* String (Enum).
    *   *Giá trị hợp lệ:* `["srt", "txt", "all"]`.
    *   *Mô tả:* Định dạng file kết quả đầu ra.
*   **`output_dir`**:
    *   *Kiểu dữ liệu:* String (Absolute Path).
    *   *Mô tả:* Thư mục lưu file `.srt`/`.txt` sau khi dịch. Nếu để trống, mặc định lưu cùng thư mục với file video gốc.

### 2.4. Cấu hình OCR (`ocr_settings`)
*   **`ocr_enabled`**:
    *   *Kiểu dữ liệu:* Boolean (Mặc định: `false`).
    *   *Mô tả:* Kích hoạt tính năng chụp hình video quét OCR dự phòng.
*   **`ocr_engine`**:
    *   *Kiểu dữ liệu:* String (Enum).
    *   *Giá trị hợp lệ:* `["paddle"]`.
*   **`confidence_threshold`**:
    *   *Kiểu dữ liệu:* Float.
    *   *Ràng buộc:* `0.0 <= confidence_threshold <= 1.0` (Mặc định: `0.5`).
    *   *Mô tả:* Ngưỡng độ tin cậy để ghi nhận chữ quét từ OCR.

---

## 3. Ràng buộc an toàn & Xác thực dữ liệu (Data Validation Rules)

Để đảm bảo ứng dụng không bị crash bất ngờ trên máy tính Windows của người dùng Việt Nam (nơi đường dẫn thư mục chứa tiếng Việt có dấu rất phổ biến), ứng dụng áp dụng các nguyên tắc xác thực và chuyển đổi dữ liệu nghiêm ngặt sau:

### 3.1. Ràng buộc đường dẫn Windows (Path Sanitization)
1.  **Chống lỗi mã hóa Unicode (Unicode Encoding Safety):**
    *   Khi đọc và ghi cấu hình hoặc gọi các lệnh dòng lệnh (subprocess) của FFmpeg, tuyệt đối không dùng phương thức nối chuỗi thủ công đơn giản (ví dụ: `cmd = "ffmpeg -i " + video_path`).
    *   **Giải pháp:** Mọi đường dẫn hệ thống phải được chuyển đổi thông qua lớp `pathlib.Path` trong Python và truyền vào `subprocess.run` dưới dạng một danh sách các tham số (List of arguments). Ví dụ:
        ```python
        import subprocess
        from pathlib import Path
        
        video_path = Path("D:/Phim Việt Nam/Tập 1.mp4").resolve()
        output_wav = Path("D:/Phim Việt Nam/Tập 1.wav").resolve()
        
        # Subprocess tự động xử lý khoảng trắng và unicode trên Windows qua List args
        subprocess.run([
            "ffmpeg", "-i", str(video_path), 
            "-vn", "-acodec", "pcm_s16le", 
            "-ar", "16000", "-ac", "1", 
            str(output_wav), "-y"
        ], check=True, encoding="utf-8")
        ```
2.  **Kiểm tra ký tự cấm trên Windows:**
    *   Khi người dùng tự nhập tên file hoặc thư mục đầu ra, hệ thống tự động lọc bỏ các ký tự đặc biệt không hợp lệ trên Windows: `< > : " / \ | ? *`.
3.  **Xác thực sự tồn tại của thư mục:**
    *   Trước khi bắt đầu trích xuất, ứng dụng sẽ gọi `Path(output_dir).exists()` để kiểm tra. Nếu thư mục không tồn tại, tự động tạo mới (`mkdir(parents=True, exist_ok=True)`). Nếu không thể tạo (ví dụ: ổ đĩa bị khóa, không có quyền admin), ứng dụng sẽ tự động chuyển hướng lưu trữ về thư mục cùng cấp với file video và cảnh báo cho người dùng trên giao diện.

### 3.2. Xác thực File Cấu hình (Pydantic / Manual Validation)
Khi khởi động ứng dụng, chương trình sẽ nạp file `config.json`. Quy trình xác thực được thực hiện như sau:
1.  Nếu file `config.json` không tồn tại hoặc bị lỗi định dạng JSON (corrupted file do người dùng chỉnh sửa tay sai cấu trúc):
    *   Ứng dụng không crash.
    *   Tự động ghi đè lại file cấu hình mặc định (Default Settings).
    *   Ghi log cảnh báo: `[WARNING] Config file not found or corrupted. Resetting to default values.`
2.  Nếu các trường enum trong file json nhận giá trị lạ (ví dụ: `"model_size": "huge"`):
    *   Ứng dụng sẽ tự động hạ cấp giá trị lỗi về giá trị an toàn mặc định (ví dụ: `"base"`).
3.  Nếu không tìm thấy file thực thi `ffmpeg.exe` trong hệ thống (Environment Path) và trường `ffmpeg_path` trong config trống:
    *   Hệ thống kiểm tra thư mục cục bộ `./bin/ffmpeg.exe`.
    *   Nếu vẫn không thấy, giao diện UI sẽ hiển thị một thông báo yêu cầu người dùng trỏ tới file `ffmpeg.exe` hoặc tải bộ FFmpeg tự động thông qua app.
