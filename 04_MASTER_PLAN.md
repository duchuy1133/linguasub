# Master Plan & Project Roadmap - VibeSub Extractor

Tài liệu kế hoạch tổng thể phát triển dự án VibeSub Extractor, sơ đồ lộ trình chi tiết theo ngày và phân chia nhiệm vụ cho đội ngũ 4 nhân sự.

---

## 1. Lộ trình phát triển (Roadmap)

Dự án được triển khai trong vòng **3 tuần (15 ngày làm việc)**, chia thành 3 Phase, mỗi Phase tương ứng 1 Sprint kéo dài 5 ngày.

```mermaid
gantt
    title VibeSub Extractor Development Roadmap
    dateFormat  YYYY-MM-DD
    section Phase 1: Core Core
    Setup & Environment       :a1, 2026-06-01, 1d
    FFmpeg Extraction         :a2, after a1, 1d
    Faster-Whisper Engine     :a3, after a2, 1d
    Threading & Queue Core    :a4, after a3, 1d
    Core Tests & Benchmarks   :a5, after a4, 1d
    section Phase 2: UI & Integration
    UI Layout CustomTkinter   :b1, 2026-06-08, 1d
    Widgets & Controls        :b2, after b1, 1d
    UI & Core Integration     :b3, after b2, 1d
    Video Preview Widget      :b4, after b3, 1d
    Theme & Config Management :b5, after b4, 1d
    section Phase 3: OCR & Delivery
    OCR Module Integration    :c1, 2026-06-15, 1d
    Hybrid Subtitle Processor :c2, after c1, 1d
    VRAM & Resource Cleanup   :c3, after c2, 1d
    PyInstaller Packaging     :c4, after c3, 1d
    UAT & Bug fixing & Handover:c5, after c4, 1d
```

### 1.1. Phase 1: Kiến trúc Lõi & Xử lý AI Offline (Sprint 1 - Tuần 1)
*   **Mục tiêu:** Xây dựng thành công lõi xử lý âm thanh, tích hợp Faster-Whisper chạy offline ổn định, giao tiếp đa luồng hoạt động chuẩn xác bằng dòng lệnh test (CLI).
*   **Chi tiết theo ngày:**
    *   **Day 1 (Môi trường & Cơ sở):**
        *   Thiết lập dự án Git, tạo môi trường ảo Python (`venv` hoặc `conda`).
        *   Tạo file `requirements.txt` với các phiên bản thư viện cố định để tránh xung đột dependency.
        *   Cấu hình cơ chế Logger ghi log ra file và ghi log chuẩn hóa.
    *   **Day 2 (Tách âm thanh FFmpeg):**
        *   Phát triển module `core/audio_extractor.py`.
        *   Viết hàm quét tự động tìm FFmpeg trong Windows PATH hoặc thư mục cục bộ `/bin`.
        *   Viết hàm trích xuất âm thanh từ video ra file WAV 16kHz mono. Xử lý triệt để ký tự unicode và khoảng trắng trên đường dẫn Windows.
    *   **Day 3 (Tích hợp Faster-Whisper):**
        *   Xây dựng module `core/whisper_engine.py`.
        *   Viết code tải, khởi tạo và lưu trữ model AI cục bộ.
        *   Viết hàm transcribe chính xác nhận diện lời nói ra danh sách segment kèm timestamp.
    *   **Day 4 (Đa luồng & Giao tiếp):**
        *   Thiết lập cơ chế `threading` chạy worker trích xuất.
        *   Dùng `queue.Queue` để truyền thông điệp (Log, phần trăm hoàn thành, dữ liệu text) từ worker thread về main thread.
    *   **Day 5 (Unit Test & Kiểm thử lõi):**
        *   Viết các test case trong `tests/` để test tách âm thanh, nhận diện Whisper với video ngắn và dài.
        *   Tối ưu hóa tham số `compute_type` (float16 vs int8) để ghi nhận hiệu năng phần cứng CPU/GPU.

### 1.2. Phase 2: Phát triển Giao diện CustomTkinter & Kết nối (Sprint 2 - Tuần 2)
*   **Mục tiêu:** Hoàn thiện giao diện đồ họa (GUI) hiện đại, kết nối UI mượt mà với luồng xử lý AI bên dưới, hoàn tất tính năng phát video preview.
*   **Chi tiết theo ngày:**
    *   **Day 6 (Thiết kế layout UI):**
        *   Xây dựng cửa sổ chính `ui/app.py` sử dụng CustomTkinter.
        *   Phát triển layout gồm Sidebar điều hướng trái và bảng điều khiển chính bên phải.
    *   **Day 7 (Phát triển Widgets):**
        *   Tạo khu vực kéo thả video (Video Panel), các dropdown chọn ngôn ngữ, chọn model.
        *   Tạo thanh Progress Bar và bảng hiển thị Log Console thời gian thực.
    *   **Day 8 (Tích hợp UI & Lõi xử lý):**
        *   Kết nối nút "Bắt đầu trích xuất" với Worker Thread ở Phase 1.
        *   Viết vòng lặp cập nhật UI bằng `.after()` của Tkinter để đọc thông báo từ Queue và hiển thị lên Progress Bar, Log Console.
        *   Xử lý chức năng dừng khẩn cấp (Cancel) an toàn, giải phóng file WAV tạm.
    *   **Day 9 (Trình phát Video Preview):**
        *   Xây dựng component `ui/components/video_preview.py` sử dụng OpenCV hoặc TK Canvas để xem trước video thô.
        *   Tải file phụ đề `.srt` vừa trích xuất và hiển thị đè chữ khớp thời gian lên video preview.
    *   **Day 10 (Giao diện & Cấu hình):**
        *   Lập trình tính năng chuyển đổi Dark/Light mode của CustomTkinter.
        *   Viết cơ chế tự động lưu và tải cấu hình từ file `config.json` khi bật/tắt app.

### 1.3. Phase 3: Module OCR Dự phòng, Tối ưu & Đóng gói (Sprint 3 - Tuần 3)
*   **Mục tiêu:** Tích hợp bộ quét phụ đề cứng OCR, tối ưu hóa giải phóng VRAM, đóng gói ứng dụng thành file `.exe` chạy độc lập trên Windows.
*   **Chi tiết theo ngày:**
    *   **Day 11 (Tích hợp OCR local):**
        *   Phát triển module `core/ocr_engine.py` sử dụng PaddleOCR (tối ưu hóa cao cho chữ tiếng Trung).
        *   Viết hàm chụp khung hình (frame capture) tại các mốc thời gian cố định và nhận diện chữ tại vùng tọa độ được chỉ định trên video.
    *   **Day 12 (Gộp kết quả Hybrid):**
        *   Xây dựng thuật toán gộp kết quả từ Whisper và OCR: Khi âm thanh bị lỗi hoặc im lặng nhưng OCR phát hiện có chữ, hệ thống tự động chèn chữ OCR vào mốc thời gian đó.
    *   **Day 13 (Tối ưu RAM/VRAM):**
        *   Xử lý triệt để giải phóng bộ nhớ của GPU và RAM sau khi hoàn tất tác vụ (Gọi `gc.collect()` và xóa cache của PyTorch/CTranslate2).
        *   Đảm bảo khi tắt app không còn tiến trình chạy ngầm FFmpeg hay AI bị treo trong Task Manager.
    *   **Day 14 (Đóng gói ứng dụng):**
        *   Viết file cấu hình `pyinstaller.spec` để đóng gói toàn bộ mã nguồn Python, thư viện CustomTkinter, các file theme JSON và binary FFmpeg thành một file chạy duy nhất `VibeSubExtractor.exe`.
    *   **Day 15 (UAT, Sửa lỗi & Bàn giao):**
        *   QA Tester chạy thử nghiệm kịch bản biên trên các cấu hình máy tính Windows khác nhau.
        *   Sửa các lỗi giao diện và đóng gói. Bàn giao bộ cài và tài liệu.

---

## 2. Phân chia vai trò nhân sự (Team 4 người)

Để đảm bảo hiệu quả làm việc độc lập và song song, đội ngũ phát triển gồm 4 thành viên với vai trò cụ thể như sau:

### 2.1. Lead / Backend Engineer (Hoàng)
*   **Trách nhiệm chính:** Kiến trúc hệ thống, Quản lý đa luồng (Multi-threading), Xử lý FFmpeg và Quản lý file.
*   **Nhiệm vụ cụ thể:**
    *   Thiết kế cấu trúc dự án và quản lý repository Git.
    *   Viết module trích xuất âm thanh `audio_extractor.py` và quản lý xuất file `subtitle_manager.py`.
    *   Xây dựng cấu trúc điều phối đa luồng `ThreadCoordinator` và quản lý hàng đợi `Queue`.
    *   Đảm bảo xử lý an toàn đường dẫn unicode tiếng Việt trên Windows.

### 2.2. UI/UX CustomTkinter Developer (Lan)
*   **Trách nhiệm chính:** Xây dựng giao diện ứng dụng, hiệu ứng chuyển động, quản lý sự kiện người dùng và thiết kế Theme.
*   **Nhiệm vụ cụ thể:**
    *   Lập trình giao diện CustomTkinter hiện đại, đáp ứng tốt co giãn cửa sổ (Responsive Layout).
    *   Xây dựng các widget Custom Components (Sidebar, Video Panel, Log Console).
    *   Kết nối UI với cơ chế `.after()` để hiển thị log và progress bar thời gian thực từ backend.
    *   Thiết kế và đóng gói file cấu hình Theme Dark/Light mode.

### 2.3. AI / Audio Engineer (Nam)
*   **Trách nhiệm chính:** Tích hợp mô hình nhận diện tiếng nói, cấu hình GPU CUDA, tích hợp module OCR cục bộ và tối ưu hóa tài nguyên phần cứng.
*   **Nhiệm vụ cụ thể:**
    *   Xây dựng module `whisper_engine.py` tích hợp thư viện Faster-Whisper.
    *   Tối ưu cấu hình chạy (lượng tử hóa `int8`/`float16`), phát hiện card đồ họa và cấu hình CUDA driver thích hợp.
    *   Tích hợp thư viện PaddleOCR trong `ocr_engine.py` để quét hardsub.
    *   Xử lý giải phóng bộ nhớ RAM/VRAM sau khi xử lý xong video.

### 2.4. QA / Software Tester (Minh)
*   **Trách nhiệm chính:** Lập kế hoạch kiểm thử, viết code test tự động cho lõi, kiểm thử thủ công giao diện, bắt các lỗi biên và kiểm tra tính ổn định.
*   **Nhiệm vụ cụ thể:**
    *   Viết bộ test case tự động cho module FFmpeg và Faster-Whisper.
    *   Thực hiện kiểm thử biên: Video cực nặng (>1GB), video không âm thanh, video lỗi định dạng.
    *   Kiểm tra khả năng chịu tải của UI khi đang xử lý AI (nhấn thử các nút, kéo giãn màn hình để phát hiện lỗi "Not Responding").
    *   Quản lý danh sách Bug trên file `06_TEST_CASES.md` và kiểm tra lại (re-test) sau khi dev sửa lỗi.
