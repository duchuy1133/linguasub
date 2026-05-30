# Daily Handover - LinguaSub

Tài liệu bàn giao công việc hàng ngày, ghi nhận tiến độ dự án, các file đã tạo, bug tồn đọng và định hướng nhiệm vụ tiếp theo của dự án LinguaSub.

---

## 1. Phiên làm việc: Tự động hóa cài đặt thư viện CUDA GPU (cuDNN & Zlib) cho Windows
*   **Ngày thực hiện:** 28/05/2026
*   **Người thực hiện:** Senior Devops & Automation Engineer / Python Systems Specialist

---

## 2. Context In (Trạng thái đầu phiên)
*   Faster-Whisper (ctranslate2) trên Windows khi bật CUDA GPU thường bị cảnh báo/lỗi thiếu file DLL cục bộ (`cudnn64_8.dll`, `zlibwapi.dll`), buộc phải chuyển sang chạy CPU chậm chạp.
*   Yêu cầu: Viết một đoạn script Python tự động hóa quy trình tải và cài đặt DLL CUDA GPU này vào dự án mà không cần quyền Administrator, tích hợp trực quan nút tải lên giao diện.

---

## 3. Tasks Đã Hoàn Thành Hôm Hôm Nay
*   [x] **Xây dựng Script Độc Lập `install_cuda_libs.py`:**
    *   Tự động tải file zip chứa DLL từ kho lưu trữ độc lập:
        `https://github.com/Purfview/whisper-standalone-win/releases/download/libs/cuDNN_v8.x_with_CUDA_v11.x.zip`
    *   Sử dụng thư viện `urllib.request` để download và hiển thị tiến trình tải theo %.
    *   Sử dụng `zipfile` để giải nén vào thư mục Temp hệ thống, tự động quét và copy toàn bộ các file `.dll` vào thư mục gốc của dự án LinguaSub để Python tự load mà không cần phân quyền hệ thống.
    *   Tự động dọn dẹp file zip và thư mục giải nén tạm sau khi hoàn tất.
*   [x] **Tích hợp nút bấm Cài đặt CUDA GPU trực quan trên UI:**
    *   Tự động kiểm tra sự tồn tại của các DLL CUDA cục bộ trong dự án (`cudnn64_8.dll`, `zlibwapi.dll`) khi khởi động.
    *   Nếu chưa có DLL, hệ thống tự động hiển thị nút màu cam cảnh báo nổi bật **"TẢI THƯ VIỆN CUDA GPU"** ở Sidebar bên trái.
    *   Bấm nút sẽ khởi động một Background Thread tải gói cài đặt (~155MB), hiển thị phần trăm tiến trình thời gian thực ngay trên thanh ProgressBar chính của giao diện.
    *   Nếu cài đặt thành công, thông báo thành công hiển thị và nút bấm tự động ẩn đi (`grid_forget`).
    *   Nếu mất mạng hoặc xảy ra lỗi tải, file tải dở được dọn dẹp và nút bấm đổi sang trạng thái **"TẢI LẠI THƯ VIỆN CUDA"** để người dùng thử lại an toàn.

---

## 4. Danh sách các File đã tạo (Project Brain, Source Code & Dependencies)

| Tên File | Đường dẫn | Nội dung tóm tắt |
| :--- | :--- | :--- |
| `main.py` | [main.py](file:///d:/VibeWorkspace/01_ACTIVE/LINGUASUB-AI/main.py) | File mã nguồn chính chứa giao diện Scrollable Sidebar, cấu hình AI, xử lý preview, cơ chế tự động cài đặt CUDA GPU trực quan, và giải thuật so khớp MSE. |
| `install_cuda_libs.py` | [install_cuda_libs.py](file:///d:/VibeWorkspace/01_ACTIVE/LINGUASUB-AI/install_cuda_libs.py) | Script độc lập giúp người dùng tải, giải nén và cấu hình tự động các file DLL cuDNN + Zlib chạy ngầm cho CUDA trên Windows. |
| `requirements.txt` | [requirements.txt](file:///d:/VibeWorkspace/01_ACTIVE/LINGUASUB-AI/requirements.txt) | Danh sách thư viện giao diện và AI cần thiết (customtkinter, faster-whisper, paddleocr runtime worker). |
| `01_PRD.md` | [01_PRD.md](file:///d:/VibeWorkspace/01_ACTIVE/LINGUASUB-AI/01_PRD.md) | Yêu cầu sản phẩm, chân dung người dùng (Anh Huy - Vibe Coder), User Stories và ma trận tính năng (MoSCoW). |
| `02_SYSTEM_ARCHITECTURE.md` | [02_SYSTEM_ARCHITECTURE.md](file:///d:/VibeWorkspace/01_ACTIVE/LINGUASUB-AI/02_SYSTEM_ARCHITECTURE.md) | Thiết kế hệ thống, cấu trúc thư mục, kiến trúc luồng (Threading), và Design System. |
| `03_DATA_SCHEMA.md` | [03_DATA_SCHEMA.md](file:///d:/VibeWorkspace/01_ACTIVE/LINGUASUB-AI/03_DATA_SCHEMA.md) | Cấu trúc config.json và quy chuẩn xử lý đường dẫn Unicode an toàn trên Windows. |
| `04_MASTER_PLAN.md` | [04_MASTER_PLAN.md](file:///d:/VibeWorkspace/01_ACTIVE/LINGUASUB-AI/04_MASTER_PLAN.md) | Lộ trình thực hiện chi tiết 15 ngày và phân chia công việc cho team 4 người. |
| `05_DAILY_HANDOVER.md` | [05_DAILY_HANDOVER.md](file:///d:/VibeWorkspace/01_ACTIVE/LINGUASUB-AI/05_DAILY_HANDOVER.md) | Báo cáo bàn giao tiến độ hàng ngày (File hiện tại). |
| `06_TEST_CASES.md` | [06_TEST_CASES.md](file:///d:/VibeWorkspace/01_ACTIVE/LINGUASUB-AI/06_TEST_CASES.md) | Bảng kiểm thử các ca biên và lỗi hệ thống cần đề phòng khi lập trình. |
| `README.md` | [README.md](file:///d:/VibeWorkspace/01_ACTIVE/LINGUASUB-AI/README.md) | File README.md tổng quan dự án, hướng dẫn cài đặt và thiết lập môi trường. |

---

## 5. Bug Tồn Đọng (Pending Bugs)
*   **Hiện trạng:** Không có.

---

## 6. Tasks Dự Kiến Cho Phiên Tiếp Theo (Next Steps)
*   **Tích hợp module Dịch thuật (Translation Engine):**
    *   Hỗ trợ dịch tự động phụ đề sau khi quét (Whisper + OCR) sang Tiếng Việt.
    *   Hỗ trợ xuất phụ đề song ngữ (Bilingual SRT).
