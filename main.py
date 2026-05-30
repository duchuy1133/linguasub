import os
import json
import re
import sys
import time
import threading
import subprocess
import traceback
import tempfile
import shutil
import platform
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox
import customtkinter as ctk
import cv2
import numpy as np
from PIL import Image, ImageTk

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT", "0")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

# Thiết lập chế độ giao diện
ctk.set_appearance_mode("Dark")
# Cài đặt theme màu cơ bản
ctk.set_default_color_theme("blue")

SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".mkv", ".avi", ".mov", ".flv", ".webm"}
ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

def setup_cuda_dll_paths():
    """Tự động phát hiện và nạp các đường dẫn thư viện DLL CUDA GPU từ nvidia pip packages"""
    if platform.system() != "Windows":
        return
        
    try:
        import importlib.util
        
        # Các package chính thức từ NVIDIA cài đặt qua pip
        cuda_packages = ["nvidia_cublas_cu11", "nvidia_cudnn_cu11"]
        for pkg_name in cuda_packages:
            spec = importlib.util.find_spec(pkg_name)
            if spec and spec.submodule_search_locations:
                pkg_dir = spec.submodule_search_locations[0]
                lib_dir = os.path.join(pkg_dir, "lib")
                if os.path.exists(lib_dir):
                    # Nạp DLL directory (hỗ trợ Python 3.8+)
                    if hasattr(os, "add_dll_directory"):
                        os.add_dll_directory(lib_dir)
                    # Thêm vào PATH để tương thích ngược
                    os.environ["PATH"] = lib_dir + os.path.pathsep + os.environ["PATH"]
                    print(f"[HỆ THỐNG] Đã nạp thành công đường dẫn DLL: {lib_dir}")
    except Exception as e:
        print(f"[CẢNH BÁO] Không thể cấu hình tự động đường dẫn CUDA DLL: {str(e)}")

# Khởi chạy nạp đường dẫn CUDA DLLs ngay khi chạy chương trình
def setup_cuda_dll_paths_runtime():
    """Bo sung duong dan CUDA DLL theo layout package NVIDIA moi."""
    if platform.system() != "Windows":
        return

    try:
        site_packages_dir = Path(sys.executable).resolve().parent / "Lib" / "site-packages"
        nvidia_root = site_packages_dir / "nvidia"

        candidate_dirs = []
        if nvidia_root.exists():
            candidate_dirs.extend(
                [
                    nvidia_root / "cublas" / "bin",
                    nvidia_root / "cudnn" / "bin",
                    nvidia_root / "cuda_nvrtc" / "bin",
                    nvidia_root / "cuda_runtime" / "bin",
                ]
            )

        candidate_dirs.extend(
            [
                site_packages_dir / "nvidia_cublas_cu12" / "lib",
                site_packages_dir / "nvidia_cudnn_cu12" / "lib",
                site_packages_dir / "nvidia_cublas_cu11" / "lib",
                site_packages_dir / "nvidia_cudnn_cu11" / "lib",
                Path(__file__).resolve().parent,
            ]
        )

        seen_dirs = set()
        for lib_dir in candidate_dirs:
            lib_dir = Path(lib_dir)
            if not lib_dir.exists():
                continue

            resolved_dir = str(lib_dir.resolve())
            if resolved_dir in seen_dirs:
                continue
            seen_dirs.add(resolved_dir)

            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(resolved_dir)
            os.environ["PATH"] = resolved_dir + os.path.pathsep + os.environ["PATH"]
    except Exception as exc:
        print(f"[CANH BAO] Khong the bo sung CUDA DLL runtime paths: {exc}")

setup_cuda_dll_paths()
setup_cuda_dll_paths_runtime()

def format_seconds_to_time(seconds):
    """Định dạng giây sang HH:MM:SS"""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"

def format_seconds_to_srt_time(seconds):
    """Định dạng giây sang HH:MM:SS,mmm"""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

def shorten_middle(text, max_length=52):
    """Rút gọn chuỗi dài ở giữa để vẫn đọc được phần đầu/cuối."""
    if len(text) <= max_length:
        return text

    keep_each_side = max(8, (max_length - 3) // 2)
    return f"{text[:keep_each_side]}...{text[-keep_each_side:]}"

class LinguaSubApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        
        # Cấu hình cửa sổ chính
        self.title("LinguaSub - Trích xuất SRT/TXT Offline")
        self.geometry("1400x720")
        self.minsize(1000, 600)
        
        # Trạng thái dữ liệu video & AI
        self.video_path = None
        self.output_dir = None
        self.last_output_folder = None
        self.is_processing = False
        self.is_loading_video = False
        self.processing_thread = None
        self.stop_event = threading.Event()
        self.ffmpeg_process = None
        self.paddle_ocr_process = None
        self.paddle_ocr_temp_dir = None
        self.dependencies_ready = False
        self.system_check_complete = False
        self.log_buffer = []
        self.log_buffer_lock = threading.Lock()
        self.log_flush_after_id = None
        self.console_line_count = 0
        self.max_console_log_lines = 1400
        self.console_trim_target = 1100
        
        # Thông số kỹ thuật video gốc
        self.video_width = None
        self.video_height = None
        self.video_fps = 0.0
        self.video_total_frames = 0
        self.video_duration_sec = 0.0
        self.video_preview_image = None # PIL Image gốc
        self.tk_preview_image = None    # PhotoImage hiển thị trên canvas
        self.preview_current_sec = 0.0
        self.preview_target_sec = 0.0
        self.preview_scrub_after_id = None
        self.preview_request_id = 0
        self.suspend_preview_slider_callback = False
        
        # Tọa độ hình ảnh được scale và vị trí trên canvas
        self.preview_image_x = 0
        self.preview_image_y = 0
        self.scaled_image_width = 0
        self.scaled_image_height = 0
        
        # Biến trạng thái vẽ vùng OCR
        self.ocr_start_x = None
        self.ocr_start_y = None
        self.ocr_rect_id = None
        self.crop_coords = None       # Tọa độ trên UI canvas
        self.video_crop_coords = None # Tọa độ quy đổi ra video gốc
        
        # Thiết lập bố cục grid chính 1x3
        # Cột 0: Sidebar cấu hình (320px)
        # Cột 1: Workspace trung tâm (co giãn)
        # Cột 2: Khối Điều khiển & Kết xuất (300px)
        self.grid_columnconfigure(0, weight=0, minsize=430)
        self.grid_columnconfigure(1, weight=1)
        self.grid_columnconfigure(2, weight=0, minsize=350)
        self.grid_rowconfigure(0, weight=1)
        
        # Khởi tạo giao diện
        self.init_ui()
        
        # Kiểm tra môi trường hệ thống FFmpeg sau khi load UI
        self.after(500, self.check_system_dependencies)
        
    def init_ui(self):
        self.canvas_guide_id = None

        self.sidebar_frame = ctk.CTkFrame(self, fg_color="#1e293b", corner_radius=0, width=430)
        self.sidebar_frame.grid(row=0, column=0, sticky="nsew")
        self.sidebar_frame.grid_columnconfigure(0, weight=1)
        self.sidebar_frame.grid_rowconfigure(0, weight=0)
        self.sidebar_frame.grid_rowconfigure(1, weight=0)
        self.sidebar_frame.grid_rowconfigure(2, weight=0)
        self.sidebar_frame.grid_rowconfigure(3, weight=1)

        self.lbl_title = ctk.CTkLabel(
            self.sidebar_frame,
            text="LINGUASUB",
            font=("Segoe UI", 28, "bold"),
            text_color="#deff9a"
        )
        self.lbl_title.grid(row=0, column=0, padx=20, pady=(30, 2))

        self.lbl_subtitle = ctk.CTkLabel(
            self.sidebar_frame,
            text="Trích xuất phụ đề SRT/TXT từ video",
            font=("Segoe UI", 12, "italic"),
            text_color="#94a3b8"
        )
        self.lbl_subtitle.grid(row=1, column=0, padx=20, pady=(0, 20))

        self.sep_1 = ctk.CTkFrame(self.sidebar_frame, height=2, fg_color="#334155")
        self.sep_1.grid(row=2, column=0, sticky="ew", padx=20, pady=5)

        self.sidebar_scroll_frame = ctk.CTkScrollableFrame(
            self.sidebar_frame,
            fg_color="transparent",
            corner_radius=0,
            width=390
        )
        self.sidebar_scroll_frame.grid(row=3, column=0, sticky="nsew", padx=0, pady=5)
        self.sidebar_scroll_frame.grid_columnconfigure(0, weight=1)

        current_row = 0

        self.lbl_group_video = ctk.CTkLabel(
            self.sidebar_scroll_frame,
            text="VIDEO NGUỒN",
            font=("Segoe UI", 12, "bold"),
            text_color="#cbd5e1"
        )
        self.lbl_group_video.grid(row=current_row, column=0, sticky="w", padx=15, pady=(15, 5))
        current_row += 1

        self.btn_select_video = ctk.CTkButton(
            self.sidebar_scroll_frame,
            text="CHỌN VIDEO",
            font=("Segoe UI", 12, "bold"),
            fg_color="#334155",
            hover_color="#475569",
            text_color="#deff9a",
            border_color="#deff9a",
            border_width=1,
            height=40,
            command=self.select_video
        )
        self.btn_select_video.grid(row=current_row, column=0, sticky="ew", padx=15, pady=10)
        current_row += 1

        self.lbl_video_status = ctk.CTkLabel(
            self.sidebar_scroll_frame,
            text="Chưa chọn video nguồn.\nĐịnh dạng hỗ trợ: .mp4, .mkv, .avi, .mov, .flv, .webm",
            font=("Segoe UI", 11),
            text_color="#64748b",
            wraplength=360,
            justify="left"
        )
        self.lbl_video_status.grid(row=current_row, column=0, sticky="w", padx=15, pady=(0, 15))
        current_row += 1

        self.sep_2 = ctk.CTkFrame(self.sidebar_scroll_frame, height=2, fg_color="#334155")
        self.sep_2.grid(row=current_row, column=0, sticky="ew", padx=10, pady=10)
        current_row += 1

        self.lbl_group_ai = ctk.CTkLabel(
            self.sidebar_scroll_frame,
            text="LUỒNG XỬ LÝ & AI",
            font=("Segoe UI", 12, "bold"),
            text_color="#cbd5e1"
        )
        self.lbl_group_ai.grid(row=current_row, column=0, sticky="w", padx=15, pady=(10, 5))
        current_row += 1

        self.lbl_processing_mode = ctk.CTkLabel(
            self.sidebar_scroll_frame,
            text="Luồng xử lý subtitle:",
            font=("Segoe UI", 11),
            text_color="#94a3b8"
        )
        self.lbl_processing_mode.grid(row=current_row, column=0, sticky="w", padx=15, pady=(5, 2))
        current_row += 1

        self.processing_mode_var = ctk.StringVar(value="Whisper + OCR")
        self.combo_processing_mode = ctk.CTkComboBox(
            self.sidebar_scroll_frame,
            values=["Whisper + OCR", "Chỉ OCR", "Chỉ Whisper"],
            variable=self.processing_mode_var,
            font=("Segoe UI", 12),
            dropdown_font=("Segoe UI", 12),
            fg_color="#1e293b",
            button_color="#334155",
            button_hover_color="#475569",
            text_color="#cbd5e1",
            command=self.update_processing_mode_ui
        )
        self.combo_processing_mode.grid(row=current_row, column=0, sticky="ew", padx=15, pady=(0, 12))
        current_row += 1

        self.lbl_hybrid_strategy = ctk.CTkLabel(
            self.sidebar_scroll_frame,
            text="Chiến lược hybrid:",
            font=("Segoe UI", 11),
            text_color="#94a3b8"
        )
        self.lbl_hybrid_strategy.grid(row=current_row, column=0, sticky="w", padx=15, pady=(0, 2))
        current_row += 1

        self.hybrid_strategy_var = ctk.StringVar(value="OCR trước (Mặc định)")
        self.combo_hybrid_strategy = ctk.CTkComboBox(
            self.sidebar_scroll_frame,
            values=["OCR trước (Mặc định)", "Whisper trước"],
            variable=self.hybrid_strategy_var,
            font=("Segoe UI", 12),
            dropdown_font=("Segoe UI", 12),
            fg_color="#1e293b",
            button_color="#334155",
            button_hover_color="#475569",
            text_color="#cbd5e1",
            command=self.update_processing_mode_ui
        )
        self.combo_hybrid_strategy.grid(row=current_row, column=0, sticky="ew", padx=15, pady=(0, 12))
        current_row += 1

        self.lbl_model = ctk.CTkLabel(
            self.sidebar_scroll_frame,
            text="Mô hình Whisper local:",
            font=("Segoe UI", 11),
            text_color="#94a3b8"
        )
        self.lbl_model.grid(row=current_row, column=0, sticky="w", padx=15, pady=(5, 2))
        current_row += 1

        self.model_var = ctk.StringVar(value="Base (Mặc định)")
        self.combo_model = ctk.CTkComboBox(
            self.sidebar_scroll_frame,
            values=["Tiny (Nhẹ nhất)", "Base (Mặc định)", "Small (Cân bằng)", "Medium (Nặng)", "Large-V3 (Chính xác nhất)"],
            variable=self.model_var,
            font=("Segoe UI", 12),
            dropdown_font=("Segoe UI", 12),
            fg_color="#1e293b",
            button_color="#334155",
            button_hover_color="#475569",
            text_color="#cbd5e1"
        )
        self.combo_model.grid(row=current_row, column=0, sticky="ew", padx=15, pady=(0, 10))
        current_row += 1

        self.lbl_lang = ctk.CTkLabel(
            self.sidebar_scroll_frame,
            text="Ngôn ngữ gốc video / subtitle:",
            font=("Segoe UI", 11),
            text_color="#94a3b8"
        )
        self.lbl_lang.grid(row=current_row, column=0, sticky="w", padx=15, pady=(5, 2))
        current_row += 1

        self.lang_var = ctk.StringVar(value="Tự động phát hiện (Auto)")
        self.combo_lang = ctk.CTkComboBox(
            self.sidebar_scroll_frame,
            values=["Tiếng Trung (ZH)", "Tiếng Anh (EN)", "Tiếng Nhật (JA)", "Tự động phát hiện (Auto)"],
            variable=self.lang_var,
            font=("Segoe UI", 12),
            dropdown_font=("Segoe UI", 12),
            fg_color="#1e293b",
            button_color="#334155",
            button_hover_color="#475569",
            text_color="#cbd5e1"
        )
        self.combo_lang.grid(row=current_row, column=0, sticky="ew", padx=15, pady=(0, 15))
        current_row += 1

        self.gpu_switch_var = ctk.BooleanVar(value=True)
        self.switch_gpu = ctk.CTkSwitch(
            self.sidebar_scroll_frame,
            text="Ưu tiên CUDA GPU (Nvidia)",
            variable=self.gpu_switch_var,
            font=("Segoe UI", 12),
            text_color="#cbd5e1",
            progress_color="#deff9a",
            fg_color="#334155"
        )
        self.switch_gpu.grid(row=current_row, column=0, sticky="w", padx=15, pady=10)
        current_row += 1

        self.sep_3 = ctk.CTkFrame(self.sidebar_scroll_frame, height=2, fg_color="#334155")
        self.sep_3.grid(row=current_row, column=0, sticky="ew", padx=10, pady=10)
        current_row += 1

        self.lbl_group_ocr = ctk.CTkLabel(
            self.sidebar_scroll_frame,
            text="OCR HARDSUB",
            font=("Segoe UI", 12, "bold"),
            text_color="#cbd5e1"
        )
        self.lbl_group_ocr.grid(row=current_row, column=0, sticky="w", padx=15, pady=(10, 5))
        current_row += 1

        self.lbl_ocr_flow_hint = ctk.CTkLabel(
            self.sidebar_scroll_frame,
            text="OCR chạy ở 2 mode có OCR. Hãy tua preview tới đúng cảnh có subtitle rồi khoanh vùng để OCR không bị bỏ qua.",
            font=("Segoe UI", 10),
            text_color="#94a3b8",
            wraplength=360,
            justify="left"
        )
        self.lbl_ocr_flow_hint.grid(row=current_row, column=0, sticky="w", padx=15, pady=(0, 10))
        current_row += 1

        self.lbl_ocr_engine = ctk.CTkLabel(
            self.sidebar_scroll_frame,
            text="OCR backend: PaddleOCR",
            font=("Segoe UI", 11),
            text_color="#94a3b8"
        )
        self.lbl_ocr_engine.grid(row=current_row, column=0, sticky="w", padx=15, pady=(5, 10))
        current_row += 1

        self.lbl_ocr_mode = ctk.CTkLabel(
            self.sidebar_scroll_frame,
            text="Chế độ quét OCR:",
            font=("Segoe UI", 11),
            text_color="#94a3b8"
        )
        self.lbl_ocr_mode.grid(row=current_row, column=0, sticky="w", padx=15, pady=(5, 2))
        current_row += 1

        self.ocr_mode_var = ctk.StringVar(value="Quét nhanh (Bỏ qua frame trùng)")
        self.combo_ocr_mode = ctk.CTkComboBox(
            self.sidebar_scroll_frame,
            values=["Quét chính xác (Đầy đủ)", "Quét nhanh (Bỏ qua frame trùng)"],
            variable=self.ocr_mode_var,
            font=("Segoe UI", 12),
            dropdown_font=("Segoe UI", 12),
            fg_color="#1e293b",
            button_color="#334155",
            button_hover_color="#475569",
            text_color="#cbd5e1"
        )
        self.combo_ocr_mode.grid(row=current_row, column=0, sticky="ew", padx=15, pady=(0, 10))
        current_row += 1

        self.lbl_ocr_status = ctk.CTkLabel(
            self.sidebar_scroll_frame,
            text="OCR đang bật nhưng chưa có vùng quét. Hãy chọn video rồi kéo chuột trên khung hình.",
            font=("Segoe UI", 10),
            text_color="#fbbf24",
            wraplength=360,
            justify="left"
        )
        self.lbl_ocr_status.grid(row=current_row, column=0, sticky="w", padx=15, pady=(0, 20))

        self.workspace_frame = ctk.CTkFrame(self, fg_color="#0f172a", corner_radius=0)
        self.workspace_frame.grid(row=0, column=1, sticky="nsew", padx=2, pady=0)
        self.workspace_frame.grid_rowconfigure(0, weight=3)
        self.workspace_frame.grid_rowconfigure(1, weight=0)
        self.workspace_frame.grid_rowconfigure(2, weight=2)
        self.workspace_frame.grid_columnconfigure(0, weight=1)

        self.canvas_ocr = tk.Canvas(
            self.workspace_frame,
            bg="#020617",
            highlightthickness=1,
            highlightbackground="#1e293b",
            cursor="hand2"
        )
        self.canvas_ocr.grid(row=0, column=0, sticky="nsew", padx=15, pady=(15, 7))
        self.canvas_ocr.bind("<Configure>", self.on_canvas_resize)
        self.canvas_ocr.bind("<Button-1>", self.on_canvas_press)
        self.canvas_ocr.bind("<B1-Motion>", self.on_canvas_drag)
        self.canvas_ocr.bind("<ButtonRelease-1>", self.on_canvas_release)

        self.preview_toolbar = ctk.CTkFrame(self.workspace_frame, fg_color="transparent", corner_radius=0)
        self.preview_toolbar.grid(row=1, column=0, sticky="ew", padx=15, pady=(0, 6))
        self.preview_toolbar.grid_columnconfigure(1, weight=1)

        self.lbl_preview_current = ctk.CTkLabel(
            self.preview_toolbar,
            text="00:00:00",
            font=("Consolas", 11),
            text_color="#94a3b8"
        )
        self.lbl_preview_current.grid(row=0, column=0, sticky="w", padx=(0, 10))

        self.slider_preview = ctk.CTkSlider(
            self.preview_toolbar,
            from_=0,
            to=1,
            number_of_steps=None,
            fg_color="#334155",
            progress_color="#deff9a",
            button_color="#deff9a",
            button_hover_color="#c2df86",
            state="disabled",
            command=self.on_preview_slider_change
        )
        self.slider_preview.grid(row=0, column=1, sticky="ew")
        self.slider_preview.set(0.0)

        self.lbl_preview_total = ctk.CTkLabel(
            self.preview_toolbar,
            text="00:00:00",
            font=("Consolas", 11),
            text_color="#64748b"
        )
        self.lbl_preview_total.grid(row=0, column=2, sticky="e", padx=(10, 0))

        self.lbl_preview_hint = ctk.CTkLabel(
            self.preview_toolbar,
            text="Tua tới đúng cảnh có subtitle rồi kéo chuột trên preview để khoanh vùng OCR.",
            font=("Segoe UI", 10),
            text_color="#64748b",
            justify="left"
        )
        self.lbl_preview_hint.grid(row=1, column=0, columnspan=3, sticky="w", pady=(4, 0))

        self.textbox_console = ctk.CTkTextbox(
            self.workspace_frame,
            font=("Consolas", 12),
            fg_color="#020617",
            text_color="#cbd5e1",
            border_color="#1e293b",
            border_width=1,
            corner_radius=6
        )
        self.textbox_console.grid(row=2, column=0, sticky="nsew", padx=15, pady=(7, 15))
        self.textbox_console.configure(state="disabled")
        self.textbox_console.tag_config("error", foreground="#ef4444")
        self.textbox_console.tag_config("success", foreground="#deff9a")
        self.textbox_console.tag_config("warning", foreground="#fbbf24")
        self.textbox_console.tag_config("info", foreground="#60a5fa")

        self.control_frame = ctk.CTkFrame(self, fg_color="#1e293b", corner_radius=0)
        self.control_frame.grid(row=0, column=2, sticky="nsew")
        self.control_frame.grid_columnconfigure(0, weight=1)
        for row in range(7):
            self.control_frame.grid_rowconfigure(row, weight=0)
        self.control_frame.grid_rowconfigure(7, weight=1)
        self.control_frame.grid_rowconfigure(8, weight=0)

        self.lbl_control_title = ctk.CTkLabel(
            self.control_frame,
            text="XỬ LÝ & KẾT QUẢ",
            font=("Segoe UI", 13, "bold"),
            text_color="#cbd5e1"
        )
        self.lbl_control_title.grid(row=0, column=0, sticky="w", padx=20, pady=(30, 14))

        self.runtime_panel = ctk.CTkFrame(self.control_frame, fg_color="#243247", corner_radius=10)
        self.runtime_panel.grid(row=1, column=0, sticky="ew", padx=20, pady=(0, 12))
        self.runtime_panel.grid_columnconfigure(0, weight=1)

        self.lbl_runtime_title = ctk.CTkLabel(
            self.runtime_panel,
            text="Trạng thái phiên",
            font=("Segoe UI", 11, "bold"),
            text_color="#cbd5e1"
        )
        self.lbl_runtime_title.grid(row=0, column=0, sticky="w", padx=14, pady=(12, 4))

        self.lbl_runtime_status = ctk.CTkLabel(
            self.runtime_panel,
            text="Đang kiểm tra FFmpeg và môi trường xử lý...",
            font=("Segoe UI", 11),
            text_color="#94a3b8",
            wraplength=275,
            justify="left"
        )
        self.lbl_runtime_status.grid(row=1, column=0, sticky="w", padx=14, pady=(0, 6))

        self.lbl_runtime_hint = ctk.CTkLabel(
            self.runtime_panel,
            text="Đầu ra: .srt + .txt | Whisper local + OCR tùy chọn",
            font=("Segoe UI", 10),
            text_color="#64748b",
            wraplength=275,
            justify="left"
        )
        self.lbl_runtime_hint.grid(row=2, column=0, sticky="w", padx=14, pady=(0, 12))

        self.output_panel = ctk.CTkFrame(self.control_frame, fg_color="#243247", corner_radius=10)
        self.output_panel.grid(row=2, column=0, sticky="ew", padx=20, pady=(0, 12))
        self.output_panel.grid_columnconfigure(0, weight=1)

        self.lbl_output_title = ctk.CTkLabel(
            self.output_panel,
            text="Thư mục xuất",
            font=("Segoe UI", 11, "bold"),
            text_color="#cbd5e1"
        )
        self.lbl_output_title.grid(row=0, column=0, sticky="w", padx=14, pady=(12, 4))

        self.lbl_output_path = ctk.CTkLabel(
            self.output_panel,
            text="Mặc định: cùng thư mục video sau khi chọn nguồn.",
            font=("Segoe UI", 10),
            text_color="#94a3b8",
            wraplength=275,
            justify="left"
        )
        self.lbl_output_path.grid(row=1, column=0, sticky="w", padx=14, pady=(0, 12))

        self.progress_panel = ctk.CTkFrame(self.control_frame, fg_color="transparent")
        self.progress_panel.grid(row=3, column=0, sticky="ew", padx=20, pady=10)
        self.progress_panel.grid_columnconfigure(0, weight=1)

        self.lbl_progress = ctk.CTkLabel(
            self.progress_panel,
            text="Sẵn sàng • Đang kiểm tra hệ thống",
            font=("Segoe UI", 11, "bold"),
            text_color="#94a3b8",
            wraplength=275,
            justify="left"
        )
        self.lbl_progress.grid(row=0, column=0, sticky="w", pady=(0, 6))

        self.progress_bar = ctk.CTkProgressBar(
            self.progress_panel,
            progress_color="#deff9a",
            fg_color="#475569",
            height=10
        )
        self.progress_bar.grid(row=1, column=0, sticky="ew")
        self.progress_bar.set(0.0)

        self.btn_action = ctk.CTkButton(
            self.control_frame,
            text="CHỌN VIDEO ĐỂ BẮT ĐẦU",
            font=("Segoe UI", 14, "bold"),
            fg_color="#334155",
            hover_color="#334155",
            text_color="#94a3b8",
            height=50,
            corner_radius=8,
            state="disabled",
            command=self.on_btn_action_click
        )
        self.btn_action.grid(row=4, column=0, sticky="ew", padx=20, pady=(6, 10))

        self.btn_choose_output = ctk.CTkButton(
            self.control_frame,
            text="CHỌN THƯ MỤC XUẤT",
            font=("Segoe UI", 12, "bold"),
            fg_color="#334155",
            hover_color="#475569",
            text_color="#ffffff",
            height=38,
            corner_radius=6,
            command=self.choose_output_folder
        )
        self.btn_choose_output.grid(row=5, column=0, sticky="ew", padx=20, pady=(0, 10))

        self.btn_open_folder = ctk.CTkButton(
            self.control_frame,
            text="MỞ THƯ MỤC XUẤT",
            font=("Segoe UI", 12, "bold"),
            fg_color="#334155",
            hover_color="#475569",
            text_color="#ffffff",
            height=38,
            corner_radius=6,
            command=self.open_output_folder
        )
        self.btn_open_folder.grid(row=6, column=0, sticky="ew", padx=20, pady=(0, 20))

        self.lbl_watermark = ctk.CTkLabel(
            self.control_frame,
            text="LinguaSub local workflow • Faster-Whisper + PaddleOCR",
            font=("Segoe UI", 9, "italic"),
            text_color="#475569"
        )
        self.lbl_watermark.grid(row=8, column=0, sticky="se", padx=20, pady=15)

        self.refresh_output_path_label()
        self.refresh_runtime_hint()
        self.update_processing_mode_ui()
        self.refresh_action_button_state()
        self.render_preview_image()

    def update_runtime_status(self, message, color="#94a3b8"):
        self.after(0, self._update_runtime_status_safe, message, color)

    def _update_runtime_status_safe(self, message, color="#94a3b8"):
        if hasattr(self, "lbl_runtime_status"):
            self.lbl_runtime_status.configure(text=message, text_color=color)

    def get_processing_mode_key(self):
        if not hasattr(self, "processing_mode_var"):
            return "hybrid"

        mode_value = self.processing_mode_var.get()
        if mode_value == "Chỉ OCR":
            return "ocr_only"
        if mode_value == "Chỉ Whisper":
            return "whisper_only"
        return "hybrid"

    def get_hybrid_strategy_key(self):
        if not hasattr(self, "hybrid_strategy_var"):
            return "ocr_first"

        if self.hybrid_strategy_var.get() == "Whisper trước":
            return "whisper_first"
        return "ocr_first"

    def mode_uses_whisper(self):
        return self.get_processing_mode_key() in {"hybrid", "whisper_only"}

    def mode_uses_ocr(self):
        return self.get_processing_mode_key() in {"hybrid", "ocr_only"}

    def get_ocr_backend_label(self, processing_mode=None):
        return "PaddleOCR"

    def refresh_runtime_hint(self):
        self.after(0, self._refresh_runtime_hint_safe)

    def _refresh_runtime_hint_safe(self):
        if not hasattr(self, "lbl_runtime_hint"):
            return

        ocr_backend_label = self.get_ocr_backend_label()

        hybrid_hint = (
            "OCR dựng timeline + Whisper đối chiếu"
            if self.get_hybrid_strategy_key() == "ocr_first"
            else "Whisper dựng timeline + OCR hậu kiểm"
        )
        mode_hint_map = {
            "hybrid": f"Đầu ra: .srt + .txt | Chế độ: Hybrid {ocr_backend_label} + Whisper ({hybrid_hint})",
            "ocr_only": f"Đầu ra: .srt + .txt | Chế độ: Chỉ {ocr_backend_label} từ vùng subtitle đã chọn",
            "whisper_only": "Đầu ra: .srt + .txt | Chế độ: Chỉ Whisper từ audio video",
        }
        self.lbl_runtime_hint.configure(text=mode_hint_map.get(self.get_processing_mode_key(), mode_hint_map["hybrid"]))

    def update_processing_mode_ui(self, _value=None):
        self.after(0, self._update_processing_mode_ui_safe)

    def _update_processing_mode_ui_safe(self):
        self.refresh_runtime_hint()

        if not hasattr(self, "combo_model"):
            return

        if self.is_processing:
            return

        mode_key = self.get_processing_mode_key()
        self.combo_hybrid_strategy.configure(state="normal" if mode_key == "hybrid" else "disabled")
        self.combo_model.configure(state="disabled" if mode_key == "ocr_only" else "normal")
        self.combo_ocr_mode.configure(state="normal" if self.mode_uses_ocr() else "disabled")
        self.update_ocr_status_ui()
        self.refresh_action_button_state()

    def set_progress_state(self, message, progress=None, color="#94a3b8"):
        self.after(0, self._set_progress_state_safe, message, progress, color)

    def _set_progress_state_safe(self, message, progress=None, color="#94a3b8"):
        if hasattr(self, "progress_bar") and progress is not None:
            self.progress_bar.set(max(0.0, min(progress, 1.0)))
        if hasattr(self, "lbl_progress"):
            self.lbl_progress.configure(text=message, text_color=color)

    def update_progress(self, progress_val, remaining_seconds=None, phase="Đang xử lý"):
        self.after(0, self._update_progress_safe, progress_val, remaining_seconds, phase)

    def _update_progress_safe(self, progress_val, remaining_seconds=None, phase="Đang xử lý"):
        self.progress_bar.set(progress_val)
        percent = int(progress_val * 100)

        if progress_val >= 1.0:
            self.lbl_progress.configure(
                text="Hoàn tất • 100% • SRT/TXT đã sẵn sàng",
                text_color="#deff9a"
            )
            return

        if remaining_seconds is None:
            detail_text = f"{phase} • {percent}%"
        else:
            detail_text = f"{phase} • {percent}% • còn khoảng {remaining_seconds}s"

        self.lbl_progress.configure(text=detail_text, text_color="#cbd5e1")

    def yield_cpu_to_ui(self, iteration=None, every=16, delay=0.001):
        if iteration is None:
            time.sleep(delay)
            return

        if every <= 0:
            every = 1

        if iteration % every == 0:
            time.sleep(delay)

    def refresh_action_button_state(self):
        self.after(0, self._refresh_action_button_state_safe)

    def _refresh_action_button_state_safe(self):
        if not hasattr(self, "btn_action"):
            return

        if self.is_processing:
            self.btn_action.configure(
                state="normal",
                fg_color="#ef4444",
                hover_color="#dc2626",
                text_color="#ffffff",
                text="DỪNG LẠI (STOP)"
            )
            return

        if not self.system_check_complete:
            self.btn_action.configure(
                state="disabled",
                fg_color="#334155",
                hover_color="#334155",
                text_color="#94a3b8",
                text="ĐANG KIỂM TRA HỆ THỐNG"
            )
            return

        if self.mode_uses_whisper() and not self.dependencies_ready:
            self.btn_action.configure(
                state="disabled",
                fg_color="#334155",
                hover_color="#334155",
                text_color="#94a3b8",
                text="THIẾU FFMPEG"
            )
            return

        if self.is_loading_video:
            self.btn_action.configure(
                state="disabled",
                fg_color="#334155",
                hover_color="#334155",
                text_color="#94a3b8",
                text="ĐANG NẠP VIDEO"
            )
            return

        if not self.video_path:
            self.btn_action.configure(
                state="disabled",
                fg_color="#334155",
                hover_color="#334155",
                text_color="#94a3b8",
                text="CHỌN VIDEO ĐỂ BẮT ĐẦU"
            )
            return

        self.btn_action.configure(
            state="normal",
            fg_color="#deff9a",
            hover_color="#c2df86",
            text_color="#020617",
            text="BẮT ĐẦU TRÍCH XUẤT"
        )

    def get_effective_output_dir(self, create=False):
        if self.output_dir:
            output_dir = Path(self.output_dir)
        elif self.video_path:
            output_dir = Path(self.video_path).parent
        else:
            output_dir = Path.cwd()

        if create:
            output_dir.mkdir(parents=True, exist_ok=True)

        return output_dir

    def refresh_output_path_label(self):
        self.after(0, self._refresh_output_path_label_safe)

    def _refresh_output_path_label_safe(self):
        if not hasattr(self, "lbl_output_path"):
            return

        if self.output_dir:
            folder_text = f"Thủ công:\n{self.output_dir}"
        elif self.video_path:
            folder_text = f"Mặc định theo video nguồn:\n{self.get_effective_output_dir()}"
        else:
            folder_text = "Mặc định: cùng thư mục video sau khi chọn nguồn."

        self.lbl_output_path.configure(text=shorten_middle(str(folder_text), 120))

    def update_ocr_status_ui(self):
        self.after(0, self._update_ocr_status_ui_safe)

    def _update_ocr_status_ui_safe(self):
        if not hasattr(self, "lbl_ocr_status"):
            return

        mode_key = self.get_processing_mode_key()
        backend_label = self.get_ocr_backend_label(mode_key)

        if mode_key == "whisper_only":
            status_text = "Mode hiện tại chỉ dùng Whisper. OCR sẽ không chạy ở lần xuất này."
            status_color = "#64748b"
        elif not self.video_preview_image:
            status_text = "Mode có OCR đang được chọn. Hãy chọn video rồi kéo chuột trên preview để khoanh vùng subtitle."
            status_color = "#fbbf24"
        elif not self.video_crop_coords:
            if mode_key == "ocr_only":
                status_text = "Chỉ OCR yêu cầu vùng quét subtitle. Hãy kéo chuột trên preview trước khi bắt đầu."
            else:
                status_text = "Whisper + OCR chưa có vùng subtitle. Nếu chạy ngay, app sẽ dùng Whisper trước; khoanh vùng nếu muốn OCR kiểm tra subtitle."
            status_color = "#fbbf24"
        else:
            x1, y1, x2, y2 = self.video_crop_coords
            status_text = f"OCR sẵn sàng trên vùng {x2 - x1}x{y2 - y1}px của video nguồn."
            status_color = "#deff9a"

        if mode_key != "whisper_only":
            if not self.video_preview_image:
                status_text = f"Mode cÃ³ OCR Ä‘ang Ä‘Æ°á»£c chá»n. Backend hiá»‡n táº¡i: {backend_label}. HÃ£y chá»n video rá»“i kÃ©o chuá»™t trÃªn preview Ä‘á»ƒ khoanh vÃ¹ng subtitle."
            elif not self.video_crop_coords:
                if mode_key == "ocr_only":
                    status_text = f"Chá»‰ OCR Ä‘ang dÃ¹ng {backend_label}. HÃ£y kÃ©o chuá»™t trÃªn preview Ä‘á»ƒ chá»n vÃ¹ng subtitle trÆ°á»›c khi báº¯t Ä‘áº§u."
                else:
                    status_text = f"Whisper + OCR chÆ°a cÃ³ vÃ¹ng subtitle. Náº¿u cháº¡y ngay, app sáº½ dÃ¹ng Whisper trÆ°á»›c; khoanh vÃ¹ng náº¿u muá»‘n {backend_label} kiá»ƒm tra subtitle."
            else:
                x1, y1, x2, y2 = self.video_crop_coords
                status_text = f"{backend_label} sáºµn sÃ ng trÃªn vÃ¹ng {x2 - x1}x{y2 - y1}px cá»§a video nguá»“n."

        if mode_key != "whisper_only":
            if not self.video_preview_image:
                status_text = f"OCR mode selected. Backend: {backend_label}. Choose a video and drag on preview to mark subtitle area."
            elif not self.video_crop_coords:
                if mode_key == "ocr_only":
                    status_text = f"OCR-only is using {backend_label}. Drag on preview to select subtitle area before start."
                else:
                    strategy_label = "OCR first" if self.get_hybrid_strategy_key() == "ocr_first" else "Whisper first"
                    status_text = f"Hybrid ({strategy_label}) needs a subtitle area for OCR. Without it, this run will fall back to Whisper-only."
            else:
                x1, y1, x2, y2 = self.video_crop_coords
                status_text = f"{backend_label} ready on area {x2 - x1}x{y2 - y1}px from source video."

        self.lbl_ocr_status.configure(text=status_text, text_color=status_color)

        if not self.is_processing:
            self.combo_ocr_mode.configure(state="normal" if self.mode_uses_ocr() else "disabled")

    def refresh_canvas_cursor(self):
        if hasattr(self, "canvas_ocr"):
            self.canvas_ocr.configure(cursor="tcross" if self.video_preview_image else "hand2")

    def reset_preview_scrubber(self):
        self.preview_request_id += 1
        self.preview_target_sec = 0.0
        self.preview_current_sec = 0.0
        self.video_fps = 0.0
        self.video_total_frames = 0
        self.video_duration_sec = 0.0

        if self.preview_scrub_after_id is not None:
            try:
                self.after_cancel(self.preview_scrub_after_id)
            except Exception:
                pass
            self.preview_scrub_after_id = None

        self.refresh_preview_scrubber_ui()

    def refresh_preview_scrubber_ui(self):
        self.after(0, self._refresh_preview_scrubber_ui_safe)

    def _refresh_preview_scrubber_ui_safe(self):
        if not hasattr(self, "slider_preview"):
            return

        duration_sec = max(0.0, float(self.video_duration_sec or 0.0))
        max_value = max(1.0, duration_sec)
        is_ready = bool(self.video_path and duration_sec > 0 and not self.is_loading_video and not self.is_processing)

        self.slider_preview.configure(from_=0, to=max_value, state="normal" if is_ready else "disabled")

        current_sec = max(0.0, min(float(self.preview_current_sec or 0.0), duration_sec if duration_sec > 0 else max_value))
        self.suspend_preview_slider_callback = True
        self.slider_preview.set(current_sec if is_ready else 0.0)
        self.suspend_preview_slider_callback = False

        self.lbl_preview_current.configure(text=format_seconds_to_time(current_sec), text_color="#cbd5e1" if is_ready else "#64748b")
        self.lbl_preview_total.configure(text=format_seconds_to_time(duration_sec), text_color="#94a3b8" if is_ready else "#475569")

    def on_preview_slider_change(self, value):
        if self.suspend_preview_slider_callback:
            return

        duration_sec = max(0.0, float(self.video_duration_sec or 0.0))
        target_sec = max(0.0, min(float(value or 0.0), duration_sec if duration_sec > 0 else float(value or 0.0)))
        self.preview_target_sec = target_sec

        if hasattr(self, "lbl_preview_current"):
            self.lbl_preview_current.configure(text=format_seconds_to_time(target_sec), text_color="#deff9a")

        if not self.video_path or self.is_loading_video or self.is_processing or duration_sec <= 0:
            return

        if self.preview_scrub_after_id is not None:
            try:
                self.after_cancel(self.preview_scrub_after_id)
            except Exception:
                pass

        self.preview_scrub_after_id = self.after(180, self.request_preview_frame_update)

    def request_preview_frame_update(self):
        self.preview_scrub_after_id = None
        if not self.video_path:
            return

        request_id = self.preview_request_id + 1
        self.preview_request_id = request_id
        video_path_str = os.path.abspath(os.path.normpath(self.video_path))
        target_sec = float(self.preview_target_sec or 0.0)
        fps = float(self.video_fps or 0.0)
        total_frames = int(self.video_total_frames or 0)
        duration_sec = float(self.video_duration_sec or 0.0)

        threading.Thread(
            target=self.load_preview_frame_at_time,
            args=(video_path_str, target_sec, fps, total_frames, duration_sec, request_id),
            daemon=True
        ).start()

    def load_preview_frame_at_time(self, video_path_str, target_sec, fps, total_frames, duration_sec, request_id):
        try:
            frame_image = self.read_preview_frame_image(video_path_str, target_sec, fps, total_frames, duration_sec)
            self.after(0, lambda: self._apply_preview_frame_safe(video_path_str, target_sec, frame_image, request_id))
        except Exception as exc:
            self.after(0, lambda: self._handle_preview_frame_error_safe(video_path_str, exc, request_id))

    def read_preview_frame_image(self, video_path_str, target_sec, fps, total_frames, duration_sec):
        cap = cv2.VideoCapture(video_path_str)
        if not cap.isOpened():
            raise RuntimeError("Không thể mở video để cập nhật preview.")

        try:
            bounded_sec = max(0.0, min(float(target_sec or 0.0), max(0.0, float(duration_sec or 0.0))))
            if fps > 0 and total_frames > 0:
                target_frame_idx = min(total_frames - 1, max(0, int(round(bounded_sec * fps))))
                cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame_idx)
            else:
                cap.set(cv2.CAP_PROP_POS_MSEC, bounded_sec * 1000.0)

            ret, frame = cap.read()
            if not ret and total_frames > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, total_frames - 1))
                ret, frame = cap.read()

            if not ret:
                raise RuntimeError("Không thể đọc khung hình ở vị trí tua đã chọn.")

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            return Image.fromarray(frame_rgb)
        finally:
            cap.release()

    def _apply_preview_frame_safe(self, video_path_str, target_sec, frame_image, request_id):
        if request_id != self.preview_request_id:
            return

        if not self.video_path or os.path.abspath(os.path.normpath(self.video_path)) != video_path_str:
            return

        self.video_preview_image = frame_image
        self.preview_current_sec = float(target_sec or 0.0)
        self.preview_target_sec = self.preview_current_sec
        self.refresh_preview_scrubber_ui()
        self.render_preview_image()

    def _handle_preview_frame_error_safe(self, video_path_str, exc, request_id):
        if request_id != self.preview_request_id:
            return

        if not self.video_path or os.path.abspath(os.path.normpath(self.video_path)) != video_path_str:
            return

        self.log_message(f"[PREVIEW] Không thể cập nhật khung hình tua: {exc}", "warning")
        self.refresh_preview_scrubber_ui()

    def draw_empty_canvas_state(self, canvas_width, canvas_height):
        pad_x = max(40, int(canvas_width * 0.12))
        pad_y = max(35, int(canvas_height * 0.18))
        self.canvas_ocr.create_rectangle(
            pad_x,
            pad_y,
            canvas_width - pad_x,
            canvas_height - pad_y,
            outline="#334155",
            width=2,
            dash=(10, 6)
        )
        self.canvas_ocr.create_text(
            canvas_width / 2,
            canvas_height / 2 - 42,
            text="CHỌN VIDEO NGUỒN",
            fill="#deff9a",
            font=("Segoe UI", 22, "bold")
        )
        self.canvas_ocr.create_text(
            canvas_width / 2,
            canvas_height / 2 + 10,
            text="Bấm vào khung này hoặc nút ở sidebar để mở file video.\nSau khi nạp xong, dùng thanh tua để chọn đúng cảnh rồi kéo chuột khoanh vùng subtitle nếu cần OCR.",
            fill="#94a3b8",
            font=("Segoe UI", 12),
            justify="center"
        )
        self.canvas_ocr.create_text(
            canvas_width / 2,
            canvas_height / 2 + 82,
            text="Đầu ra mặc định: .srt + .txt",
            fill="#64748b",
            font=("Segoe UI", 11)
        )

    def get_canvas_coords(self, video_x, video_y):
        if not self.video_preview_image or not self.video_width or self.scaled_image_width == 0:
            return video_x, video_y

        scale_x = self.scaled_image_width / self.video_width
        scale_y = self.scaled_image_height / self.video_height
        canvas_x = self.preview_image_x + (video_x * scale_x)
        canvas_y = self.preview_image_y + (video_y * scale_y)
        return canvas_x, canvas_y

    def render_crop_overlay(self):
        if not self.video_crop_coords:
            self.ocr_rect_id = None
            return

        v_x1, v_y1, v_x2, v_y2 = self.video_crop_coords
        x1, y1 = self.get_canvas_coords(v_x1, v_y1)
        x2, y2 = self.get_canvas_coords(v_x2, v_y2)
        self.crop_coords = (x1, y1, x2, y2)
        self.ocr_rect_id = self.canvas_ocr.create_rectangle(
            x1,
            y1,
            x2,
            y2,
            outline="#deff9a",
            width=2,
            dash=(4, 4)
        )

    def render_preview_image(self, announce=False):
        if not hasattr(self, "canvas_ocr"):
            return

        canvas_width = self.canvas_ocr.winfo_width()
        canvas_height = self.canvas_ocr.winfo_height()

        if canvas_width <= 1 or canvas_height <= 1:
            self.after(100, lambda: self.render_preview_image(announce))
            return

        self.canvas_ocr.delete("all")

        if not self.video_preview_image:
            self.refresh_canvas_cursor()
            self.draw_empty_canvas_state(canvas_width, canvas_height)
            return

        img_w, img_h = self.video_preview_image.size
        ratio_w = canvas_width / img_w
        ratio_h = canvas_height / img_h
        scale = min(ratio_w, ratio_h)

        new_w = int(img_w * scale)
        new_h = int(img_h * scale)

        try:
            resample_mode = Image.Resampling.LANCZOS
        except AttributeError:
            resample_mode = Image.LANCZOS

        resized_img = self.video_preview_image.resize((new_w, new_h), resample=resample_mode)
        self.tk_preview_image = ImageTk.PhotoImage(resized_img)

        self.preview_image_x = (canvas_width - new_w) / 2
        self.preview_image_y = (canvas_height - new_h) / 2
        self.scaled_image_width = new_w
        self.scaled_image_height = new_h

        self.canvas_ocr.create_image(canvas_width / 2, canvas_height / 2, image=self.tk_preview_image)
        self.render_crop_overlay()
        self.refresh_canvas_cursor()

        self.canvas_ocr.create_rectangle(18, 18, 240, 52, fill="#0f172a", outline="#334155")
        self.canvas_ocr.create_text(
            30,
            35,
            anchor="w",
            text="Khung hình chọn vùng OCR",
            fill="#cbd5e1",
            font=("Segoe UI", 11, "bold")
        )

        if announce:
            self.log_message("[PREVIEW] Đã nạp khung hình video để chọn vùng OCR.", "success")

    def check_system_dependencies(self):
        self.log_message("[HỆ THỐNG] Khởi tạo giao diện LinguaSub thành công.")
        self.log_message("[HỆ THỐNG] Đang kiểm tra các thành phần phụ thuộc...", "info")
        self.update_runtime_status("Đang kiểm tra FFmpeg và môi trường xử lý...", "#94a3b8")
        self.set_progress_state("Sẵn sàng • Đang kiểm tra hệ thống", progress=0.0, color="#94a3b8")

        self.ffmpeg_command = "ffmpeg"
        self.system_check_complete = True

        try:
            startupinfo = None
            if os.name == "nt":
                startupinfo = subprocess.STARTUPINFO()
                startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW

            result = subprocess.run(
                ["ffmpeg", "-version"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                startupinfo=startupinfo,
                timeout=3
            )
            if result.returncode == 0:
                self.dependencies_ready = True
                self.log_message("[HỆ THỐNG] Đã phát hiện FFmpeg trong PATH. Có thể trích xuất audio.", "success")
                self.update_runtime_status("Sẵn sàng trích xuất offline. Hãy chọn video để bắt đầu.", "#deff9a")
                self.set_progress_state("Sẵn sàng • Chọn video để bắt đầu", progress=0.0, color="#94a3b8")
                self.refresh_action_button_state()
                return True
        except Exception:
            pass

        bin_ffmpeg = Path(__file__).parent / "bin" / "ffmpeg.exe"
        if bin_ffmpeg.exists():
            self.ffmpeg_command = str(bin_ffmpeg)
            self.dependencies_ready = True
            self.log_message(f"[HỆ THỐNG] Đã phát hiện FFmpeg cục bộ tại: {bin_ffmpeg}", "success")
            self.update_runtime_status("Sẵn sàng trích xuất offline bằng FFmpeg cục bộ.", "#deff9a")
            self.set_progress_state("Sẵn sàng • Chọn video để bắt đầu", progress=0.0, color="#94a3b8")
            self.refresh_action_button_state()
            return True

        self.dependencies_ready = False
        self.log_message("[LỖI] Không tìm thấy FFmpeg trong PATH hoặc thư mục bin/ của dự án.", "error")
        self.update_runtime_status("Thiếu FFmpeg. Hãy cài FFmpeg hoặc đặt ffmpeg.exe vào thư mục bin/.", "#ef4444")
        self.set_progress_state("Lỗi • Thiếu FFmpeg", progress=0.0, color="#ef4444")
        self.refresh_action_button_state()
        return False

    def load_video_metadata_and_preview(self, video_path):
        video_path_str = os.path.abspath(os.path.normpath(video_path))
        self.log_message(f"[HỆ THỐNG] Đang phân tích video: {Path(video_path_str).name}...", "info")

        try:
            cap = cv2.VideoCapture(video_path_str)
            if not cap.isOpened():
                raise RuntimeError("Không thể mở video bằng OpenCV.")

            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration_sec = total_frames / fps if fps > 0 else 0
            duration_str = format_seconds_to_time(duration_sec)

            preview_frame_idx = int(fps * 2) if total_frames > fps * 2 else 0
            cap.set(cv2.CAP_PROP_POS_FRAMES, preview_frame_idx)
            ret, frame = cap.read()
            cap.release()

            if not ret:
                raise RuntimeError("Không thể đọc khung hình preview từ video.")

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            self.video_preview_image = Image.fromarray(frame_rgb)
            self.video_width = width
            self.video_height = height
            self.video_fps = float(fps or 0.0)
            self.video_total_frames = total_frames
            self.video_duration_sec = float(duration_sec or 0.0)
            self.preview_current_sec = (preview_frame_idx / fps) if fps > 0 else 0.0
            self.preview_target_sec = self.preview_current_sec
            self.crop_coords = None
            self.video_crop_coords = None
            self.ocr_rect_id = None

            metadata_text = f"Độ phân giải: {width}x{height}\nThời lượng: {duration_str} | FPS: {fps:.2f}"
            self.after(
                0,
                self._update_video_metadata_gui,
                Path(video_path_str).name,
                Path(video_path_str).parent,
                metadata_text
            )
            self.after(0, lambda: self.render_preview_image(True))
        except Exception as exc:
            self.log_message(f"[LỖI] Không thể nạp preview video. Chi tiết: {exc}", "error")
            self.after(0, self._reset_preview_gui_on_error)

    def _update_video_metadata_gui(self, file_name, parent_path, metadata_text):
        self.is_loading_video = False
        self.lbl_video_status.configure(
            text=f"Đã chọn: {shorten_middle(file_name, 42)}\nThư mục: {shorten_middle(str(parent_path), 42)}\n{metadata_text}",
            text_color="#deff9a"
        )
        self.log_message(f"[HỆ THỐNG] Nạp video thành công: {file_name}")
        self.update_runtime_status("Đã nạp video. Có thể tua preview, khoanh vùng OCR hoặc bắt đầu trích xuất.", "#deff9a")
        self.refresh_output_path_label()
        self.refresh_preview_scrubber_ui()
        self.update_ocr_status_ui()
        self.refresh_action_button_state()

    def _reset_preview_gui_on_error(self):
        self.is_loading_video = False
        self.video_path = None
        self.reset_preview_scrubber()
        self.video_preview_image = None
        self.tk_preview_image = None
        self.video_width = None
        self.video_height = None
        self.crop_coords = None
        self.video_crop_coords = None
        self.ocr_rect_id = None
        self.lbl_video_status.configure(
            text="Không thể nạp video đã chọn. Hãy thử lại với file khác.",
            text_color="#ef4444"
        )
        self.update_runtime_status("Không thể nạp video. Hãy chọn lại file khác.", "#ef4444")
        self.refresh_output_path_label()
        self.update_ocr_status_ui()
        self.refresh_action_button_state()
        self.render_preview_image()

    def on_canvas_resize(self, event):
        self.render_preview_image()

    def on_canvas_press(self, event):
        if self.is_processing:
            return

        if not self.video_preview_image:
            self.select_video()
            return

        self.ocr_start_x = event.x
        self.ocr_start_y = event.y
        self.render_preview_image()
        self.ocr_rect_id = self.canvas_ocr.create_rectangle(
            self.ocr_start_x,
            self.ocr_start_y,
            self.ocr_start_x,
            self.ocr_start_y,
            outline="#deff9a",
            width=2,
            dash=(4, 4)
        )

    def on_canvas_drag(self, event):
        if not self.video_preview_image or self.ocr_rect_id is None:
            return

        cur_x = max(0, min(event.x, self.canvas_ocr.winfo_width()))
        cur_y = max(0, min(event.y, self.canvas_ocr.winfo_height()))
        self.canvas_ocr.coords(self.ocr_rect_id, self.ocr_start_x, self.ocr_start_y, cur_x, cur_y)

    def on_canvas_release(self, event):
        if not self.video_preview_image or self.ocr_start_x is None or self.ocr_rect_id is None:
            return

        end_x = max(0, min(event.x, self.canvas_ocr.winfo_width()))
        end_y = max(0, min(event.y, self.canvas_ocr.winfo_height()))

        x1 = min(self.ocr_start_x, end_x)
        y1 = min(self.ocr_start_y, end_y)
        x2 = max(self.ocr_start_x, end_x)
        y2 = max(self.ocr_start_y, end_y)

        if (x2 - x1) > 10 and (y2 - y1) > 10:
            v_x1, v_y1 = self.get_video_coords(x1, y1)
            v_x2, v_y2 = self.get_video_coords(x2, y2)
            self.video_crop_coords = (v_x1, v_y1, v_x2, v_y2)
            self.render_preview_image()
            self.log_message(f"[CROP OCR] UI: ({int(x1)}, {int(y1)}) -> ({int(x2)}, {int(y2)})", "info")
            self.log_message(f"[CROP OCR] Video: ({v_x1}, {v_y1}) -> ({v_x2}, {v_y2})", "success")
            self.update_runtime_status("Đã chọn vùng subtitle cho OCR.", "#60a5fa")
        else:
            self.video_crop_coords = None
            self.crop_coords = None
            self.render_preview_image()
            self.log_message("[CROP OCR] Đã hủy vùng quét OCR.", "warning")

        self.ocr_start_x = None
        self.ocr_start_y = None
        self.update_ocr_status_ui()

    def get_video_coords(self, canvas_x, canvas_y):
        if not self.video_preview_image or not self.video_width or self.scaled_image_width == 0:
            return int(canvas_x), int(canvas_y)

        img_x = canvas_x - self.preview_image_x
        img_y = canvas_y - self.preview_image_y
        img_x = max(0, min(img_x, self.scaled_image_width))
        img_y = max(0, min(img_y, self.scaled_image_height))

        scale_x = self.video_width / self.scaled_image_width
        scale_y = self.video_height / self.scaled_image_height
        video_x = int(img_x * scale_x)
        video_y = int(img_y * scale_y)
        return video_x, video_y

    def log_message(self, message, tag=None):
        if message is None:
            return

        should_schedule = False
        with self.log_buffer_lock:
            self.log_buffer.append((str(message), tag))
            if self.log_flush_after_id is None:
                should_schedule = True

        if should_schedule:
            self.log_flush_after_id = self.after(0, self._flush_log_buffer_safe)

    def _flush_log_buffer_safe(self):
        if not hasattr(self, "textbox_console"):
            with self.log_buffer_lock:
                self.log_buffer.clear()
                self.log_flush_after_id = None
            return

        batch_size = 80
        with self.log_buffer_lock:
            pending_batch = self.log_buffer[:batch_size]
            del self.log_buffer[:batch_size]
            has_more = bool(self.log_buffer)
            self.log_flush_after_id = None

        if not pending_batch:
            return

        self.textbox_console.configure(state="normal")
        for message, tag in pending_batch:
            if tag:
                self.textbox_console.insert("end", f"{message}\n", tag)
            else:
                self.textbox_console.insert("end", f"{message}\n")
        self.console_line_count += len(pending_batch)
        if self.console_line_count > self.max_console_log_lines:
            trim_lines = max(1, self.console_line_count - self.console_trim_target)
            self.textbox_console.delete("1.0", f"{trim_lines + 1}.0")
            self.console_line_count = self.console_trim_target
        self.textbox_console.configure(state="disabled")
        self.textbox_console.see("end")

        if has_more:
            self.log_flush_after_id = self.after(12, self._flush_log_buffer_safe)

    def normalize_ocr_text(self, text):
        if not text:
            return ""

        replacements = {
            "“": "\"",
            "”": "\"",
            "‘": "'",
            "’": "'",
            "。": ".",
            "，": ",",
            "：": ":",
            "；": ";",
            "！": "!",
            "？": "?",
        }
        normalized = "".join(replacements.get(ch, ch) for ch in text)
        normalized = re.sub(r"\s+([,.;:?!])", r"\1", normalized)
        normalized = re.sub(r"([,.;:?!])\1+", r"\1", normalized)
        normalized = " ".join(normalized.split())

        if normalized and normalized[0].isalpha():
            normalized = normalized[0].upper() + normalized[1:]

        return normalized

    def get_text_noise_ratio(self, text):
        if not text:
            return 1.0

        allowed_punct = set(".,?!'\":;-()")
        meaningful = 0
        noisy = 0

        for ch in text:
            if ch.isspace():
                continue
            meaningful += 1
            if ch.isalnum() or ch in allowed_punct:
                continue
            if "\u4e00" <= ch <= "\u9fff" or "\u3040" <= ch <= "\u30ff":
                continue
            noisy += 1

        if meaningful == 0:
            return 1.0

        return noisy / meaningful

    def get_text_similarity(self, left_text, right_text):
        left_norm = re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", self.normalize_ocr_text(left_text).casefold())).strip()
        right_norm = re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", self.normalize_ocr_text(right_text).casefold())).strip()

        if not left_norm or not right_norm:
            return 0.0

        return SequenceMatcher(None, left_norm, right_norm).ratio()

    def texts_are_similar(self, left_text, right_text, threshold=0.84):
        return self.get_text_similarity(left_text, right_text) >= threshold

    def get_word_tokens(self, text):
        normalized_text = self.normalize_ocr_text(text).casefold()
        return [token for token in re.split(r"[^\w]+", normalized_text) if token]

    def get_word_overlap_ratio(self, left_text, right_text):
        left_tokens = set(self.get_word_tokens(left_text))
        right_tokens = set(self.get_word_tokens(right_text))
        if not left_tokens or not right_tokens:
            return 0.0

        return len(left_tokens & right_tokens) / min(len(left_tokens), len(right_tokens))

    def get_text_composition_stats(self, text):
        normalized_text = self.normalize_ocr_text(text)
        raw_tokens = re.findall(r"[A-Za-z0-9$']+", normalized_text)
        alnum_chars = [ch for ch in normalized_text if ch.isalnum()]
        letters = sum(1 for ch in alnum_chars if ch.isalpha())
        digits = sum(1 for ch in alnum_chars if ch.isdigit())
        mixed_alnum_tokens = sum(
            1
            for token in raw_tokens
            if any(ch.isalpha() for ch in token) and any(ch.isdigit() for ch in token)
        )
        uppercase_tokens = sum(
            1
            for token in raw_tokens
            if len(token) >= 2 and token.isupper() and any(ch.isalpha() for ch in token)
        )
        return {
            "raw_tokens": raw_tokens,
            "token_count": len(self.get_word_tokens(normalized_text)),
            "letters": letters,
            "digits": digits,
            "digit_ratio": digits / max(len(alnum_chars), 1),
            "mixed_alnum_tokens": mixed_alnum_tokens,
            "uppercase_tokens": uppercase_tokens,
        }

    def is_suspicious_ocr_text(self, text, confidence=0.0, noise_ratio=None, sample_hits=1):
        normalized_text = self.normalize_ocr_text(text)
        if not normalized_text:
            return True

        confidence = float(confidence or 0.0)
        sample_hits = max(1, int(sample_hits or 1))
        noise_ratio = self.get_text_noise_ratio(normalized_text) if noise_ratio is None else float(noise_ratio or 0.0)
        stats = self.get_text_composition_stats(normalized_text)
        raw_tokens = stats["raw_tokens"]
        token_count = stats["token_count"]

        if stats["mixed_alnum_tokens"] >= 1 and confidence < 0.995:
            return True

        if any(token.isdigit() and len(token) >= 4 for token in raw_tokens):
            return True

        if stats["uppercase_tokens"] >= 2 and token_count <= 5 and confidence < 0.995:
            return True

        if stats["digit_ratio"] >= 0.30 and token_count > 1 and confidence < 0.90:
            return True

        if sample_hits <= 1 and token_count <= 2 and noise_ratio > 0.18 and confidence < 0.94:
            return True

        return False

    def should_strip_ocr_edge_token(self, token, whisper_token_set=None, sample_hits=1, position="start", other_word_count=0, full_text=""):
        cleaned_token = (token or "").strip(".,?!:;-")
        if not cleaned_token:
            return False

        whisper_token_set = whisper_token_set or set()
        lowered = cleaned_token.casefold()
        if lowered in whisper_token_set:
            return False

        has_alpha = any(ch.isalpha() for ch in cleaned_token)
        has_digit = any(ch.isdigit() for ch in cleaned_token)

        if has_digit:
            if len(cleaned_token) >= 3:
                return True
            if has_alpha and len(cleaned_token) >= 2:
                return True
            if cleaned_token.isdigit() and other_word_count >= 2 and sample_hits <= 2:
                return True

        if cleaned_token.isupper() and has_alpha and len(cleaned_token) >= 2:
            return True

        if (
            position == "start"
            and sample_hits <= 1
            and other_word_count >= 2
            and has_alpha
            and not has_digit
            and len(cleaned_token) == 1
            and lowered not in {"i", "a"}
        ):
            return True

        if (
            position == "start"
            and sample_hits <= 1
            and other_word_count >= 2
            and has_alpha
            and not has_digit
            and len(cleaned_token) >= 7
            and cleaned_token[0].isupper()
            and cleaned_token[1:].islower()
            and re.match(rf"^{re.escape(cleaned_token)}\s+[A-Z][A-Za-z0-9$']+", full_text)
        ):
            return True

        if (
            position == "end"
            and sample_hits <= 1
            and other_word_count >= 1
            and has_alpha
            and not has_digit
            and len(cleaned_token) <= 2
            and lowered not in {
                "a", "i", "am", "an", "as", "at", "be", "by", "do", "go", "he",
                "if", "in", "is", "it", "me", "my", "no", "of", "oh", "on", "or",
                "so", "to", "up", "us", "we",
            }
        ):
            return True

        if (
            position == "end"
            and sample_hits <= 1
            and has_alpha
            and len(cleaned_token) >= 6
            and re.search(rf"[.!?]\s+{re.escape(cleaned_token)}$", full_text)
        ):
            return True

        return False

    def sanitize_ocr_text_edges(self, text, whisper_text="", sample_hits=1):
        cleaned_text = self.normalize_ocr_text(text)
        if not cleaned_text:
            return ""

        whisper_token_set = set(re.findall(r"[A-Za-z0-9$']+", self.normalize_ocr_text(whisper_text).casefold()))

        if whisper_token_set:
            while True:
                all_tokens = re.findall(r"[A-Za-z0-9$']+", cleaned_text)
                if len(all_tokens) < 3:
                    break
                leading_token = all_tokens[0].casefold()
                next_tokens = [token.casefold() for token in all_tokens[1:3]]
                if leading_token in whisper_token_set or not all(token in whisper_token_set for token in next_tokens):
                    break
                cleaned_text = re.sub(r"^[A-Za-z0-9$']+\s*", "", cleaned_text, count=1).lstrip(" -,:;")

            while True:
                all_tokens = re.findall(r"[A-Za-z0-9$']+", cleaned_text)
                if len(all_tokens) < 3:
                    break
                trailing_token = all_tokens[-1].casefold()
                prev_tokens = [token.casefold() for token in all_tokens[-3:-1]]
                if trailing_token in whisper_token_set or not all(token in whisper_token_set for token in prev_tokens):
                    break
                cleaned_text = re.sub(r"\s*[A-Za-z0-9$']+$", "", cleaned_text, count=1).rstrip(" -,:;")

        while True:
            leading_match = re.match(r"^([A-Za-z0-9$']+)\b", cleaned_text)
            if not leading_match:
                break
            leading_token = leading_match.group(1)
            total_tokens = re.findall(r"[A-Za-z0-9$']+", cleaned_text)
            if not self.should_strip_ocr_edge_token(
                leading_token,
                whisper_token_set=whisper_token_set,
                sample_hits=sample_hits,
                position="start",
                other_word_count=max(0, len(total_tokens) - 1),
                full_text=cleaned_text,
            ):
                break
            cleaned_text = cleaned_text[leading_match.end():].lstrip(" -,:;")

        while True:
            trailing_match = re.search(r"\b([A-Za-z0-9$']+)([.?!])?$", cleaned_text)
            if not trailing_match:
                break
            trailing_token = trailing_match.group(1)
            trailing_punct = trailing_match.group(2) or ""
            total_tokens = re.findall(r"[A-Za-z0-9$']+", cleaned_text)
            if not self.should_strip_ocr_edge_token(
                trailing_token,
                whisper_token_set=whisper_token_set,
                sample_hits=sample_hits,
                position="end",
                other_word_count=max(0, len(total_tokens) - 1),
                full_text=cleaned_text,
            ):
                break
            cleaned_text = cleaned_text[:trailing_match.start(1)].rstrip(" -,:;")
            if trailing_punct and cleaned_text and cleaned_text[-1] not in ".?!":
                cleaned_text = f"{cleaned_text}{trailing_punct}"

        return self.normalize_ocr_text(cleaned_text)

    def build_conservative_whisper_repair_text(self, ocr_text, whisper_text):
        ocr_text = self.normalize_ocr_text(ocr_text)
        whisper_text = self.normalize_ocr_text(whisper_text)
        if not ocr_text or not whisper_text:
            return ""

        ocr_tokens = re.findall(r"[A-Za-z0-9$']+", ocr_text)
        whisper_tokens = re.findall(r"[A-Za-z0-9$']+", whisper_text)
        if not ocr_tokens or not whisper_tokens:
            return ""

        ocr_counts = Counter(token.casefold() for token in ocr_tokens)
        used_counts = Counter()
        shared_tokens = []

        for token in whisper_tokens:
            lowered = token.casefold()
            if lowered not in ocr_counts:
                continue
            if used_counts[lowered] >= ocr_counts[lowered]:
                continue
            shared_tokens.append(token)
            used_counts[lowered] += 1

        if not shared_tokens:
            return ""

        repaired_text = self.normalize_ocr_text(" ".join(shared_tokens))
        if not repaired_text:
            return ""

        punctuation_match = re.search(r"([.?!])$", whisper_text) or re.search(r"([.?!])$", ocr_text)
        if punctuation_match and repaired_text[-1] not in ".?!":
            repaired_text = f"{repaired_text}{punctuation_match.group(1)}"

        return repaired_text

    def texts_are_related(self, left_text, right_text):
        if self.texts_are_similar(left_text, right_text, threshold=0.60):
            return True

        left_norm = self.normalize_ocr_text(left_text).casefold()
        right_norm = self.normalize_ocr_text(right_text).casefold()
        if left_norm and right_norm and (left_norm in right_norm or right_norm in left_norm):
            return True

        return self.get_word_overlap_ratio(left_text, right_text) >= 0.45

    def selected_lang_prefers_cjk(self):
        return self.lang_var.get() in {"Tiếng Trung (ZH)", "Tiếng Nhật (JA)"}

    def resolve_paddleocr_language(self):
        lang_selection = self.lang_var.get()
        if lang_selection == "Tiếng Trung (ZH)":
            return "ch"
        if lang_selection == "Tiếng Nhật (JA)":
            return "japan"
        return "en"

    def get_paddle_ocr_python_path(self):
        paddle_python = Path(__file__).resolve().parent / ".paddle_ocr_env" / "Scripts" / "python.exe"
        if paddle_python.exists():
            return paddle_python
        try:
            import paddleocr  # noqa: F401
            return Path(sys.executable)
        except Exception:
            return None

    def stop_paddle_ocr_worker(self):
        process = getattr(self, "paddle_ocr_process", None)
        if not process:
            return

        try:
            process.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
            process.stdin.flush()
        except Exception:
            pass

        try:
            process.terminate()
            process.wait(timeout=3)
        except Exception:
            pass

        self.paddle_ocr_process = None

        temp_dir = getattr(self, "paddle_ocr_temp_dir", None)
        if temp_dir:
            try:
                shutil.rmtree(temp_dir, ignore_errors=True)
            except Exception:
                pass
            self.paddle_ocr_temp_dir = None

    def clean_paddle_worker_log_line(self, line):
        if not line:
            return ""

        return ANSI_ESCAPE_RE.sub("", str(line)).strip()

    def should_ignore_paddle_worker_log_line(self, line):
        cleaned_line = self.clean_paddle_worker_log_line(line)
        if not cleaned_line:
            return True

        ignored_patterns = (
            "INFO: Could not find files for the given pattern(s).",
            "No ccache found.",
            "warnings.warn(warning_message)",
        )
        if any(pattern in cleaned_line for pattern in ignored_patterns):
            return True

        if "extension_utils.py" in cleaned_line and "UserWarning" in cleaned_line:
            return True

        return False

    def relay_paddle_worker_log_line(self, line):
        cleaned_line = self.clean_paddle_worker_log_line(line)
        if self.should_ignore_paddle_worker_log_line(cleaned_line):
            return

        self.log_message(f"[PADDLE-OCR] {cleaned_line}", "info")

    def start_paddle_ocr_worker(self, use_gpu):
        paddle_python = self.get_paddle_ocr_python_path()
        if not paddle_python:
            raise RuntimeError("Không tìm thấy môi trường .paddle_ocr_env cho PaddleOCR.")

        self.stop_paddle_ocr_worker()

        worker_script = Path(__file__).resolve().parent / "paddle_ocr_worker.py"
        if not worker_script.exists():
            raise RuntimeError("Thiếu file paddle_ocr_worker.py.")

        startupinfo = None
        if os.name == "nt":
            startupinfo = subprocess.STARTUPINFO()
            startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW

        device = "gpu" if use_gpu else "cpu"
        self.paddle_ocr_process = subprocess.Popen(
            [
                str(paddle_python),
                str(worker_script),
                "--lang",
                self.resolve_paddleocr_language(),
                "--device",
                device,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="ignore",
            startupinfo=startupinfo,
        )
        self.paddle_ocr_temp_dir = tempfile.mkdtemp(prefix="paddle_ocr_frames_")

        ready_deadline = time.time() + 90
        while time.time() < ready_deadline:
            line = self.paddle_ocr_process.stdout.readline()
            if not line:
                continue

            stripped = line.strip()
            if stripped == "__READY__":
                self.log_message(f"[OCR] PaddleOCR worker sẵn sàng ({device}).", "success")
                return {"backend": "paddle", "device": device}

            self.relay_paddle_worker_log_line(stripped)

        raise RuntimeError("PaddleOCR worker không phản hồi trong thời gian cho phép.")

    def run_paddle_ocr_request(self, image_path):
        if not self.paddle_ocr_process or not self.paddle_ocr_process.stdin or not self.paddle_ocr_process.stdout:
            raise RuntimeError("PaddleOCR worker chưa được khởi tạo.")

        request_id = int(time.time() * 1000)
        payload = {"cmd": "ocr", "id": request_id, "image_path": str(image_path)}
        self.paddle_ocr_process.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self.paddle_ocr_process.stdin.flush()

        while True:
            line = self.paddle_ocr_process.stdout.readline()
            if not line:
                raise RuntimeError("PaddleOCR worker đã dừng bất ngờ.")

            stripped = line.strip()
            if not stripped:
                continue

            if stripped.startswith("JSON:"):
                response = json.loads(stripped[5:])
                if response.get("id") == request_id:
                    return response
                continue

            self.relay_paddle_worker_log_line(stripped)

    def should_accept_ocr_candidate(self, ocr_text, ocr_confidence, prefer_ocr_language=False, ocr_only=False):
        ocr_text = self.normalize_ocr_text(ocr_text)
        if not ocr_text:
            return False, "empty"

        ocr_confidence = float(ocr_confidence or 0.0)
        ocr_noise = self.get_text_noise_ratio(ocr_text)
        min_confidence = 0.38 if ocr_only else 0.48
        max_noise = 0.48 if ocr_only else 0.42

        if prefer_ocr_language:
            min_confidence = max(0.28, min_confidence - 0.10)
            max_noise += 0.10

        if len(ocr_text) <= 2 and ocr_confidence < 0.85:
            return False, "too_short"

        if ocr_confidence < min_confidence:
            return False, f"low_conf:{ocr_confidence:.2f}"

        if ocr_noise > max_noise:
            return False, f"noisy:{ocr_noise:.2f}"

        return True, "accepted"

    def build_ocr_frame_variants(self, cropped_frame, profile="hybrid"):
        if profile == "hybrid":
            frame_height, frame_width = cropped_frame.shape[:2]
            if frame_width > 1280:
                scale_ratio = 1280 / float(frame_width)
                resized_height = max(48, int(frame_height * scale_ratio))
                cropped_frame = cv2.resize(cropped_frame, (1280, resized_height), interpolation=cv2.INTER_AREA)

        variants = [("raw", cropped_frame)]
        gray_frame = cv2.cvtColor(cropped_frame, cv2.COLOR_BGR2GRAY)
        variants.append(("gray", gray_frame))

        if profile == "hybrid":
            return variants

        upscaled_gray = cv2.resize(gray_frame, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        variants.append(("up_gray", upscaled_gray))

        if self.is_accurate_ocr_mode():
            hsv_frame = cv2.cvtColor(cropped_frame, cv2.COLOR_BGR2HSV)
            yellow_mask = cv2.inRange(hsv_frame, np.array([15, 40, 120]), np.array([45, 255, 255]))
            white_mask = cv2.inRange(hsv_frame, np.array([0, 0, 180]), np.array([180, 80, 255]))
            color_mask = cv2.bitwise_or(yellow_mask, white_mask)
            kernel = np.ones((3, 3), np.uint8)
            color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_CLOSE, kernel)
            color_mask_up = cv2.resize(color_mask, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            _, otsu_up = cv2.threshold(upscaled_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            variants.extend(
                [
                    ("mask", color_mask),
                    ("mask_up", color_mask_up),
                    ("otsu_up", otsu_up),
                ]
            )

        return variants

    def extract_ocr_candidate_from_frame(self, reader, cropped_frame, profile="hybrid", prefer_ocr_language=False, ocr_only=False):
        best_candidates = {}

        for variant_name, variant_frame in self.build_ocr_frame_variants(cropped_frame, profile=profile):
            ocr_result = reader.readtext(variant_frame, detail=1, paragraph=False)
            text_parts = []
            conf_scores = []

            for item in ocr_result:
                if len(item) < 3:
                    continue

                _, text_part, confidence = item
                text_part = str(text_part or "").strip()
                if not text_part:
                    continue

                text_parts.append(text_part)
                try:
                    conf_scores.append(float(confidence))
                except Exception:
                    pass

            merged_text = self.normalize_ocr_text(" ".join(text_parts).strip())
            if not merged_text:
                continue

            confidence_score = sum(conf_scores) / len(conf_scores) if conf_scores else 0.0
            noise_ratio = self.get_text_noise_ratio(merged_text)
            score = confidence_score - (noise_ratio * 0.35)

            if len(merged_text) >= 4:
                score += 0.04
            if " " in merged_text:
                score += 0.02

            candidate = {
                "text": merged_text,
                "confidence": confidence_score,
                "noise": noise_ratio,
                "score": score,
                "variant": variant_name,
            }

            existing_candidate = best_candidates.get(merged_text.casefold())
            if existing_candidate is None or candidate["score"] > existing_candidate["score"]:
                best_candidates[merged_text.casefold()] = candidate

            if profile == "hybrid":
                accepted, _ = self.should_accept_ocr_candidate(
                    merged_text,
                    confidence_score,
                    prefer_ocr_language=prefer_ocr_language,
                    ocr_only=ocr_only,
                )
                if accepted and confidence_score >= 0.72 and noise_ratio <= 0.36:
                    return candidate

        if not best_candidates:
            return {
                "text": "",
                "confidence": 0.0,
                "noise": 1.0,
                "score": -1.0,
                "variant": "none",
            }

        return max(best_candidates.values(), key=lambda item: (item["score"], item["confidence"], len(item["text"])))

    def extract_paddle_candidate_from_frame(self, reader, cropped_frame, prefer_ocr_language=False, ocr_only=False):
        temp_dir = self.paddle_ocr_temp_dir or tempfile.gettempdir()
        gray_frame = cv2.cvtColor(cropped_frame, cv2.COLOR_BGR2GRAY)
        candidate_variants = [("raw", cropped_frame), ("gray", gray_frame)]
        upscaled_gray = cv2.resize(gray_frame, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

        if ocr_only:
            candidate_variants.append(("up_gray", upscaled_gray))

        if self.is_accurate_ocr_mode():
            hsv_frame = cv2.cvtColor(cropped_frame, cv2.COLOR_BGR2HSV)
            yellow_mask = cv2.inRange(hsv_frame, np.array([15, 40, 120]), np.array([45, 255, 255]))
            white_mask = cv2.inRange(hsv_frame, np.array([0, 0, 180]), np.array([180, 80, 255]))
            color_mask = cv2.bitwise_or(yellow_mask, white_mask)
            kernel = np.ones((3, 3), np.uint8)
            color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_CLOSE, kernel)
            color_mask_up = cv2.resize(color_mask, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            _, otsu_up = cv2.threshold(upscaled_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            candidate_variants.extend(
                [
                    ("mask", color_mask),
                    ("mask_up", color_mask_up),
                    ("otsu_up", otsu_up),
                ]
            )

        best_candidate = {
            "text": "",
            "confidence": 0.0,
            "noise": 1.0,
            "score": -1.0,
            "variant": "none",
        }

        for variant_name, variant_frame in candidate_variants:
            image_path = Path(temp_dir) / f"ocr_{time.time_ns()}_{variant_name}.png"
            try:
                cv2.imwrite(str(image_path), variant_frame)
                response = self.run_paddle_ocr_request(image_path)
            finally:
                try:
                    image_path.unlink(missing_ok=True)
                except Exception:
                    pass

            if not response.get("ok"):
                continue

            texts = [str(text).strip() for text in response.get("texts", []) if str(text).strip()]
            scores = []
            for score in response.get("scores", []):
                try:
                    scores.append(float(score))
                except Exception:
                    pass

            merged_text = self.normalize_ocr_text(" ".join(texts).strip())
            if not merged_text:
                continue

            confidence_score = sum(scores) / len(scores) if scores else 0.0
            noise_ratio = self.get_text_noise_ratio(merged_text)
            score = confidence_score - (noise_ratio * 0.28)
            if len(merged_text) >= 4:
                score += 0.04
            if " " in merged_text:
                score += 0.03

            candidate = {
                "text": merged_text,
                "confidence": confidence_score,
                "noise": noise_ratio,
                "score": score,
                "variant": f"paddle_{variant_name}",
            }

            if candidate["score"] > best_candidate["score"]:
                best_candidate = candidate

            accepted, _ = self.should_accept_ocr_candidate(
                merged_text,
                confidence_score,
                prefer_ocr_language=prefer_ocr_language,
                ocr_only=ocr_only,
            )
            if accepted and confidence_score >= 0.90 and noise_ratio <= 0.28:
                return candidate

        return best_candidate

    def get_bounded_crop_frame(self, frame):
        if frame is None or self.video_crop_coords is None:
            return None

        v_x1, v_y1, v_x2, v_y2 = self.video_crop_coords
        h_max, w_max = frame.shape[:2]

        v_x1 = max(0, min(v_x1, w_max))
        v_x2 = max(0, min(v_x2, w_max))
        v_y1 = max(0, min(v_y1, h_max))
        v_y2 = max(0, min(v_y2, h_max))

        if (v_x2 - v_x1) <= 5 or (v_y2 - v_y1) <= 5:
            return None

        return frame[v_y1:v_y2, v_x1:v_x2]

    def get_segment_sample_times(self, segment_start, segment_end, profile="hybrid"):
        duration = max(0.12, segment_end - segment_start)
        if profile == "hybrid":
            if self.is_fast_ocr_mode() or duration < 2.5:
                fractions = [0.22, 0.52, 0.82]
            else:
                fractions = [0.16, 0.38, 0.60, 0.82]

            if duration < 0.9:
                fractions = [0.18, 0.55, 0.85]
        else:
            if self.is_fast_ocr_mode():
                fractions = [0.22, 0.52, 0.82]
            else:
                fractions = [0.12, 0.28, 0.45, 0.62, 0.82]

            if duration < 0.9:
                fractions = [0.20, 0.55, 0.85]

        sample_times = []
        for fraction in fractions:
            sample_time = segment_start + (duration * fraction)
            sample_time = min(segment_end, max(segment_start, sample_time))
            sample_times.append(sample_time)

        return sample_times

    def sample_ocr_candidate_for_segment(self, cap_ocr, reader, segment_start, segment_end, profile="hybrid", prefer_ocr_language=False, whisper_text=""):
        if cap_ocr is None or reader is None or self.video_crop_coords is None:
            return {
                "text": "",
                "confidence": 0.0,
                "noise": 1.0,
                "score": -1.0,
                "variant": "none",
                "sample_count": 0,
            }

        normalized_whisper_text = self.normalize_ocr_text(whisper_text)
        whisper_word_count = len(self.get_word_tokens(normalized_whisper_text))
        candidates = []
        for sample_time in self.get_segment_sample_times(segment_start, segment_end, profile=profile):
            cap_ocr.set(cv2.CAP_PROP_POS_MSEC, sample_time * 1000)
            ret, frame = cap_ocr.read()
            if not ret:
                continue

            cropped_frame = self.get_bounded_crop_frame(frame)
            if cropped_frame is None:
                continue

            candidate = self.extract_paddle_candidate_from_frame(
                reader,
                cropped_frame,
                prefer_ocr_language=prefer_ocr_language,
                ocr_only=(profile == "ocr_only"),
            )
            if candidate["text"]:
                candidate["sample_time"] = sample_time
                if normalized_whisper_text and profile == "hybrid":
                    candidate_word_count = len(self.get_word_tokens(candidate["text"]))
                    candidate["similarity"] = self.get_text_similarity(normalized_whisper_text, candidate["text"])
                    candidate["overlap"] = self.get_word_overlap_ratio(normalized_whisper_text, candidate["text"])
                    candidate["coverage"] = candidate_word_count / max(whisper_word_count, 1) if whisper_word_count else 1.0
                candidates.append(candidate)

        if not candidates:
            return {
                "text": "",
                "confidence": 0.0,
                "noise": 1.0,
                "score": -1.0,
                "variant": "none",
                "sample_count": 0,
            }

        for candidate in candidates:
            repeat_count = sum(
                1 for other_candidate in candidates
                if self.texts_are_similar(candidate["text"], other_candidate["text"], threshold=0.90)
            )
            aggregate_score = candidate["score"] + max(0, repeat_count - 1) * 0.08

            if normalized_whisper_text and profile == "hybrid":
                coverage_ratio = candidate.get("coverage", 0.0)
                aggregate_score += candidate.get("similarity", 0.0) * 0.28
                aggregate_score += candidate.get("overlap", 0.0) * 0.32
                aggregate_score += min(1.0, coverage_ratio) * 0.16

                if whisper_word_count >= 5 and coverage_ratio < 0.55:
                    aggregate_score -= 0.22
                if whisper_word_count >= 8 and coverage_ratio < 0.40:
                    aggregate_score -= 0.30

            candidate["aggregate_score"] = aggregate_score

        best_candidate = max(
            candidates,
            key=lambda item: (item["aggregate_score"], item["confidence"], len(item["text"]))
        )
        best_candidate["sample_count"] = len(candidates)
        return best_candidate

    def merge_adjacent_segments(self, segments, max_gap_seconds=0.35):
        merged_segments = []

        for segment in segments:
            text = self.normalize_ocr_text(segment.get("text", ""))
            if not text:
                continue

            start = float(segment.get("start", 0.0))
            end = float(segment.get("end", start))
            segment_copy = dict(segment)
            segment_copy["start"] = start
            segment_copy["end"] = end
            segment_copy["text"] = text

            if merged_segments:
                prev_segment = merged_segments[-1]
                if start - prev_segment["end"] <= max_gap_seconds and self.texts_are_similar(prev_segment["text"], text):
                    prev_segment["end"] = max(prev_segment["end"], end)
                    if len(text) > len(prev_segment["text"]):
                        prev_segment["text"] = text
                    if "_ocr_confidence" in segment_copy:
                        prev_segment["_ocr_confidence"] = max(float(prev_segment.get("_ocr_confidence", 0.0) or 0.0), float(segment_copy.get("_ocr_confidence", 0.0) or 0.0))
                    if "_ocr_noise" in segment_copy:
                        prev_segment["_ocr_noise"] = min(float(prev_segment.get("_ocr_noise", 1.0) or 1.0), float(segment_copy.get("_ocr_noise", 1.0) or 1.0))
                    if "_ocr_rank" in segment_copy:
                        prev_segment["_ocr_rank"] = max(float(prev_segment.get("_ocr_rank", 0.0) or 0.0), float(segment_copy.get("_ocr_rank", 0.0) or 0.0))
                    if "_ocr_hits" in segment_copy:
                        prev_segment["_ocr_hits"] = int(prev_segment.get("_ocr_hits", 0) or 0) + int(segment_copy.get("_ocr_hits", 0) or 0)
                    continue

            merged_segments.append(segment_copy)

        return merged_segments

    def get_ocr_candidate_rank(self, text, confidence, noise_ratio):
        word_count = len(self.get_word_tokens(text))
        clean_length = len(self.normalize_ocr_text(text))
        return (
            float(confidence)
            - (float(noise_ratio) * 0.30)
            + min(word_count, 8) * 0.03
            + min(clean_length, 40) * 0.002
        )

    def finalize_ocr_event(self, event):
        if not event:
            return None

        sample_hits = int(event.get("sample_hits", 1) or 1)
        best_text = self.sanitize_ocr_text_edges(event.get("best_text", ""), sample_hits=sample_hits)
        if not best_text:
            return None

        token_count = len(self.get_word_tokens(best_text))
        duration = max(0.0, float(event.get("end", 0.0)) - float(event.get("start", 0.0)))
        best_confidence = float(event.get("best_confidence", 0.0))
        best_noise = self.get_text_noise_ratio(best_text)
        best_rank = float(event.get("best_rank", 0.0))

        if sample_hits <= 1 and token_count <= 1 and best_confidence < 0.92:
            return None

        if sample_hits <= 1 and token_count <= 2 and duration <= 0.45 and best_rank < 0.78:
            return None

        if self.is_suspicious_ocr_text(best_text, best_confidence, best_noise, sample_hits) and (sample_hits <= 1 or best_confidence < 0.97):
            return None

        return {
            "start": event["start"],
            "end": event["end"],
            "text": best_text,
            "_ocr_confidence": best_confidence,
            "_ocr_noise": best_noise,
            "_ocr_rank": best_rank,
            "_ocr_hits": sample_hits,
        }

    def should_use_ocr_result(self, whisper_text, ocr_text, ocr_confidence, prefer_ocr_language=False):
        whisper_text = self.normalize_ocr_text((whisper_text or "").strip())
        ocr_text = self.normalize_ocr_text(ocr_text)

        if not ocr_text:
            return False, "empty"

        candidate_ok, candidate_reason = self.should_accept_ocr_candidate(
            ocr_text,
            ocr_confidence,
            prefer_ocr_language=prefer_ocr_language,
            ocr_only=False,
        )
        if not candidate_ok:
            return False, candidate_reason

        if not whisper_text:
            return True, "whisper_empty"

        ocr_noise = self.get_text_noise_ratio(ocr_text)
        whisper_noise = self.get_text_noise_ratio(whisper_text)
        ocr_confidence = float(ocr_confidence or 0.0)
        similarity_ratio = self.get_text_similarity(whisper_text, ocr_text)
        overlap_ratio = self.get_word_overlap_ratio(whisper_text, ocr_text)
        whisper_word_count = len(self.get_word_tokens(whisper_text))
        ocr_word_count = len(self.get_word_tokens(ocr_text))
        word_coverage = ocr_word_count / max(whisper_word_count, 1) if whisper_word_count else 1.0
        char_coverage = len(ocr_text) / max(len(whisper_text), 1) if whisper_text else 1.0

        if whisper_word_count >= 5:
            min_word_coverage = 0.45 if prefer_ocr_language else 0.55
            if word_coverage < min_word_coverage and similarity_ratio < 0.82 and overlap_ratio < 0.72:
                return False, f"too_short:{word_coverage:.2f}"

        if overlap_ratio < 0.38 and similarity_ratio < 0.58:
            return False, f"low_alignment:{similarity_ratio:.2f}/{overlap_ratio:.2f}"

        if prefer_ocr_language:
            if (similarity_ratio >= 0.66 or overlap_ratio >= 0.55) and ocr_confidence >= 0.72 and word_coverage >= 0.45:
                return True, f"prefer_ocr_cjk:{similarity_ratio:.2f}"
            if whisper_noise > (ocr_noise + 0.18) and ocr_confidence >= 0.78 and (similarity_ratio >= 0.52 or overlap_ratio >= 0.46):
                return True, "ocr_cleaner_cjk"
            return False, f"prefer_whisper_cjk:{similarity_ratio:.2f}/{overlap_ratio:.2f}"

        if similarity_ratio >= 0.90 and ocr_confidence >= 0.84 and char_coverage >= 0.65:
            return True, f"strong_match:{similarity_ratio:.2f}"

        if overlap_ratio >= 0.78 and ocr_confidence >= 0.88 and word_coverage >= 0.70:
            return True, f"word_match:{overlap_ratio:.2f}"

        if whisper_noise > (ocr_noise + 0.18) and ocr_confidence >= 0.82 and (similarity_ratio >= 0.66 or overlap_ratio >= 0.58) and word_coverage >= 0.60:
            return True, "ocr_cleaner"

        if whisper_word_count <= 3 and ocr_confidence >= 0.82 and (similarity_ratio >= 0.60 or overlap_ratio >= 0.55):
            return True, "short_whisper"

        return False, f"prefer_whisper:{similarity_ratio:.2f}/{overlap_ratio:.2f}/{word_coverage:.2f}"

    def collect_whisper_word_entries(self, whisper_segments):
        whisper_words = []

        for segment in whisper_segments:
            segment_words = list(getattr(segment, "words", None) or [])
            if not segment_words:
                segment_text = str(getattr(segment, "text", "") or "").strip()
                if not segment_text:
                    continue

                segment_start = float(getattr(segment, "start", 0.0) or 0.0)
                segment_end = float(getattr(segment, "end", segment_start) or segment_start)
                tokens = re.findall(r"\S+", segment_text)
                if not tokens:
                    continue

                duration = max(0.01, segment_end - segment_start)
                word_step = duration / max(len(tokens), 1)
                for token_idx, token in enumerate(tokens):
                    start = segment_start + (word_step * token_idx)
                    end = min(segment_end, start + word_step)
                    whisper_words.append(
                        {
                            "start": float(start),
                            "end": float(end),
                            "word": f"{' ' if token_idx else ''}{token}",
                            "probability": 0.0,
                        }
                    )
                continue

            for word in segment_words:
                start = getattr(word, "start", None)
                end = getattr(word, "end", None)
                token = str(getattr(word, "word", "") or "")
                if start is None or end is None or not token.strip():
                    continue

                whisper_words.append(
                    {
                        "start": float(start),
                        "end": float(end),
                        "word": token,
                        "probability": float(getattr(word, "probability", 0.0) or 0.0),
                    }
                )

        return whisper_words

    def build_text_from_whisper_word_entries(self, whisper_words):
        if not whisper_words:
            return ""

        raw_text = "".join(word_entry.get("word", "") for word_entry in whisper_words).strip()
        return self.normalize_ocr_text(raw_text)

    def transcribe_whisper_with_progress(
        self,
        model,
        transcribe_kwargs,
        phase_label,
        progress_base,
        progress_span,
    ):
        started_at = time.time()
        segments_iter, info = model.transcribe(**transcribe_kwargs)
        total_duration = float(getattr(info, "duration", 0.0) or 0.0)
        language = getattr(info, "language", "unknown")
        language_probability = float(getattr(info, "language_probability", 0.0) or 0.0)

        self.log_message(f"[WHISPER] Ngon ngu phat hien: {language} (do tin cay: {language_probability:.2f})")
        self.log_message(f"[WHISPER] Tong thoi luong video: {total_duration:.2f} giay")
        self.log_message("[WHISPER] Dang doc ket qua theo tung segment de tranh dung UI o cuoi video...", "info")

        segments = []
        last_summary_emit = 0.0
        last_progress_emit = 0.0

        for segment_index, segment in enumerate(segments_iter, start=1):
            if self.stop_event.is_set():
                self.log_message("[HE THONG] Nguoi dung da huy tac vu trong buoc Whisper.", "warning")
                break

            segments.append(segment)
            segment_end = float(getattr(segment, "end", 0.0) or 0.0)
            segment_text = str(getattr(segment, "text", "") or "").strip()
            if segment_text:
                self.log_message(f"[AUDIO-WHISPER] {segment_text}")

            progress_ratio = min(1.0, segment_end / total_duration) if total_duration > 0 else min(0.95, segment_index / 50)
            current_time = time.time()
            if segment_index == 1 or (current_time - last_progress_emit) >= 0.25:
                elapsed = max(0.1, current_time - started_at)
                remaining_sec = None
                if progress_ratio > 0:
                    remaining_sec = max(0, int(elapsed * (1 - progress_ratio) / progress_ratio))
                self.update_progress(progress_base + (progress_span * progress_ratio), remaining_sec, phase=phase_label)
                last_progress_emit = current_time

            if segment_index == 1 or segment_index % 5 == 0 or (current_time - last_summary_emit) >= 4.0:
                if total_duration > 0:
                    self.log_message(
                        f"[WHISPER] Da nhan {segment_index} segment, toi {format_seconds_to_time(segment_end)} / {format_seconds_to_time(total_duration)}.",
                        "info",
                    )
                else:
                    self.log_message(f"[WHISPER] Da nhan {segment_index} segment.", "info")
                last_summary_emit = current_time

            self.yield_cpu_to_ui(segment_index, every=2, delay=0.001)

        self.log_message(f"[WHISPER] Hoan tat nhan dang: {len(segments)} segment.", "success")
        return segments, info, total_duration

    def split_whisper_text_for_fusion(self, text, max_chars=34, prefer_cjk=False):
        text = self.normalize_ocr_text(text)
        if not text:
            return []

        if prefer_cjk:
            chunks = []
            current = ""
            for ch in text:
                current += ch
                if len(current) >= max_chars or ch in "。！？!?":
                    chunks.append(current.strip())
                    current = ""
            if current.strip():
                chunks.append(current.strip())
            return [chunk for chunk in chunks if chunk]

        words = text.split()
        chunks = []
        current_words = []
        for word in words:
            candidate = " ".join(current_words + [word])
            if current_words and len(candidate) > max_chars:
                chunks.append(" ".join(current_words))
                current_words = [word]
            else:
                current_words.append(word)
        if current_words:
            chunks.append(" ".join(current_words))
        return [chunk.strip() for chunk in chunks if chunk.strip()]

    def build_whisper_entries_for_fusion(self, whisper_segments, prefer_cjk=False):
        entries = []
        for segment in whisper_segments or []:
            start = float(getattr(segment, "start", 0.0) if not isinstance(segment, dict) else segment.get("start", 0.0))
            end = float(getattr(segment, "end", start) if not isinstance(segment, dict) else segment.get("end", start))
            text = getattr(segment, "text", "") if not isinstance(segment, dict) else segment.get("text", "")
            chunks = self.split_whisper_text_for_fusion(text, prefer_cjk=prefer_cjk)
            if not chunks:
                continue

            duration = max(0.2, end - start)
            weights = [max(1, len(self.match_text_norm_for_fusion(chunk))) for chunk in chunks]
            total_weight = max(1, sum(weights))
            consumed_weight = 0
            for idx, chunk in enumerate(chunks):
                chunk_start = start + duration * (consumed_weight / total_weight)
                consumed_weight += weights[idx]
                if idx == len(chunks) - 1:
                    chunk_end = end
                else:
                    chunk_end = start + duration * (consumed_weight / total_weight)
                if chunk_end <= chunk_start:
                    chunk_end = min(end, chunk_start + 0.05)
                entries.append({"start": chunk_start, "end": chunk_end, "text": chunk})
        return entries

    def entry_overlap_for_fusion(self, left_entry, right_entry, padding=0.0):
        left_start = float(left_entry["start"]) - padding
        left_end = float(left_entry["end"]) + padding
        right_start = float(right_entry["start"])
        right_end = float(right_entry["end"])
        return max(0.0, min(left_end, right_end) - max(left_start, right_start))

    def match_text_norm_for_fusion(self, text):
        text = self.normalize_ocr_text(text)
        text = re.sub(r"[\s,.;:!?，。！？；：、\"'“”‘’()\[\]{}<>《》【】（）]", "", text)
        return text.casefold()

    def clean_ocr_text_for_fusion(self, text, whisper_text=""):
        original = self.normalize_ocr_text(text)
        cleaned = original
        cleaned = cleaned.replace("（", "(").replace("）", ")")
        cleaned = re.sub(r"[()\[\]{}<>《》【】]", "", cleaned)
        cleaned = cleaned.strip("|/\\_-~`'\" ")
        cleaned = self.normalize_ocr_text(cleaned)
        return cleaned, cleaned != original

    def best_whisper_text_for_ocr_entry(self, ocr_entry, whisper_entries, prefer_cjk=False):
        if not whisper_entries:
            return "", 0.0

        matches = []
        ocr_duration = max(0.25, float(ocr_entry["end"]) - float(ocr_entry["start"]))
        for whisper_entry in whisper_entries:
            overlap = self.entry_overlap_for_fusion(ocr_entry, whisper_entry, padding=0.35)
            if overlap > 0:
                matches.append((float(whisper_entry["start"]), overlap, whisper_entry))

        if not matches:
            return "", 0.0

        matches.sort(key=lambda item: item[0])
        separator = "" if prefer_cjk else " "
        selected = []
        total_overlap = 0.0
        for _start, overlap, entry in matches:
            text = self.normalize_ocr_text(entry.get("text", ""))
            if not text:
                continue
            candidate = self.normalize_ocr_text(separator.join(selected + [text]))
            if selected and len(self.match_text_norm_for_fusion(candidate)) > 38:
                break
            selected.append(text)
            total_overlap += overlap
            if len(selected) >= 3:
                break

        candidate = self.normalize_ocr_text(separator.join(selected))
        score = min(1.0, total_overlap / ocr_duration)
        return candidate, score

    def should_use_whisper_fusion_candidate(self, original_ocr, cleaned_ocr, whisper_text, overlap_score, ocr_confidence=0.0):
        if not whisper_text or overlap_score < 0.15:
            return False, "weak_overlap"

        ocr_norm = self.match_text_norm_for_fusion(cleaned_ocr or original_ocr)
        whisper_norm = self.match_text_norm_for_fusion(whisper_text)
        if not whisper_norm:
            return False, "empty_whisper"
        if not ocr_norm:
            return True, "ocr_empty"

        similarity = SequenceMatcher(None, ocr_norm, whisper_norm).ratio()
        contained = ocr_norm in whisper_norm or whisper_norm in ocr_norm
        ocr_len = len(ocr_norm)
        whisper_len = len(whisper_norm)
        cleanup_changed = self.normalize_ocr_text(original_ocr) != self.normalize_ocr_text(cleaned_ocr)
        too_long = whisper_len > max(18, ocr_len * 2 + 6)
        modest_growth = whisper_len <= max(ocr_len + 4, int(ocr_len * 1.4))

        if cleanup_changed and modest_growth and (similarity >= 0.55 or contained):
            return True, f"cleaned_overlap:{similarity:.2f}"
        if ocr_len <= 3 and whisper_len <= 10 and similarity >= 0.50:
            return True, f"short_fix:{similarity:.2f}"
        if similarity >= 0.82 and whisper_len >= ocr_len and not too_long and modest_growth:
            return True, f"aligned_fix:{similarity:.2f}"
        return False, f"keep_ocr:{similarity:.2f}"

    def fuse_ocr_whisper_entries(
        self,
        ocr_entries,
        whisper_segments,
        prefer_ocr_language=False,
        progress_base=0.88,
        progress_span=0.04,
        phase_label="4/5 • Đối chiếu OCR với Whisper",
    ):
        whisper_entries = sorted(
            self.build_whisper_entries_for_fusion(whisper_segments, prefer_cjk=prefer_ocr_language),
            key=lambda item: (float(item.get("start", 0.0)), float(item.get("end", 0.0))),
        )
        stats = {"total": len(ocr_entries), "replaced": 0, "cleaned": 0, "kept": 0}
        fused_entries = []
        started_at = time.time()
        last_progress_emit = 0.0
        replacement_logs = 0

        self.log_message(
            f"[WHISPER-FUSION] Bắt đầu đối chiếu {len(ocr_entries)} cue OCR với {len(whisper_entries)} mảnh Whisper.",
            "info",
        )

        total = max(1, len(ocr_entries))
        padding = 0.65
        whisper_cursor = 0
        whisper_count = len(whisper_entries)

        for idx, ocr_entry in enumerate(ocr_entries, start=1):
            if self.stop_event.is_set():
                self.log_message("[HỆ THỐNG] Người dùng đã hủy tác vụ trong bước đối chiếu Whisper.", "warning")
                return []

            original_text = str(ocr_entry.get("text", ""))
            ocr_start = float(ocr_entry.get("start", 0.0))
            ocr_end = float(ocr_entry.get("end", ocr_start))
            ocr_duration = max(0.3, ocr_end - ocr_start)

            while (
                whisper_cursor < whisper_count
                and float(whisper_entries[whisper_cursor].get("end", 0.0)) < ocr_start - padding
            ):
                whisper_cursor += 1

            matches = []
            scan_index = whisper_cursor
            while scan_index < whisper_count and float(whisper_entries[scan_index].get("start", 0.0)) <= ocr_end + padding:
                whisper_entry = whisper_entries[scan_index]
                overlap = self.entry_overlap_for_fusion(ocr_entry, whisper_entry, padding=padding)
                if overlap > 0:
                    matches.append((float(whisper_entry.get("start", 0.0)), overlap, whisper_entry))
                scan_index += 1

            matches.sort(key=lambda item: item[0])
            separator = "" if prefer_ocr_language else " "
            selected_texts = []
            total_overlap = 0.0
            for _start, overlap, whisper_entry in matches:
                candidate_text = self.normalize_ocr_text(whisper_entry.get("text", ""))
                if not candidate_text:
                    continue
                combined = self.normalize_ocr_text(separator.join(selected_texts + [candidate_text]))
                if selected_texts and len(self.match_text_norm_for_fusion(combined)) > 34:
                    break
                selected_texts.append(candidate_text)
                total_overlap += overlap
                if len(selected_texts) >= 3:
                    break

            whisper_text = self.normalize_ocr_text(separator.join(selected_texts))
            overlap_score = min(1.0, total_overlap / ocr_duration)
            cleaned_text, cleanup_changed = self.clean_ocr_text_for_fusion(original_text, whisper_text=whisper_text)
            use_whisper, reason = self.should_use_whisper_fusion_candidate(
                original_text,
                cleaned_text,
                whisper_text,
                overlap_score,
                ocr_confidence=ocr_entry.get("_ocr_confidence", 0.0),
            )

            if use_whisper:
                final_text = self.normalize_ocr_text(whisper_text)
                stats["replaced"] += 1
                if replacement_logs < 10:
                    self.log_message(f"[WHISPER-FUSION] Sửa cue #{idx} ({reason}): {final_text}", "success")
                    replacement_logs += 1
                elif replacement_logs == 10:
                    self.log_message("[WHISPER-FUSION] Đã ẩn bớt log sửa cue chi tiết, vẫn ghi thống kê cuối.", "info")
                    replacement_logs += 1
            else:
                final_text = cleaned_text
                if cleanup_changed:
                    stats["cleaned"] += 1
                else:
                    stats["kept"] += 1

            final_text = self.normalize_ocr_text(final_text)
            if final_text:
                fused_entries.append({
                    "start": ocr_start,
                    "end": ocr_end,
                    "text": final_text,
                })

            current_ts = time.time()
            if idx == 1 or idx == len(ocr_entries) or idx % 20 == 0 or current_ts - last_progress_emit >= 0.8:
                ratio = idx / total
                elapsed = max(0.1, current_ts - started_at)
                remaining_sec = max(0, int(elapsed * (1 - ratio) / ratio))
                self.update_progress(progress_base + progress_span * ratio, remaining_sec, phase=phase_label)
                self.log_message(
                    f"[WHISPER-FUSION] Đang đối chiếu {idx}/{len(ocr_entries)} cue • sửa {stats['replaced']} • dọn {stats['cleaned']} • giữ {stats['kept']}.",
                    "info",
                )
                last_progress_emit = current_ts

            self.yield_cpu_to_ui(idx, every=20, delay=0.001)

        self.log_message(
            f"[WHISPER-FUSION] Hoàn tất: {stats['total']} cue • sửa bằng Whisper {stats['replaced']} • dọn OCR {stats['cleaned']} • giữ OCR {stats['kept']}.",
            "success",
        )
        return fused_entries

    def should_use_whisper_text_for_ocr_segment(
        self,
        ocr_text,
        whisper_text,
        prefer_ocr_language=False,
        ocr_confidence=0.0,
        ocr_noise=None,
        ocr_sample_hits=1,
        ocr_was_sanitized=False,
    ):
        ocr_text = self.normalize_ocr_text(ocr_text)
        whisper_text = self.normalize_ocr_text(whisper_text)

        if not whisper_text:
            return False, "empty_whisper"
        if not ocr_text:
            return True, "ocr_empty"

        similarity_ratio = self.get_text_similarity(ocr_text, whisper_text)
        overlap_ratio = self.get_word_overlap_ratio(ocr_text, whisper_text)
        ocr_noise = self.get_text_noise_ratio(ocr_text) if ocr_noise is None else float(ocr_noise or 0.0)
        whisper_noise = self.get_text_noise_ratio(whisper_text)
        ocr_word_count = len(self.get_word_tokens(ocr_text))
        whisper_word_count = len(self.get_word_tokens(whisper_text))
        ocr_confidence = float(ocr_confidence or 0.0)
        ocr_sample_hits = max(1, int(ocr_sample_hits or 1))
        ocr_tokens = self.get_word_tokens(ocr_text)
        whisper_tokens = self.get_word_tokens(whisper_text)
        whisper_token_set = set(whisper_tokens)
        ocr_only_tokens = [token for token in ocr_tokens if token not in whisper_token_set]
        ocr_only_ratio = len(ocr_only_tokens) / max(len(ocr_tokens), 1)
        whisper_word_delta = whisper_word_count - ocr_word_count
        ocr_char_count = len(re.sub(r"\W+", "", ocr_text))
        whisper_char_count = len(re.sub(r"\W+", "", whisper_text))
        whisper_char_ratio = whisper_char_count / max(ocr_char_count, 1)
        suspicious_ocr_only_tokens = sum(
            1
            for token in ocr_only_tokens
            if self.should_strip_ocr_edge_token(token, whisper_token_set=whisper_token_set, sample_hits=ocr_sample_hits)
        )
        ocr_suspicious = self.is_suspicious_ocr_text(
            ocr_text,
            confidence=ocr_confidence,
            noise_ratio=ocr_noise,
            sample_hits=ocr_sample_hits,
        )
        ocr_is_clean = (
            not ocr_suspicious
            and ocr_confidence >= 0.95
            and ocr_noise <= 0.14
        )
        whisper_is_truncating = (
            whisper_word_count < ocr_word_count
            and (
                whisper_char_ratio < 0.88
                or whisper_word_count <= max(1, ocr_word_count - 2)
            )
        )
        whisper_to_ocr_ratio = whisper_word_count / max(ocr_word_count, 1)

        if prefer_ocr_language:
            if similarity_ratio >= 0.45 or overlap_ratio >= 0.35:
                return True, f"aligned_cjk:{similarity_ratio:.2f}"
            if whisper_noise + 0.10 < ocr_noise and whisper_word_count >= max(1, ocr_word_count - 1):
                return True, "cleaner_cjk"
            return False, f"keep_ocr_cjk:{similarity_ratio:.2f}/{overlap_ratio:.2f}"

        if ocr_was_sanitized and (similarity_ratio >= 0.56 or overlap_ratio >= 0.52):
            return True, f"repair_sanitized_ocr:{similarity_ratio:.2f}/{overlap_ratio:.2f}"

        if (
            not ocr_was_sanitized
            and ocr_is_clean
            and ocr_word_count <= 2
            and ocr_confidence >= 0.97
        ):
            return False, f"prefer_short_clean_ocr:{ocr_confidence:.2f}"

        if not ocr_was_sanitized and ocr_is_clean and whisper_is_truncating:
            return False, f"avoid_truncated_whisper:{whisper_char_ratio:.2f}"

        if (
            overlap_ratio >= 0.85
            and similarity_ratio >= 0.58
            and 0 <= whisper_word_delta <= 1
            and whisper_char_ratio >= 0.92
        ):
            return True, f"reordered_aligned:{similarity_ratio:.2f}/{overlap_ratio:.2f}"

        if (
            (ocr_was_sanitized or suspicious_ocr_only_tokens >= 1 or ocr_suspicious)
            and (similarity_ratio >= 0.44 or overlap_ratio >= 0.38)
            and whisper_word_count <= max(ocr_word_count + 3, int(ocr_word_count * 1.6))
            and not whisper_is_truncating
        ):
            return True, f"extra_noise_tokens:{similarity_ratio:.2f}/{overlap_ratio:.2f}"

        if (
            (ocr_was_sanitized or suspicious_ocr_only_tokens >= 1 or ocr_suspicious)
            and
            ocr_only_ratio >= 0.30
            and (similarity_ratio >= 0.74 or overlap_ratio >= 0.58)
            and whisper_word_count <= max(ocr_word_count + 3, int(ocr_word_count * 1.6))
            and not whisper_is_truncating
        ):
            return True, f"ocr_extra_words:{ocr_only_ratio:.2f}"

        if not ocr_was_sanitized and ocr_is_clean and whisper_word_delta > 1:
            return False, f"prefer_compact_clean_ocr:{whisper_word_delta}"

        if ocr_is_clean:
            return False, f"prefer_clean_ocr:{ocr_confidence:.2f}"

        if (
            not ocr_suspicious
            and ocr_confidence >= 0.88
            and ocr_noise <= 0.20
            and whisper_word_count > max(ocr_word_count + 2, int(ocr_word_count * 1.6))
            and similarity_ratio < 0.92
            and overlap_ratio < 0.90
        ):
            return False, f"prefer_ocr_compact:{whisper_to_ocr_ratio:.2f}"

        if similarity_ratio < 0.26 and overlap_ratio < 0.20:
            return False, f"low_alignment:{similarity_ratio:.2f}/{overlap_ratio:.2f}"

        if ocr_suspicious:
            if similarity_ratio >= 0.30 or overlap_ratio >= 0.25:
                return True, f"repair_suspicious:{similarity_ratio:.2f}/{overlap_ratio:.2f}"
            if whisper_noise + 0.10 < ocr_noise and whisper_word_count >= max(1, ocr_word_count - 1):
                return True, "repair_noisy_ocr"
            return False, f"keep_suspicious_ocr:{similarity_ratio:.2f}/{overlap_ratio:.2f}"

        if ocr_confidence < 0.78 or ocr_noise > 0.26:
            if similarity_ratio >= 0.70 or overlap_ratio >= 0.65:
                return True, "repair_low_quality"

        if (
            (similarity_ratio >= 0.92 or overlap_ratio >= 0.88)
            and whisper_word_count <= max(ocr_word_count + 1, int(ocr_word_count * 1.2))
        ):
            return True, f"strong_aligned_fix:{similarity_ratio:.2f}/{overlap_ratio:.2f}"

        if (
            whisper_noise + 0.10 < ocr_noise
            and (similarity_ratio >= 0.84 or overlap_ratio >= 0.78)
            and whisper_word_count <= max(ocr_word_count + 1, int(ocr_word_count * 1.3))
        ):
            return True, "cleaner_aligned"

        return False, f"prefer_ocr_default:{similarity_ratio:.2f}/{overlap_ratio:.2f}"

    def refine_ocr_segments_with_whisper_words(
        self,
        ocr_segments,
        whisper_segments,
        prefer_ocr_language=False,
        progress_base=None,
        progress_span=None,
        phase_label="4/5 • Gắn Whisper vào timeline OCR",
    ):
        if not ocr_segments:
            return []

        whisper_words = self.collect_whisper_word_entries(whisper_segments)
        if not whisper_words:
            self.log_message("[WHISPER-REFINE] Không có word/từ nào từ Whisper để hậu kiểm, giữ nguyên timeline OCR.", "warning")
            return list(ocr_segments)

        self.log_message(
            f"[WHISPER-REFINE] Đã thu {len(whisper_words)} từ Whisper, bắt đầu map vào {len(ocr_segments)} cue OCR.",
            "info",
        )

        assignment_windows = []
        for idx, segment in enumerate(ocr_segments):
            left_boundary = segment["start"] if idx == 0 else (ocr_segments[idx - 1]["end"] + segment["start"]) / 2
            right_boundary = segment["end"] if idx == len(ocr_segments) - 1 else (segment["end"] + ocr_segments[idx + 1]["start"]) / 2
            assignment_windows.append((left_boundary, right_boundary))

        assigned_words = [[] for _ in ocr_segments]
        window_idx = 0
        for word_entry in whisper_words:
            midpoint = (word_entry["start"] + word_entry["end"]) / 2
            while window_idx < len(assignment_windows) - 1 and midpoint > assignment_windows[window_idx][1]:
                window_idx += 1
            left_boundary, right_boundary = assignment_windows[window_idx]
            if left_boundary <= midpoint <= right_boundary:
                assigned_words[window_idx].append(word_entry)

        mapped_segment_count = sum(1 for words in assigned_words if words)
        self.log_message(
            f"[WHISPER-REFINE] Đã map Whisper vào {mapped_segment_count}/{len(ocr_segments)} cue OCR, bắt đầu quyết định giữ/sửa từng cue.",
            "info",
        )

        refined_segments = []
        total_segments = len(ocr_segments)
        refine_started_at = time.time()
        last_progress_emit = 0.0
        last_summary_emit = 0.0
        quiet_keep_prefixes = (
            "prefer_clean_ocr",
            "prefer_short_clean_ocr",
            "prefer_compact_clean_ocr",
            "prefer_ocr_compact",
            "prefer_ocr_default",
            "avoid_truncated_whisper",
            "conservative_keep:",
        )
        suppressed_keep_logs = 0
        suppressed_unmapped_logs = 0
        replaced_count = 0
        kept_count = 0
        conservative_fix_count = 0

        def flush_suppressed_logs():
            nonlocal suppressed_keep_logs, suppressed_unmapped_logs
            if suppressed_keep_logs:
                self.log_message(
                    f"[WHISPER-REFINE] Đã lược bớt {suppressed_keep_logs} log giữ OCR lặp lại để tránh nghẽn UI.",
                    "info",
                )
                suppressed_keep_logs = 0
            if suppressed_unmapped_logs:
                self.log_message(
                    f"[WHISPER-REFINE] Có {suppressed_unmapped_logs} segment OCR không map được từ Whisper, giữ nguyên OCR.",
                    "info",
                )
                suppressed_unmapped_logs = 0

        for idx, segment in enumerate(ocr_segments):
            raw_ocr_text = segment.get("text", "")
            whisper_text = self.build_text_from_whisper_word_entries(assigned_words[idx])
            ocr_confidence = float(segment.get("_ocr_confidence", 0.0) or 0.0)
            ocr_sample_hits = int(segment.get("_ocr_hits", 1) or 1)
            ocr_text = self.sanitize_ocr_text_edges(raw_ocr_text, whisper_text=whisper_text, sample_hits=ocr_sample_hits)
            final_text = ocr_text
            ocr_was_sanitized = self.normalize_ocr_text(raw_ocr_text) != ocr_text
            conservative_text = None
            if ocr_was_sanitized:
                ocr_noise = self.get_text_noise_ratio(ocr_text)
            else:
                ocr_noise = float(segment.get("_ocr_noise", self.get_text_noise_ratio(ocr_text)) or 0.0)
            ocr_is_suspicious = self.is_suspicious_ocr_text(
                ocr_text,
                confidence=ocr_confidence,
                noise_ratio=ocr_noise,
                sample_hits=ocr_sample_hits,
            )
            use_whisper_text, decision_reason = self.should_use_whisper_text_for_ocr_segment(
                ocr_text,
                whisper_text,
                prefer_ocr_language=prefer_ocr_language,
                ocr_confidence=ocr_confidence,
                ocr_noise=ocr_noise,
                ocr_sample_hits=ocr_sample_hits,
                ocr_was_sanitized=ocr_was_sanitized,
            )

            if progress_base is not None and progress_span is not None:
                current_ts = time.time()
                if (
                    idx == total_segments - 1
                    or idx == 0
                    or (idx + 1) % 12 == 0
                    or (current_ts - last_progress_emit) >= 0.18
                ):
                    ratio = (idx + 1) / max(total_segments, 1)
                    elapsed = max(0.1, current_ts - refine_started_at)
                    remaining_sec = max(0, int(elapsed * (1 - ratio) / ratio)) if ratio > 0 else None
                    self.update_progress(progress_base + (progress_span * ratio), remaining_sec, phase=phase_label)
                    last_progress_emit = current_ts
                if (
                    idx == total_segments - 1
                    or idx == 0
                    or (idx + 1) % 30 == 0
                    or (current_ts - last_summary_emit) >= 1.0
                ):
                    flush_suppressed_logs()
                    self.log_message(
                        f"[WHISPER-REFINE] Đang xử lý {idx + 1}/{total_segments} cue • sửa {replaced_count} • giữ {kept_count}.",
                        "info",
                    )
                    last_summary_emit = current_ts

            if use_whisper_text:
                repair_text = whisper_text
                decision_prefix = decision_reason.split(":", 1)[0]
                if decision_prefix in {"reordered_aligned", "extra_noise_tokens", "ocr_extra_words", "repair_sanitized_ocr"}:
                    conservative_text = self.build_conservative_whisper_repair_text(ocr_text, whisper_text)
                    if conservative_text:
                        conservative_word_count = len(self.get_word_tokens(conservative_text))
                        ocr_word_count = len(self.get_word_tokens(ocr_text))
                        if self.texts_are_similar(ocr_text, conservative_text, threshold=0.96):
                            use_whisper_text = False
                            decision_reason = f"conservative_keep:{decision_reason}"
                        elif (
                            conservative_word_count >= max(2, ocr_word_count - 1)
                            and len(conservative_text) >= max(4, int(len(ocr_text) * 0.72))
                        ) or ocr_was_sanitized or ocr_is_suspicious:
                            repair_text = conservative_text
                    elif not (ocr_was_sanitized or ocr_is_suspicious):
                        use_whisper_text = False
                        decision_reason = f"conservative_keep:{decision_reason}"

                if use_whisper_text:
                    flush_suppressed_logs()
                    final_text = repair_text
                    replaced_count += 1
                    if repair_text == conservative_text and conservative_text:
                        conservative_fix_count += 1
                    self.log_message(f"[WHISPER-REFINE] Dùng Whisper cho segment OCR (reason={decision_reason}): {final_text}", "success")
                else:
                    kept_count += 1
                    if whisper_text and decision_reason.startswith(quiet_keep_prefixes):
                        suppressed_keep_logs += 1
                    else:
                        flush_suppressed_logs()
                        self.log_message(f"[WHISPER-REFINE] Giữ OCR (reason={decision_reason}): {ocr_text}", "info")
            elif whisper_text:
                conservative_text = self.build_conservative_whisper_repair_text(ocr_text, whisper_text)
                if conservative_text and conservative_text != ocr_text:
                    conservative_word_count = len(self.get_word_tokens(conservative_text))
                    ocr_word_count = len(self.get_word_tokens(ocr_text))
                    conservative_similarity = self.get_text_similarity(ocr_text, conservative_text)
                    conservative_overlap = self.get_word_overlap_ratio(ocr_text, conservative_text)
                    if (
                        conservative_word_count >= ocr_word_count
                        and conservative_overlap >= 0.95
                        and conservative_similarity <= 0.88
                        and len(conservative_text) >= max(4, int(len(ocr_text) * 0.80))
                    ):
                        flush_suppressed_logs()
                        final_text = conservative_text
                        replaced_count += 1
                        conservative_fix_count += 1
                        self.log_message(f"[WHISPER-REFINE] Dùng Whisper cho segment OCR (reason=conservative_reorder_fix): {final_text}", "success")
                    else:
                        kept_count += 1
                        if decision_reason.startswith(quiet_keep_prefixes):
                            suppressed_keep_logs += 1
                        else:
                            flush_suppressed_logs()
                            self.log_message(f"[WHISPER-REFINE] Giữ OCR (reason={decision_reason}): {ocr_text}", "info")
                else:
                    kept_count += 1
                    if decision_reason.startswith(quiet_keep_prefixes):
                        suppressed_keep_logs += 1
                    else:
                        flush_suppressed_logs()
                        self.log_message(f"[WHISPER-REFINE] Giữ OCR (reason={decision_reason}): {ocr_text}", "info")
            else:
                kept_count += 1
                suppressed_unmapped_logs += 1

            refined_segments.append(
                {
                    "start": segment["start"],
                    "end": segment["end"],
                    "text": final_text,
                }
            )
            self.yield_cpu_to_ui(idx + 1, every=10, delay=0.001)

        flush_suppressed_logs()
        self.log_message(
            f"[WHISPER-REFINE] Hoàn tất {total_segments} cue • sửa {replaced_count} • giữ {kept_count} • sửa bảo thủ {conservative_fix_count}.",
            "success",
        )
        return refined_segments

    def is_whisper_cuda_runtime_error(self, error_text):
        normalized_error = (error_text or "").casefold()
        gpu_error_markers = (
            "cublas",
            "cudnn",
            "cuda",
            "memory allocation failure",
            "out of memory",
            "execution_failed",
            "failed with status",
            "resource exhausted",
        )
        return any(marker in normalized_error for marker in gpu_error_markers)

    def select_video(self):
        if self.is_processing:
            return

        file_types = [
            ("Video Files", "*.mp4 *.mkv *.avi *.mov *.flv *.webm"),
            ("All Files", "*.*")
        ]
        selected_file = filedialog.askopenfilename(
            title="Chọn video nguồn cần trích xuất",
            filetypes=file_types
        )

        if not selected_file:
            return

        if Path(selected_file).suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
            messagebox.showerror("Định dạng không hỗ trợ", "Video đã chọn không nằm trong danh sách định dạng hỗ trợ.")
            return

        self.video_path = selected_file
        self.is_loading_video = True
        self.reset_preview_scrubber()
        self.video_preview_image = None
        self.tk_preview_image = None
        self.crop_coords = None
        self.video_crop_coords = None
        self.ocr_rect_id = None
        self.render_preview_image()
        self.refresh_output_path_label()
        self.update_ocr_status_ui()
        self.refresh_action_button_state()
        self.update_runtime_status("Đang nạp thông tin video và khung hình preview...", "#60a5fa")
        self.set_progress_state("Sẵn sàng • Đang nạp preview video", progress=0.0, color="#94a3b8")

        threading.Thread(
            target=self.load_video_metadata_and_preview,
            args=(selected_file,),
            daemon=True
        ).start()

    def choose_output_folder(self):
        selected_dir = filedialog.askdirectory(title="Chọn thư mục xuất phụ đề")
        if not selected_dir:
            return

        self.output_dir = selected_dir
        self.last_output_folder = selected_dir
        self.refresh_output_path_label()
        self.log_message(f"[EXPORT] Đã chọn thư mục xuất: {selected_dir}", "info")
        self.update_runtime_status("Đã cập nhật thư mục xuất thủ công.", "#60a5fa")

    def open_output_folder(self):
        folder_path = self.last_output_folder or str(self.get_effective_output_dir(create=True))

        try:
            os.startfile(folder_path)
            self.log_message(f"[HỆ THỐNG] Đã mở thư mục xuất: {folder_path}", "info")
        except Exception as exc:
            self.log_message(f"[LỖI] Không thể mở thư mục xuất: {exc}", "error")
            messagebox.showerror("Không thể mở thư mục", str(exc))

    def on_btn_action_click(self):
        if self.is_processing:
            self.stop_event.set()
            self.btn_action.configure(
                state="disabled",
                fg_color="#dc2626",
                hover_color="#dc2626",
                text_color="#ffffff",
                text="ĐANG HỦY..."
            )
            self.update_runtime_status("Đang gửi tín hiệu dừng tác vụ...", "#fbbf24")
            self.set_progress_state("Đang hủy tác vụ...", progress=self.progress_bar.get(), color="#fbbf24")
            self.log_message("[HỆ THỐNG] Đang gửi tín hiệu dừng tác vụ, vui lòng chờ...", "warning")
            return

        if self.mode_uses_whisper() and not self.dependencies_ready:
            messagebox.showerror("Thiếu phụ thuộc", "FFmpeg chưa sẵn sàng. Hãy kiểm tra lại môi trường trước khi chạy.")
            return

        if not self.video_path:
            messagebox.showwarning("Chưa có video", "Hãy chọn video nguồn trước khi bắt đầu trích xuất.")
            return

        if self.get_processing_mode_key() == "ocr_only" and not self.video_crop_coords:
            messagebox.showwarning("Thiếu vùng OCR", "Chế độ Chỉ OCR cần khoanh vùng subtitle trên preview trước khi bắt đầu.")
            return

        self.is_processing = True
        self.stop_event.clear()
        self.btn_action.configure(
            state="normal",
            fg_color="#ef4444",
            hover_color="#dc2626",
            text_color="#ffffff",
            text="DỪNG LẠI (STOP)"
        )

        self.btn_select_video.configure(state="disabled")
        self.combo_processing_mode.configure(state="disabled")
        self.combo_hybrid_strategy.configure(state="disabled")
        self.combo_model.configure(state="disabled")
        self.combo_lang.configure(state="disabled")
        self.switch_gpu.configure(state="disabled")
        self.combo_ocr_mode.configure(state="disabled")
        self.slider_preview.configure(state="disabled")
        self.btn_choose_output.configure(state="disabled")

        self.update_runtime_status("Đang xử lý video. Có thể dừng bất kỳ lúc nào.", "#60a5fa")
        self.set_progress_state("1/4 • Chuẩn bị tách audio", progress=0.02, color="#cbd5e1")

        self.processing_thread = threading.Thread(target=self.process_video_task_v2, daemon=True)
        self.processing_thread.start()

    def fold_ui_text(self, text):
        text = unicodedata.normalize("NFKD", str(text or ""))
        return text.encode("ascii", "ignore").decode("ascii").casefold()

    def is_fast_ocr_mode(self):
        return "nhanh" in self.fold_ui_text(self.ocr_mode_var.get())

    def is_accurate_ocr_mode(self):
        folded = self.fold_ui_text(self.ocr_mode_var.get())
        return "chinh xac" in folded or "day du" in folded

    def get_ocr_scan_profile(self):
        if self.is_accurate_ocr_mode():
            return {
                "sample_fps": 2.0,
                "min_score": 0.50,
                "similarity": 0.78,
                "max_gap": 0.95,
                "frame_diff": 1.20,
                "target_width": 900,
                "max_width": 1280,
            }

        return {
            "sample_fps": 1.0,
            "min_score": 0.46,
            "similarity": 0.74,
            "max_gap": 1.50,
            "frame_diff": 1.35,
            "target_width": 720,
            "max_width": 1120,
        }

    def get_ocr_frame_signature(self, crop):
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        target_w = 220
        target_h = max(32, min(90, int(round(h * target_w / max(1, w)))))
        small = cv2.resize(gray, (target_w, target_h), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (3, 3), 0)
        edges = cv2.Canny(small, 60, 160)
        bright = cv2.inRange(small, 175, 255)
        return cv2.bitwise_or(edges, bright)

    def get_ocr_signature_change_score(self, previous_signature, current_signature):
        if previous_signature is None:
            return 100.0
        if previous_signature.shape != current_signature.shape:
            return 100.0
        changed_pixels = np.count_nonzero(previous_signature != current_signature)
        return changed_pixels / max(1, current_signature.size) * 100.0

    def prepare_ocr_scan_crop(self, crop, profile):
        h, w = crop.shape[:2]
        target_width = max(360, int(profile.get("target_width", 720)))
        max_width = max(target_width, int(profile.get("max_width", 1120)))
        scale = 1.0
        if w < target_width:
            scale = target_width / max(1, w)
        elif w > max_width:
            scale = max_width / max(1, w)

        if self.is_accurate_ocr_mode():
            scale = max(scale, min(1.25, max_width / max(1, w)))

        if scale > 1.01:
            return cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        if scale < 0.99:
            return cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return crop

    def initialize_ocr_reader(self, video_path_str, use_gpu):
        self.log_message("[OCR] Đang khởi tạo PaddleOCR worker...", "info")
        paddle_backend = self.start_paddle_ocr_worker(use_gpu=use_gpu)
        cap_ocr = cv2.VideoCapture(video_path_str)
        if not cap_ocr.isOpened():
            self.stop_paddle_ocr_worker()
            raise RuntimeError("Không thể mở video cho pipeline PaddleOCR.")

        self.log_message(f"[OCR] PaddleOCR sẵn sàng ({paddle_backend['device']}).", "success")
        return paddle_backend, cap_ocr

    def extract_segments_via_ocr_only(self, video_path_str, reader, cap_ocr, phase_label="2/3 • Quét OCR subtitle", progress_base=0.18, progress_span=0.68):
        fps = float(cap_ocr.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(cap_ocr.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        total_duration = total_frames / fps if fps > 0 else 0.0
        profile = self.get_ocr_scan_profile()
        sample_fps = max(0.1, float(profile["sample_fps"]))
        frame_interval = max(1, int(round(max(fps, 1.0) / sample_fps)))
        sample_duration = frame_interval / max(fps, 1.0)
        estimated_samples = max(1, (total_frames + frame_interval - 1) // frame_interval) if total_frames > 0 else 1
        prefer_ocr_language = self.selected_lang_prefers_cjk()

        self.log_message(f"[OCR] Tổng thời lượng video: {total_duration:.2f} giây")
        self.log_message(
            f"[OCR] Cấu hình quét: {sample_fps:g} fps mẫu • mỗi {sample_duration:.2f}s • dự kiến {estimated_samples} mẫu.",
            "info",
        )
        self.log_message(
            f"[OCR] Lọc frame trùng bằng signature, ngưỡng đổi hình {profile['frame_diff']:.2f}%.",
            "info",
        )

        segments = []
        current_segment = None
        previous_signature = None
        last_candidate = None
        frame_no = 0
        processed_samples = 0
        ocr_calls = 0
        reused_frames = 0
        detected_cue_count = 0
        last_summary_log_at = 0.0
        detail_logs_hidden = False

        while frame_no < max(total_frames, 1):
            if self.stop_event.is_set():
                self.log_message("[HỆ THỐNG] Người dùng đã hủy tác vụ trong bước OCR-only.", "warning")
                return []

            cap_ocr.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
            ret, frame = cap_ocr.read()
            if not ret:
                frame_no += frame_interval
                continue

            timestamp = frame_no / max(fps, 1.0)
            cropped_frame = self.get_bounded_crop_frame(frame)
            if cropped_frame is None:
                frame_no += frame_interval
                continue

            signature = self.get_ocr_frame_signature(cropped_frame)
            change_score = self.get_ocr_signature_change_score(previous_signature, signature)
            should_run_ocr = (
                previous_signature is None
                or profile["frame_diff"] <= 0
                or change_score >= profile["frame_diff"]
                or last_candidate is None
            )

            if should_run_ocr:
                prepared_crop = self.prepare_ocr_scan_crop(cropped_frame, profile)
                candidate = self.extract_paddle_candidate_from_frame(
                    reader,
                    prepared_crop,
                    prefer_ocr_language=prefer_ocr_language,
                    ocr_only=True,
                )
                ocr_calls += 1
                last_candidate = dict(candidate)
            else:
                candidate = dict(last_candidate)
                reused_frames += 1

            previous_signature = signature
            processed_samples += 1

            candidate_text = candidate.get("text", "")
            candidate_conf = candidate.get("confidence", 0.0)
            accepted, accept_reason = self.should_accept_ocr_candidate(
                candidate_text,
                candidate_conf,
                prefer_ocr_language=prefer_ocr_language,
                ocr_only=True,
            )
            if accepted and candidate_conf < float(profile["min_score"]):
                accepted = False
                accept_reason = f"profile_low_conf:{candidate_conf:.2f}"

            segment_start = max(0.0, timestamp)
            segment_end = min(total_duration, timestamp + sample_duration) if total_duration > 0 else timestamp + sample_duration

            if accepted:
                candidate_text = self.normalize_ocr_text(candidate_text)
                candidate_noise = self.get_text_noise_ratio(candidate_text)
                candidate_rank = self.get_ocr_candidate_rank(candidate_text, candidate_conf, candidate_noise)
                if (
                    current_segment
                    and self.texts_are_related(current_segment["best_text"], candidate_text)
                    and timestamp - current_segment["last_seen"] <= float(profile["max_gap"])
                ):
                    current_segment["end"] = max(current_segment["end"], segment_end)
                    current_segment["last_seen"] = timestamp
                    current_segment["sample_hits"] += 1

                    replace_best = False
                    if candidate_rank > current_segment.get("best_rank", -1.0) + 0.015:
                        replace_best = True
                    else:
                        current_best = self.normalize_ocr_text(current_segment["best_text"])
                        if (
                            len(candidate_text) > len(current_best)
                            and candidate_conf >= current_segment.get("best_confidence", 0.0) - 0.08
                            and candidate_noise <= current_segment.get("best_noise", 1.0) + 0.10
                        ):
                            replace_best = True

                    if replace_best:
                        current_segment["best_text"] = candidate_text
                        current_segment["best_confidence"] = candidate_conf
                        current_segment["best_noise"] = candidate_noise
                        current_segment["best_rank"] = candidate_rank
                else:
                    if current_segment:
                        finalized_event = self.finalize_ocr_event(current_segment)
                        if finalized_event:
                            segments.append(finalized_event)
                    current_segment = {
                        "start": segment_start,
                        "end": segment_end,
                        "best_text": candidate_text,
                        "best_confidence": candidate_conf,
                        "best_noise": candidate_noise,
                        "best_rank": candidate_rank,
                        "last_seen": timestamp,
                        "sample_hits": 1,
                    }
                    detected_cue_count += 1
                    if detected_cue_count <= 12 or detected_cue_count % 30 == 0:
                        self.log_message(f"[IMAGE-OCR] OCR phát hiện cue #{detected_cue_count} (conf={candidate_conf:.2f}): {candidate_text}", "success")
                    elif not detail_logs_hidden:
                        self.log_message("[IMAGE-OCR] Đã ẩn bớt log chi tiết, vẫn tiếp tục quét và sẽ báo tiến độ theo mốc.", "info")
                        detail_logs_hidden = True
            elif current_segment and (timestamp - current_segment["last_seen"]) > float(profile["max_gap"]):
                finalized_event = self.finalize_ocr_event(current_segment)
                if finalized_event:
                    segments.append(finalized_event)
                current_segment = None

            progress_ratio = min(1.0, timestamp / total_duration) if total_duration > 0 else 0.0
            progress = progress_base + (progress_span * progress_ratio)
            if processed_samples <= 1 or processed_samples % 4 == 0:
                elapsed_ratio = processed_samples / max(estimated_samples, 1)
                remaining_seconds = max(0, int((estimated_samples - processed_samples) * 0.02)) if total_duration > 0 else None
                self.update_progress(progress, remaining_seconds, phase=phase_label)
            if (processed_samples == 1 or processed_samples % 40 == 0 or timestamp - last_summary_log_at >= 8.0):
                self.log_message(
                    f"[OCR] Đã quét {processed_samples}/{estimated_samples} mẫu • gọi Paddle {ocr_calls} lần • bỏ qua frame lặp {reused_frames} • cue {detected_cue_count}.",
                    "info",
                )
                last_summary_log_at = timestamp
            self.yield_cpu_to_ui(processed_samples, every=12, delay=0.001)
            frame_no += frame_interval

        if current_segment:
            finalized_event = self.finalize_ocr_event(current_segment)
            if finalized_event:
                segments.append(finalized_event)

        merged_segments = self.merge_adjacent_segments(segments, max_gap_seconds=float(profile["max_gap"]))
        self.log_message(
            f"[OCR] Dựng timeline OCR hoàn tất: {len(merged_segments)} cue • {processed_samples} mẫu • {ocr_calls} lần gọi Paddle • {reused_frames} frame tái dùng.",
            "success",
        )
        return merged_segments

    def process_video_task(self):
        return self.process_video_task_v2()

        video_path_str = os.path.abspath(os.path.normpath(self.video_path))
        video_path_obj = Path(video_path_str)
        temp_dir = tempfile.gettempdir()
        temp_wav_path = Path(os.path.abspath(os.path.normpath(os.path.join(temp_dir, f"temp_{video_path_obj.stem}.wav"))))

        self.log_message("==================================================")
        self.log_message("[HỆ THỐNG] Bắt đầu quá trình xử lý video...")
        self.log_message(f"[HỆ THỐNG] Video nguồn: {video_path_str}")
        self.log_message(f"[HỆ THỐNG] File audio tạm: {temp_wav_path}")

        if self.video_crop_coords:
            self.log_message(f"[CẤU HÌNH] Vùng quét OCR trên video: {self.video_crop_coords}", "info")

        cap_ocr = None
        reader = None

        try:
            self.set_progress_state("1/4 • Tách audio từ video", progress=0.05, color="#cbd5e1")
            self.log_message("[HỆ THỐNG] Đang bóc tách audio bằng FFmpeg...", "info")

            startupinfo = None
            if os.name == "nt":
                startupinfo = subprocess.STARTUPINFO()
                startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW

            self.ffmpeg_process = subprocess.Popen(
                [
                    getattr(self, "ffmpeg_command", "ffmpeg"),
                    "-i", video_path_str,
                    "-ar", "16000",
                    "-ac", "1",
                    "-c:a", "pcm_s16le",
                    str(temp_wav_path),
                    "-y"
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                startupinfo=startupinfo
            )

            while self.ffmpeg_process.poll() is None:
                if self.stop_event.is_set():
                    self.ffmpeg_process.terminate()
                    self.ffmpeg_process.wait()
                    self.log_message("[HỆ THỐNG] Người dùng đã hủy tác vụ trong bước tách audio.", "warning")
                    return
                time.sleep(0.1)

            if self.ffmpeg_process.returncode != 0:
                stderr_output = self.ffmpeg_process.stderr.read().decode("utf-8", errors="ignore")
                self.log_message(f"[LỖI] FFmpeg thất bại:\n{stderr_output}", "error")
                self.update_runtime_status("Không thể tách audio từ video.", "#ef4444")
                self.set_progress_state("Lỗi • Không thể tách audio", progress=0.0, color="#ef4444")
                return

            self.log_message("[HỆ THỐNG] Trích xuất audio thành công.", "success")

            if self.stop_event.is_set():
                return

            self.set_progress_state("2/4 • Khởi tạo mô hình AI", progress=0.18, color="#cbd5e1")
            self.update_runtime_status("Đang khởi tạo Whisper và OCR...", "#60a5fa")

            use_gpu = self.gpu_switch_var.get()
            device = "cpu"
            compute_type = "int8"
            whisper_cuda_available = False

            if use_gpu:
                try:
                    import ctranslate2

                    whisper_cuda_available = ctranslate2.get_cuda_device_count() > 0
                    if whisper_cuda_available:
                        device = "cuda"
                        compute_type = "float16"
                        self.log_message("[WHISPER] CTranslate2 phát hiện GPU CUDA. Faster-Whisper sẽ ưu tiên chạy trên GPU.", "success")
                    else:
                        self.log_message("[WHISPER] CTranslate2 không phát hiện GPU CUDA khả dụng. Chuyển sang CPU.", "warning")
                except Exception as gpu_check_err:
                    self.log_message(f"[WHISPER] Không thể kiểm tra CUDA qua CTranslate2. Chuyển sang CPU. Chi tiết: {gpu_check_err}", "warning")

            ocr_activated = self.ocr_switch_var.get()
            run_ocr = ocr_activated and (self.video_crop_coords is not None)

            if ocr_activated and not self.video_crop_coords:
                self.log_message("[OCR] OCR đang bật nhưng chưa có vùng quét. Lần chạy này sẽ dùng Whisper thuần.", "warning")
            elif not ocr_activated:
                self.log_message("[OCR] OCR đang tắt. Lần chạy này sẽ dùng Whisper thuần.", "info")

            if run_ocr:
                try:
                    reader, cap_ocr = self.initialize_ocr_reader(video_path_str, use_gpu)
                except Exception as ocr_init_err:
                    reader = None
                    cap_ocr = None
                    self.log_message(f"[OCR] Khởi tạo PaddleOCR thất bại. Fallback sang Whisper thuần: {ocr_init_err}", "warning")

            model_map = {
                "Tiny (Nhẹ nhất)": "tiny",
                "Base (Mặc định)": "base",
                "Small (Cân bằng)": "small",
                "Medium (Nặng)": "medium",
                "Large-V3 (Chính xác nhất)": "large-v3"
            }
            model_size = model_map.get(self.model_var.get(), "base")
            self.log_message(f"[WHISPER] Đang nạp mô hình '{model_size}' trên {device}...", "info")

            from faster_whisper import WhisperModel

            try:
                model = WhisperModel(
                    model_size,
                    device=device,
                    compute_type=compute_type,
                    download_root=str(Path(__file__).parent / "models")
                )
            except Exception as exc:
                if device == "cuda":
                    self.log_message(f"[WHISPER] Không thể nạp mô hình trên GPU: {exc}", "warning")
                    self.log_message("[WHISPER] Tự động fallback sang CPU (int8).", "warning")
                    device = "cpu"
                    compute_type = "int8"
                    model = WhisperModel(
                        model_size,
                        device=device,
                        compute_type=compute_type,
                        download_root=str(Path(__file__).parent / "models")
                    )
                else:
                    raise

            self.log_message("[WHISPER] Nạp mô hình thành công.", "success")

            if self.stop_event.is_set():
                return

            lang_map = {
                "Tiếng Trung (ZH)": "zh",
                "Tiếng Anh (EN)": "en",
                "Tiếng Nhật (JA)": "ja",
                "Tự động phát hiện (Auto)": None
            }
            lang_code = lang_map.get(self.lang_var.get(), None)

            self.set_progress_state("3/4 • Nhận dạng giọng nói", progress=0.30, color="#cbd5e1")
            self.update_runtime_status("Đang nhận dạng giọng nói và đồng bộ OCR...", "#60a5fa")
            self.log_message("[WHISPER] Đang thực hiện Speech-to-Text...", "info")

            segments_list = []
            transcribe_kwargs = dict(
                audio=str(temp_wav_path),
                language=lang_code,
                beam_size=5,
                vad_filter=True,
                vad_parameters=dict(min_silence_duration_ms=500),
            )

            try:
                segments, info = model.transcribe(**transcribe_kwargs)
            except RuntimeError as exc:
                error_text = str(exc)
                if device == "cuda" and ("cublas64_12.dll" in error_text or "cannot be loaded" in error_text):
                    self.log_message(f"[WHISPER] CUDA runtime chưa đầy đủ: {error_text}", "warning")
                    self.log_message("[WHISPER] Tự động fallback sang CPU để tránh crash.", "warning")
                    self.update_runtime_status("Thiếu CUDA DLL cho Faster-Whisper. Đang fallback sang CPU...", "#fbbf24")
                    device = "cpu"
                    compute_type = "int8"
                    model = WhisperModel(
                        model_size,
                        device=device,
                        compute_type=compute_type,
                        download_root=str(Path(__file__).parent / "models")
                    )
                    segments, info = model.transcribe(**transcribe_kwargs)
                else:
                    raise

            total_duration = info.duration
            transcription_started_at = time.time()
            prefer_ocr_language = info.language in {"zh", "ja", "ko"}
            self.log_message(f"[WHISPER] Ngôn ngữ phát hiện: {info.language} (độ tin cậy: {info.language_probability:.2f})")
            self.log_message(f"[WHISPER] Tổng thời lượng video: {total_duration:.2f} giây")

            prev_cropped_frame = None
            prev_ocr_text = ""
            prev_ocr_confidence = 0.0

            for segment in segments:
                if self.stop_event.is_set():
                    self.log_message("[HỆ THỐNG] Người dùng đã hủy tác vụ trong bước nhận dạng.", "warning")
                    return

                final_text = segment.text.strip()
                self.log_message(f"[AUDIO-WHISPER] {final_text}")

                if reader and cap_ocr and self.video_crop_coords:
                    try:
                        timestamp = (segment.start + segment.end) / 2
                        cap_ocr.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
                        ret, frame = cap_ocr.read()

                        if ret:
                            v_x1, v_y1, v_x2, v_y2 = self.video_crop_coords
                            h_max, w_max, _ = frame.shape
                            v_x1 = max(0, min(v_x1, w_max))
                            v_x2 = max(0, min(v_x2, w_max))
                            v_y1 = max(0, min(v_y1, h_max))
                            v_y2 = max(0, min(v_y2, h_max))

                            if (v_x2 - v_x1) > 5 and (v_y2 - v_y1) > 5:
                                cropped_frame = frame[v_y1:v_y2, v_x1:v_x2]
                                ocr_mode = self.ocr_mode_var.get()
                                is_duplicate = False

                                if ocr_mode == "Quét nhanh (Bỏ qua frame trùng)" and prev_cropped_frame is not None:
                                    if cropped_frame.shape == prev_cropped_frame.shape:
                                        import numpy as np

                                        err = np.sum((cropped_frame.astype("float") - prev_cropped_frame.astype("float")) ** 2)
                                        err /= float(cropped_frame.shape[0] * cropped_frame.shape[1] * cropped_frame.shape[2])
                                        if err < 150.0:
                                            is_duplicate = True

                                if is_duplicate:
                                    ocr_text = prev_ocr_text
                                    ocr_confidence = prev_ocr_confidence
                                    self.log_message(f"[IMAGE-OCR] Frame trùng, dùng lại kết quả cũ: '{ocr_text}'", "info")
                                else:
                                    ocr_result = reader.readtext(cropped_frame, detail=1)
                                    ocr_text_parts = []
                                    ocr_conf_scores = []
                                    for item in ocr_result:
                                        if len(item) >= 3:
                                            _, text_part, conf = item
                                            if text_part:
                                                ocr_text_parts.append(str(text_part).strip())
                                                try:
                                                    ocr_conf_scores.append(float(conf))
                                                except Exception:
                                                    pass

                                    ocr_text = " ".join(ocr_text_parts).strip()
                                    ocr_confidence = sum(ocr_conf_scores) / len(ocr_conf_scores) if ocr_conf_scores else 0.0
                                    prev_cropped_frame = cropped_frame.copy()
                                    prev_ocr_text = ocr_text
                                    prev_ocr_confidence = ocr_confidence

                                if ocr_text:
                                    use_ocr_text, decision_reason = self.should_use_ocr_result(
                                        final_text,
                                        ocr_text,
                                        ocr_confidence,
                                        prefer_ocr_language=prefer_ocr_language,
                                    )
                                    if use_ocr_text:
                                        final_text = self.normalize_ocr_text(ocr_text)
                                        self.log_message(
                                            f"[IMAGE-OCR] Dùng OCR (conf={ocr_confidence:.2f}, reason={decision_reason}): {final_text}",
                                            "success",
                                        )
                                    else:
                                        self.log_message(
                                            f"[IMAGE-OCR] Bỏ qua OCR (conf={ocr_confidence:.2f}, reason={decision_reason}), giữ Whisper.",
                                            "info",
                                        )
                                else:
                                    self.log_message("[IMAGE-OCR] Không phát hiện chữ, giữ kết quả Whisper.", "info")
                    except Exception as ocr_err:
                        self.log_message(f"[OCR] Lỗi phân tích khung hình, giữ kết quả Whisper: {ocr_err}", "warning")

                segment_data = {
                    "start": segment.start,
                    "end": segment.end,
                    "text": final_text
                }
                segments_list.append(segment_data)

                speech_ratio = min(1.0, segment.end / total_duration) if total_duration > 0 else 0.0
                progress = 0.30 + (0.60 * speech_ratio)
                elapsed = max(0.1, time.time() - transcription_started_at)
                remaining_sec = None
                if speech_ratio > 0:
                    remaining_sec = max(0, int(elapsed * (1 - speech_ratio) / speech_ratio))

                self.update_progress(progress, remaining_sec, phase="3/4 • Nhận dạng giọng nói")

                start_str = format_seconds_to_time(segment.start)
                end_str = format_seconds_to_time(segment.end)
                self.log_message(f"[{start_str} -> {end_str}] {final_text}")

            if self.stop_event.is_set():
                return

            if not segments_list:
                self.log_message("[CẢNH BÁO] Không có segment nào được tạo ra từ video.", "warning")
                self.update_runtime_status("Không thu được dữ liệu thoại từ video.", "#fbbf24")
                self.set_progress_state("Không có dữ liệu để xuất", progress=0.0, color="#fbbf24")
                return

            output_dir = self.get_effective_output_dir(create=True)
            self.last_output_folder = str(output_dir)
            srt_output_path = output_dir / f"{video_path_obj.stem}.srt"
            txt_output_path = output_dir / f"{video_path_obj.stem}.txt"

            self.set_progress_state("4/4 • Ghi file SRT và TXT", progress=0.94, color="#cbd5e1")
            self.update_runtime_status("Đang ghi file kết quả...", "#60a5fa")
            self.log_message(f"[EXPORT] Đang ghi kết quả vào thư mục: {output_dir}", "info")

            with open(srt_output_path, "w", encoding="utf-8") as f_srt, open(txt_output_path, "w", encoding="utf-8") as f_txt:
                for idx, segment in enumerate(segments_list, start=1):
                    start_srt = format_seconds_to_srt_time(segment["start"])
                    end_srt = format_seconds_to_srt_time(segment["end"])
                    text = segment["text"].strip()
                    f_srt.write(f"{idx}\n{start_srt} --> {end_srt}\n{text}\n\n")
                    f_txt.write(f"{text}\n")

            self.log_message(f"[THÀNH CÔNG] Đã xuất file SRT: {srt_output_path}", "success")
            self.log_message(f"[THÀNH CÔNG] Đã xuất file TXT: {txt_output_path}", "success")
            self.update_runtime_status("Hoàn tất. File SRT/TXT đã sẵn sàng.", "#deff9a")
            self.update_progress(1.0, 0, phase="Hoàn tất")
            self.refresh_output_path_label()

        except Exception:
            error_details = traceback.format_exc()
            self.log_message(f"[LỖI HỆ THỐNG] Đã xảy ra lỗi nghiêm trọng:\n{error_details}", "error")
            self.update_runtime_status("Đã xảy ra lỗi trong quá trình xử lý. Xem console để biết chi tiết.", "#ef4444")
            self.set_progress_state("Lỗi xử lý • Xem console để biết chi tiết", progress=0.0, color="#ef4444")
        finally:
            if cap_ocr:
                try:
                    cap_ocr.release()
                except Exception:
                    pass

            self.ffmpeg_process = None
            self.clean_temp_file(temp_wav_path)
            self.log_message("==================================================")
            self.after(0, self.reset_ui_state)

    def process_video_task_v2(self):
        video_path_str = os.path.abspath(os.path.normpath(self.video_path))
        video_path_obj = Path(video_path_str)
        temp_dir = tempfile.gettempdir()
        temp_wav_path = Path(os.path.abspath(os.path.normpath(os.path.join(temp_dir, f"temp_{video_path_obj.stem}.wav"))))
        processing_mode = self.get_processing_mode_key()
        hybrid_strategy = self.get_hybrid_strategy_key()
        mode_label_map = {
            "hybrid": "Whisper + OCR",
            "ocr_only": "Chỉ OCR",
            "whisper_only": "Chỉ Whisper",
        }
        use_whisper = processing_mode in {"hybrid", "whisper_only"}
        use_ocr = processing_mode in {"hybrid", "ocr_only"} and (self.video_crop_coords is not None)
        hybrid_ocr_first = processing_mode == "hybrid" and use_ocr and hybrid_strategy == "ocr_first"
        hybrid_whisper_first = processing_mode == "hybrid" and use_ocr and hybrid_strategy == "whisper_first"
        ocr_backend_label = self.get_ocr_backend_label(processing_mode) if processing_mode in {"hybrid", "ocr_only"} else None

        self.log_message("==================================================")
        self.log_message("[HỆ THỐNG] Bắt đầu quá trình xử lý video...")
        self.log_message(f"[HỆ THỐNG] Video nguồn: {video_path_str}")
        self.log_message(f"[CẤU HÌNH] Luồng xử lý: {mode_label_map.get(processing_mode, processing_mode)}", "info")
        if processing_mode == "hybrid" and use_ocr:
            self.log_message(f"[CẤU HÌNH] Chiến lược hybrid: {'OCR trước' if hybrid_ocr_first else 'Whisper trước'}", "info")
        if use_whisper:
            self.log_message(f"[HỆ THỐNG] File audio tạm: {temp_wav_path}")

        if self.video_crop_coords:
            self.log_message(f"[CẤU HÌNH] Vùng quét OCR trên video: {self.video_crop_coords}", "info")
            if ocr_backend_label:
                self.log_message(f"[CẤU HÌNH] OCR backend: {ocr_backend_label}", "info")
        elif processing_mode == "ocr_only":
            self.log_message("[LỖI] Chế độ Chỉ OCR cần vùng quét subtitle trên preview video.", "error")
            self.update_runtime_status("Chế độ Chỉ OCR cần vùng subtitle đã khoanh trên preview.", "#ef4444")
            self.set_progress_state("Lỗi • Thiếu vùng OCR", progress=0.0, color="#ef4444")
            return
        elif processing_mode == "hybrid":
            self.log_message("[OCR] Không có vùng quét OCR. Lần chạy này sẽ fallback sang Whisper thuần.", "warning")

        cap_ocr = None
        reader = None

        try:
            use_gpu = self.gpu_switch_var.get()
            segments_list = []

            if use_whisper:
                extract_phase = "1/5 • Tách audio từ video" if processing_mode == "hybrid" and use_ocr else "1/4 • Tách audio từ video"
                self.set_progress_state(extract_phase, progress=0.05, color="#cbd5e1")
                self.log_message("[HỆ THỐNG] Đang bóc tách audio bằng FFmpeg...", "info")

                startupinfo = None
                if os.name == "nt":
                    startupinfo = subprocess.STARTUPINFO()
                    startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW

                self.ffmpeg_process = subprocess.Popen(
                    [
                        getattr(self, "ffmpeg_command", "ffmpeg"),
                        "-i", video_path_str,
                        "-ar", "16000",
                        "-ac", "1",
                        "-c:a", "pcm_s16le",
                        str(temp_wav_path),
                        "-y"
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    startupinfo=startupinfo
                )

                while self.ffmpeg_process.poll() is None:
                    if self.stop_event.is_set():
                        self.ffmpeg_process.terminate()
                        self.ffmpeg_process.wait()
                        self.log_message("[HỆ THỐNG] Người dùng đã hủy tác vụ trong bước tách audio.", "warning")
                        return
                    time.sleep(0.1)

                if self.ffmpeg_process.returncode != 0:
                    stderr_output = self.ffmpeg_process.stderr.read().decode("utf-8", errors="ignore")
                    self.log_message(f"[LỖI] FFmpeg thất bại:\n{stderr_output}", "error")
                    self.update_runtime_status("Không thể tách audio từ video.", "#ef4444")
                    self.set_progress_state("Lỗi • Không thể tách audio", progress=0.0, color="#ef4444")
                    return

                self.log_message("[HỆ THỐNG] Trích xuất audio thành công.", "success")

            if self.stop_event.is_set():
                return

            if use_ocr:
                if processing_mode == "ocr_only":
                    init_progress = 0.08
                    self.set_progress_state("1/3 • Khởi tạo OCR", progress=init_progress, color="#cbd5e1")
                    self.update_runtime_status("Đang khởi tạo OCR subtitle...", "#60a5fa")
                    try:
                        reader, cap_ocr = self.initialize_ocr_reader(video_path_str, use_gpu)
                    except Exception as ocr_init_err:
                        reader = None
                        cap_ocr = None
                        self.log_message(f"[OCR] Khởi tạo {ocr_backend_label or 'OCR'} thất bại: {ocr_init_err}", "error")
                        self.update_runtime_status("Không thể khởi tạo OCR-only pipeline.", "#ef4444")
                        self.set_progress_state("Lỗi • OCR không khởi tạo được", progress=0.0, color="#ef4444")
                        return
                elif hybrid_ocr_first:
                    self.set_progress_state("2/5 • Khởi tạo OCR", progress=0.18, color="#cbd5e1")
                    self.update_runtime_status("Đang khởi tạo OCR subtitle để lấy timeline trước...", "#60a5fa")
                    try:
                        reader, cap_ocr = self.initialize_ocr_reader(video_path_str, use_gpu)
                    except Exception as ocr_init_err:
                        reader = None
                        cap_ocr = None
                        use_ocr = False
                        hybrid_ocr_first = False
                        self.log_message(f"[OCR] Khởi tạo {ocr_backend_label or 'OCR'} thất bại. Fallback sang Whisper thuần: {ocr_init_err}", "warning")
                elif hybrid_whisper_first:
                    self.log_message(
                        f"[OCR] Hybrid mode sẽ khởi tạo {ocr_backend_label or 'OCR'} sau khi Whisper hoàn tất để tránh chiếm VRAM GPU quá sớm.",
                        "info",
                    )

            if hybrid_ocr_first and use_ocr and reader and cap_ocr:
                self.update_runtime_status(f"Đang quét subtitle bằng {ocr_backend_label or 'OCR'} để dựng timeline trước...", "#60a5fa")
                self.set_progress_state("2/5 • Quét OCR subtitle", progress=0.18, color="#cbd5e1")
                segments_list = self.extract_segments_via_ocr_only(
                    video_path_str,
                    reader,
                    cap_ocr,
                    phase_label="2/5 • Quét OCR subtitle",
                    progress_base=0.18,
                    progress_span=0.34,
                )
                self.log_message(
                    f"[OCR] Timeline subtitle đã sẵn sàng với {len(segments_list)} cue. Chuyển sang Whisper để làm sạch nội dung.",
                    "success",
                )

                if cap_ocr:
                    try:
                        cap_ocr.release()
                    except Exception:
                        pass
                    cap_ocr = None
                self.stop_paddle_ocr_worker()
                reader = None

                if not segments_list:
                    hybrid_ocr_first = False
                    use_ocr = False
                    self.log_message("[OCR] Không dựng được timeline từ OCR. Fallback sang Whisper thuần cho lần chạy này.", "warning")

            if not use_whisper:
                if segments_list:
                    self.update_runtime_status("OCR-first đã dựng xong timeline. Chuẩn bị ghi file kết quả...", "#60a5fa")
                    self.log_message(
                        f"[OCR] Đã có {len(segments_list)} cue OCR, chuẩn bị xuất.",
                        "success",
                    )
                else:
                    self.update_runtime_status(f"Đang quét subtitle trực tiếp từ video bằng {ocr_backend_label or 'OCR'}...", "#60a5fa")
                    self.set_progress_state("2/3 • Quét OCR subtitle", progress=0.18, color="#cbd5e1")
                    segments_list = self.extract_segments_via_ocr_only(video_path_str, reader, cap_ocr)
            else:
                device = "cpu"
                compute_type = "int8"

                if use_gpu:
                    try:
                        import ctranslate2

                        if ctranslate2.get_cuda_device_count() > 0:
                            device = "cuda"
                            compute_type = "float16"
                            self.log_message("[WHISPER] CTranslate2 phát hiện GPU CUDA. Faster-Whisper sẽ ưu tiên chạy trên GPU.", "success")
                        else:
                            self.log_message("[WHISPER] CTranslate2 không phát hiện GPU CUDA khả dụng. Chuyển sang CPU.", "warning")
                    except Exception as gpu_check_err:
                        self.log_message(f"[WHISPER] Không thể kiểm tra CUDA qua CTranslate2. Chuyển sang CPU. Chi tiết: {gpu_check_err}", "warning")

                model_map = {
                    "Tiny (Nhẹ nhất)": "tiny",
                    "Base (Mặc định)": "base",
                    "Small (Cân bằng)": "small",
                    "Medium (Nặng)": "medium",
                    "Large-V3 (Chính xác nhất)": "large-v3"
                }
                model_size = model_map.get(self.model_var.get(), "base")
                self.log_message(f"[WHISPER] Đang nạp mô hình '{model_size}' trên {device}...", "info")

                from faster_whisper import WhisperModel

                try:
                    model = WhisperModel(
                        model_size,
                        device=device,
                        compute_type=compute_type,
                        download_root=str(Path(__file__).parent / "models")
                    )
                except Exception as exc:
                    if device == "cuda":
                        self.log_message(f"[WHISPER] Không thể nạp mô hình trên GPU: {exc}", "warning")
                        self.log_message("[WHISPER] Tự động fallback sang CPU (int8).", "warning")
                        device = "cpu"
                        compute_type = "int8"
                        model = WhisperModel(
                            model_size,
                            device=device,
                            compute_type=compute_type,
                            download_root=str(Path(__file__).parent / "models")
                        )
                    else:
                        raise

                self.log_message("[WHISPER] Nạp mô hình thành công.", "success")

                if self.stop_event.is_set():
                    return

                lang_map = {
                    "Tiếng Trung (ZH)": "zh",
                    "Tiếng Anh (EN)": "en",
                    "Tiếng Nhật (JA)": "ja",
                    "Tự động phát hiện (Auto)": None
                }
                lang_code = lang_map.get(self.lang_var.get(), None)

                if hybrid_ocr_first:
                    whisper_phase_label = "3/5 • Whisper hậu kiểm"
                    whisper_phase_progress = 0.56
                    self.update_runtime_status("Đang dùng Whisper để làm sạch nội dung theo timeline OCR...", "#60a5fa")
                else:
                    whisper_phase_label = "3/5 • Nhận dạng giọng nói" if processing_mode == "hybrid" and use_ocr else "3/4 • Nhận dạng giọng nói"
                    whisper_phase_progress = 0.30
                    self.update_runtime_status("Đang nhận dạng giọng nói bằng Whisper...", "#60a5fa")

                self.set_progress_state(whisper_phase_label, progress=whisper_phase_progress, color="#cbd5e1")
                self.log_message("[WHISPER] Đang thực hiện Speech-to-Text...", "info")

                transcribe_kwargs = dict(
                    audio=str(temp_wav_path),
                    language=lang_code,
                    beam_size=5,
                    vad_filter=True,
                    vad_parameters=dict(min_silence_duration_ms=500),
                    word_timestamps=False,
                )

                if hybrid_ocr_first:
                    self.log_message(
                        "[WHISPER] OCR-first dùng timeline OCR nên tắt word_timestamps để tránh nghẽn alignment cuối video.",
                        "info",
                    )

                if hybrid_ocr_first:
                    whisper_progress_span = 0.30
                elif hybrid_whisper_first:
                    whisper_progress_span = 0.34
                else:
                    whisper_progress_span = 0.60

                try:
                    segments, info, total_duration = self.transcribe_whisper_with_progress(
                        model,
                        transcribe_kwargs,
                        whisper_phase_label,
                        whisper_phase_progress,
                        whisper_progress_span,
                    )
                except RuntimeError as exc:
                    error_text = str(exc)
                    if device == "cuda" and self.is_whisper_cuda_runtime_error(error_text):
                        if "cublas64_12.dll" in error_text or "cannot be loaded" in error_text:
                            self.log_message(f"[WHISPER] CUDA runtime chưa đầy đủ: {error_text}", "warning")
                            self.update_runtime_status("Thiếu CUDA DLL cho Faster-Whisper. Đang fallback sang CPU...", "#fbbf24")
                        else:
                            self.log_message(f"[WHISPER] GPU không đủ tài nguyên hoặc lỗi runtime khi generate: {error_text}", "warning")
                            self.update_runtime_status("GPU không đủ tài nguyên cho Whisper hiện tại. Đang fallback sang CPU...", "#fbbf24")

                        self.log_message("[WHISPER] Tự động fallback sang CPU để tránh crash.", "warning")
                        device = "cpu"
                        compute_type = "int8"
                        model = WhisperModel(
                            model_size,
                            device=device,
                            compute_type=compute_type,
                            download_root=str(Path(__file__).parent / "models")
                        )
                        segments, info, total_duration = self.transcribe_whisper_with_progress(
                            model,
                            transcribe_kwargs,
                            whisper_phase_label,
                            whisper_phase_progress,
                            whisper_progress_span,
                        )
                    else:
                        raise

                if self.stop_event.is_set():
                    return

                prefer_ocr_language = info.language in {"zh", "ja", "ko"} or self.selected_lang_prefers_cjk()
                ocr_timeline_segments = list(segments_list) if hybrid_ocr_first else None
                if hybrid_ocr_first:
                    segments_list = []
                self.log_message(f"[WHISPER] Sẵn sàng hậu kiểm với {len(segments)} segment giọng nói.", "info")

                for segment_index, segment in enumerate(segments, start=1):
                    if self.stop_event.is_set():
                        self.log_message("[HỆ THỐNG] Người dùng đã hủy tác vụ trong bước nhận dạng.", "warning")
                        return

                    whisper_text = segment.text.strip()
                    if not hybrid_ocr_first:
                        segments_list.append(
                            {
                                "start": segment.start,
                                "end": segment.end,
                                "text": whisper_text,
                            }
                        )

                    if not hybrid_ocr_first and not hybrid_whisper_first:
                        start_str = format_seconds_to_time(segment.start)
                        end_str = format_seconds_to_time(segment.end)
                        self.log_message(f"[{start_str} -> {end_str}] {whisper_text}")

                if hybrid_ocr_first and ocr_timeline_segments:
                    self.set_progress_state("4/5 • Đối chiếu OCR với Whisper", progress=0.88, color="#cbd5e1")
                    self.update_runtime_status("Đang đối chiếu OCR-first với Whisper bằng overlap nhẹ...", "#60a5fa")
                    self.log_message(
                        f"[WHISPER-FUSION] OCR giữ timeline chính; Whisper chỉ sửa cue nghi ngờ, không viết lại toàn bộ subtitle.",
                        "info",
                    )
                    segments_list = self.fuse_ocr_whisper_entries(
                        ocr_timeline_segments,
                        segments,
                        prefer_ocr_language=prefer_ocr_language,
                        progress_base=0.88,
                        progress_span=0.04,
                        phase_label="4/5 • Đối chiếu OCR với Whisper",
                    )
                    self.update_progress(0.92, 0, phase="4/5 • Đối chiếu OCR với Whisper")
                    self.log_message(
                        f"[WHISPER-FUSION] Hoàn tất đối chiếu, còn {len(segments_list)} cue sẵn sàng xuất.",
                        "success",
                    )

                if hybrid_whisper_first and segments_list:
                    can_run_ocr_post_pass = True
                    if reader is None or cap_ocr is None:
                        self.set_progress_state("4/5 • Khởi tạo OCR hậu kiểm", progress=0.64, color="#cbd5e1")
                        self.update_runtime_status(f"Whisper đã xong. Đang khởi tạo {ocr_backend_label or 'OCR'} cho bước hậu kiểm...", "#60a5fa")
                        try:
                            reader, cap_ocr = self.initialize_ocr_reader(video_path_str, use_gpu)
                        except Exception as ocr_init_err:
                            can_run_ocr_post_pass = False
                            self.log_message(
                                f"[OCR] Không thể khởi tạo {ocr_backend_label or 'OCR'} cho bước hậu kiểm. Giữ kết quả Whisper: {ocr_init_err}",
                                "warning",
                            )

                    if can_run_ocr_post_pass and reader and cap_ocr:
                        self.set_progress_state("4/5 • Hậu kiểm OCR subtitle", progress=0.68, color="#cbd5e1")
                        self.update_runtime_status(f"Whisper đã xong. Đang dùng {ocr_backend_label or 'OCR'} quét lại subtitle theo từng segment...", "#60a5fa")
                        ocr_started_at = time.time()
                        refined_segments = []
                        total_segment_count = max(1, len(segments_list))

                        for idx, segment_data in enumerate(segments_list, start=1):
                            if self.stop_event.is_set():
                                self.log_message("[HỆ THỐNG] Người dùng đã hủy tác vụ trong bước hậu kiểm OCR.", "warning")
                                return

                            final_text = segment_data["text"].strip()

                            try:
                                ocr_candidate = self.sample_ocr_candidate_for_segment(
                                    cap_ocr,
                                    reader,
                                    segment_data["start"],
                                    segment_data["end"],
                                    profile="hybrid",
                                    prefer_ocr_language=prefer_ocr_language,
                                    whisper_text=final_text,
                                )
                                ocr_text = ocr_candidate.get("text", "")
                                ocr_confidence = ocr_candidate.get("confidence", 0.0)

                                if ocr_text:
                                    use_ocr_text, decision_reason = self.should_use_ocr_result(
                                        final_text,
                                        ocr_text,
                                        ocr_confidence,
                                        prefer_ocr_language=prefer_ocr_language,
                                    )
                                    if use_ocr_text:
                                        final_text = self.normalize_ocr_text(ocr_text)
                                        self.log_message(
                                            f"[IMAGE-OCR] Dùng OCR (conf={ocr_confidence:.2f}, samples={ocr_candidate.get('sample_count', 0)}, variant={ocr_candidate.get('variant', 'raw')}, reason={decision_reason}): {final_text}",
                                            "success",
                                        )
                                    else:
                                        self.log_message(
                                            f"[IMAGE-OCR] Bỏ qua OCR (conf={ocr_confidence:.2f}, samples={ocr_candidate.get('sample_count', 0)}, reason={decision_reason}), giữ Whisper.",
                                            "info",
                                        )
                                else:
                                    self.log_message("[IMAGE-OCR] Không phát hiện chữ ổn định trong segment, giữ kết quả Whisper.", "info")
                            except Exception as ocr_err:
                                self.log_message(f"[OCR] Lỗi phân tích nhiều khung hình, giữ kết quả Whisper: {ocr_err}", "warning")

                            refined_segments.append(
                                {
                                    "start": segment_data["start"],
                                    "end": segment_data["end"],
                                    "text": final_text,
                                }
                            )

                            progress = 0.68 + (0.24 * (idx / total_segment_count))
                            elapsed = max(0.1, time.time() - ocr_started_at)
                            remaining_sec = max(0, int(elapsed * (total_segment_count - idx) / idx))
                            self.update_progress(progress, remaining_sec, phase="4/5 • Hậu kiểm OCR subtitle")

                            start_str = format_seconds_to_time(segment_data["start"])
                            end_str = format_seconds_to_time(segment_data["end"])
                            self.log_message(f"[{start_str} -> {end_str}] {final_text}")

                        segments_list = refined_segments

            if self.stop_event.is_set():
                return

            if segments_list:
                before_merge_count = len(segments_list)
                self.log_message(f"[HỆ THỐNG] Đang gom cue trùng/lặp trước khi xuất: {before_merge_count} cue.", "info")
                segments_list = self.merge_adjacent_segments(segments_list, max_gap_seconds=0.30)
                self.log_message(f"[HỆ THỐNG] Sau khi gom cue: {len(segments_list)} cue sẵn sàng xuất.", "info")

            if not segments_list:
                self.log_message("[CẢNH BÁO] Không có segment nào được tạo ra từ video.", "warning")
                self.update_runtime_status("Không thu được dữ liệu subtitle từ video.", "#fbbf24")
                self.set_progress_state("Không có dữ liệu để xuất", progress=0.0, color="#fbbf24")
                return

            output_dir = self.get_effective_output_dir(create=True)
            self.last_output_folder = str(output_dir)
            srt_output_path = output_dir / f"{video_path_obj.stem}.srt"
            txt_output_path = output_dir / f"{video_path_obj.stem}.txt"

            if processing_mode == "ocr_only":
                final_phase = "3/3 • Ghi file SRT và TXT"
            elif processing_mode == "hybrid" and use_ocr:
                final_phase = "5/5 • Ghi file SRT và TXT"
            else:
                final_phase = "4/4 • Ghi file SRT và TXT"
            self.set_progress_state(final_phase, progress=0.94, color="#cbd5e1")
            self.update_runtime_status("Đang ghi file kết quả...", "#60a5fa")
            self.log_message(f"[EXPORT] Đang ghi kết quả vào thư mục: {output_dir}", "info")

            with open(srt_output_path, "w", encoding="utf-8") as f_srt, open(txt_output_path, "w", encoding="utf-8") as f_txt:
                for idx, segment in enumerate(segments_list, start=1):
                    start_srt = format_seconds_to_srt_time(segment["start"])
                    end_srt = format_seconds_to_srt_time(segment["end"])
                    text = segment["text"].strip()
                    f_srt.write(f"{idx}\n{start_srt} --> {end_srt}\n{text}\n\n")
                    f_txt.write(f"{text}\n")

            self.log_message(f"[THÀNH CÔNG] Đã xuất file SRT: {srt_output_path}", "success")
            self.log_message(f"[THÀNH CÔNG] Đã xuất file TXT: {txt_output_path}", "success")
            self.update_runtime_status("Hoàn tất. File SRT/TXT đã sẵn sàng.", "#deff9a")
            self.update_progress(1.0, 0, phase="Hoàn tất")
            self.refresh_output_path_label()

        except Exception:
            error_details = traceback.format_exc()
            self.log_message(f"[LỖI HỆ THỐNG] Đã xảy ra lỗi nghiêm trọng:\n{error_details}", "error")
            self.update_runtime_status("Đã xảy ra lỗi trong quá trình xử lý. Xem console để biết chi tiết.", "#ef4444")
            self.set_progress_state("Lỗi xử lý • Xem console để biết chi tiết", progress=0.0, color="#ef4444")
        finally:
            if cap_ocr:
                try:
                    cap_ocr.release()
                except Exception:
                    pass

            self.stop_paddle_ocr_worker()

            self.ffmpeg_process = None
            if use_whisper:
                self.clean_temp_file(temp_wav_path)
            self.log_message("==================================================")
            self.after(0, self.reset_ui_state)

    def clean_temp_file(self, file_path):
        if Path(file_path).exists():
            try:
                Path(file_path).unlink()
                self.log_message("[HỆ THỐNG] Đã xóa file audio tạm.", "info")
            except Exception as exc:
                self.log_message(f"[CẢNH BÁO] Không thể xóa file tạm: {exc}", "warning")

    def reset_ui_state(self):
        self.is_processing = False

        self.btn_select_video.configure(state="normal")
        self.combo_processing_mode.configure(state="normal")
        self.combo_hybrid_strategy.configure(state="normal" if self.get_processing_mode_key() == "hybrid" else "disabled")
        self.combo_model.configure(state="normal")
        self.combo_lang.configure(state="normal")
        self.switch_gpu.configure(state="normal")
        self.btn_choose_output.configure(state="normal")

        self.combo_model.configure(state="disabled" if self.get_processing_mode_key() == "ocr_only" else "normal")
        self.combo_ocr_mode.configure(state="normal" if self.mode_uses_ocr() else "disabled")

        if self.stop_event.is_set():
            self.set_progress_state("Đã hủy tác vụ • Sẵn sàng cho lần chạy mới", progress=0.0, color="#94a3b8")
            self.update_runtime_status("Tác vụ đã được hủy. Có thể chạy lại với cấu hình mới.", "#fbbf24")
        elif self.dependencies_ready and self.video_path and self.progress_bar.get() < 1.0:
            self.set_progress_state("Sẵn sàng • Có thể bắt đầu trích xuất", progress=0.0, color="#94a3b8")
            self.update_runtime_status("Sẵn sàng cho lần chạy tiếp theo.", "#deff9a")
        elif self.dependencies_ready and not self.video_path:
            self.set_progress_state("Sẵn sàng • Chọn video để bắt đầu", progress=0.0, color="#94a3b8")
            self.update_runtime_status("Sẵn sàng trích xuất offline. Hãy chọn video để bắt đầu.", "#deff9a")

        self.refresh_preview_scrubber_ui()
        self.update_ocr_status_ui()
        self.refresh_action_button_state()

if __name__ == "__main__":
    app = LinguaSubApp()
    app.mainloop()
