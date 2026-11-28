import os
import sys
import time
import threading
import multiprocessing as mp
import subprocess
import ctypes
import numpy as np
import customtkinter as ctk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk

# Import our custom AVI KAXC reader and ultra-fast export engine
from kax_reader import KaxVideoReader
from export_engine import export_video_fast

# Set CustomTkinter Appearance
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

class VideoEditorApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        
        self.title("Karaoke Video Background Editor (KAXC Supported)")
        self.geometry("1100x700")
        self.minsize(950, 600)

        # Set window icon if bundled or present locally
        try:
            base_res = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
            for candidate in (
                os.path.join(base_res, "app_icon.ico"),
                os.path.join(base_res, "packaging", "app_icon.ico"),
            ):
                if os.path.exists(candidate):
                    self.iconbitmap(candidate)
                    break
        except Exception:
            pass
        
        # Video state variables
        self.video_reader = None
        self.bg_image_raw = None
        self.bg_image_resized = None
        self.bg_rgba_cached = None
        
        self.is_playing = False
        self.current_frame_idx = 0
        self.exporting = False
        self.cancel_export_flag = False
        
        # Cache for performance
        self.current_video_path = ""
        self.current_bg_path = ""
        
        # Build UI
        self.create_widgets()
        
        # Try to auto-load default files if they exist
        self.auto_load_defaults()

    def detect_gpu_encoder(self):
        try:
            startupinfo = subprocess.STARTUPINFO()
            startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            startupinfo.wShowWindow = subprocess.SW_HIDE
            gpu_info = ""
            try:
                res = subprocess.run(
                    ["wmic", "path", "win32_VideoController", "get", "name"],
                    capture_output=True,
                    text=True,
                    startupinfo=startupinfo,
                    timeout=5,
                )
                gpu_info = res.stdout.lower()
            except Exception:
                pass
            if not gpu_info:
                res = subprocess.run(
                    ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_VideoController).Name"],
                    capture_output=True,
                    text=True,
                    startupinfo=startupinfo,
                    timeout=5,
                )
                gpu_info = res.stdout.lower()
            if "nvidia" in gpu_info:
                return "NVIDIA GPU (h264_nvenc - Nhanh nhất)"
            elif "amd" in gpu_info or "radeon" in gpu_info:
                return "AMD GPU (h264_amf - Nhanh)"
            elif "intel" in gpu_info:
                return "Intel GPU (h264_qsv - Nhanh)"
        except Exception as e:
            print(f"Error detecting GPU: {e}")
        return "CPU (libx264 - Chuẩn, Đẹp)"

    def create_widgets(self):
        # Configure grid layout: 2 columns, 1 row
        self.grid_columnconfigure(0, weight=4, minsize=400) # Control Panel
        self.grid_columnconfigure(1, weight=6, minsize=500) # Preview Panel
        self.grid_rowconfigure(0, weight=1)
        
        # ==========================================
        # LEFT PANEL - CONTROL PANEL (SCROLLABLE)
        # ==========================================
        self.left_panel = ctk.CTkScrollableFrame(self, label_text="BẢNG ĐIỀU KHIỂN / CẤU HÌNH")
        self.left_panel.grid(row=0, column=0, padx=15, pady=15, sticky="nsew")
        self.left_panel.grid_columnconfigure(0, weight=1)
        
        # --- SECTION 1: FILE PATHS ---
        self.create_section_header(self.left_panel, "1. Đường dẫn Tập tin")
        
        # Video Input
        self.create_label(self.left_panel, "Video Karaoke gốc (.avi):")
        self.video_path_var = ctk.StringVar()
        self.video_entry = self.create_file_entry(self.left_panel, self.video_path_var, self.browse_video)
        
        # Background Image Input
        self.create_label(self.left_panel, "Ảnh nền mới (.png, .jpg):")
        self.bg_path_var = ctk.StringVar()
        self.bg_entry = self.create_file_entry(self.left_panel, self.bg_path_var, self.browse_bg)
        
        # Audio Input
        self.create_label(self.left_panel, "Nhạc nền (.mp3, .wav):")
        self.audio_path_var = ctk.StringVar()
        self.audio_entry = self.create_file_entry(self.left_panel, self.audio_path_var, self.browse_audio)
        
        # Output Directory & Filename
        self.create_label(self.left_panel, "Thư mục lưu Video:")
        self.output_dir_var = ctk.StringVar()
        self.output_dir_entry = self.create_file_entry(self.left_panel, self.output_dir_var, self.browse_output_dir)
        
        self.create_label(self.left_panel, "Tên file xuất (.mp4):")
        self.output_filename_var = ctk.StringVar(value="CLDK_HoanChinh.mp4")
        self.output_filename_entry = ctk.CTkEntry(self.left_panel, textvariable=self.output_filename_var, font=("Segoe UI", 11))
        self.output_filename_entry.grid(row=self.left_panel.grid_size()[1], column=0, padx=10, pady=(0, 5), sticky="ew")
        
        # Button Load Info
        self.btn_load = ctk.CTkButton(
            self.left_panel, 
            text="Tải / Đồng bộ thông tin Video", 
            command=self.load_video_info,
            fg_color="#1f538d",
            hover_color="#14375e"
        )
        self.btn_load.grid(row=self.left_panel.grid_size()[1], column=0, padx=10, pady=15, sticky="ew")
        
        # --- SECTION 2: BLENDING SETTINGS ---
        self.create_section_header(self.left_panel, "2. Cấu hình Tách & Trộn nền")
        
        # Blend Mode Selection
        self.create_label(self.left_panel, "Chế độ tách nền (Blend Mode):")
        self.blend_mode_var = ctk.StringVar(value="Native Alpha (Khuyên dùng cho KAXC)")
        self.blend_mode_menu = ctk.CTkOptionMenu(
            self.left_panel,
            values=["Native Alpha (Khuyên dùng cho KAXC)", "Luma Key (Xóa nền đen thủ công)"],
            variable=self.blend_mode_var,
            command=self.toggle_luma_sliders
        )
        self.blend_mode_menu.grid(row=self.left_panel.grid_size()[1], column=0, padx=10, pady=5, sticky="ew")
        
        # Luma Key Threshold (disabled by default)
        self.lbl_luma_threshold = self.create_label(self.left_panel, "Ngưỡng xóa đen (Threshold): 20")
        self.luma_threshold_var = ctk.IntVar(value=20)
        self.slider_luma_threshold = ctk.CTkSlider(
            self.left_panel, 
            from_=0, 
            to=255, 
            variable=self.luma_threshold_var, 
            command=lambda v: self.on_setting_changed(f"Threshold: {int(v)}", self.lbl_luma_threshold, "Ngưỡng xóa đen (Threshold)")
        )
        self.slider_luma_threshold.grid(row=self.left_panel.grid_size()[1], column=0, padx=10, pady=5, sticky="ew")
        
        # Luma Key Feather (disabled by default)
        self.lbl_luma_feather = self.create_label(self.left_panel, "Làm mượt viền (Feather): 10")
        self.luma_feather_var = ctk.IntVar(value=10)
        self.slider_luma_feather = ctk.CTkSlider(
            self.left_panel, 
            from_=0, 
            to=100, 
            variable=self.luma_feather_var, 
            command=lambda v: self.on_setting_changed(f"Feather: {int(v)}", self.lbl_luma_feather, "Làm mượt viền (Feather)")
        )
        self.slider_luma_feather.grid(row=self.left_panel.grid_size()[1], column=0, padx=10, pady=5, sticky="ew")
        
        # Opacity Slider
        self.lbl_opacity = self.create_label(self.left_panel, "Độ mờ chữ (Text Opacity): 1.00")
        self.opacity_var = ctk.DoubleVar(value=1.0)
        self.slider_opacity = ctk.CTkSlider(
            self.left_panel, 
            from_=0.0, 
            to=1.0, 
            variable=self.opacity_var, 
            command=lambda v: self.on_setting_changed(f"Opacity: {v:.2f}", self.lbl_opacity, "Độ mờ chữ (Text Opacity)")
        )
        self.slider_opacity.grid(row=self.left_panel.grid_size()[1], column=0, padx=10, pady=5, sticky="ew")
        
        # --- SECTION 3: KHUNG HÌNH & TỶ LỆ ---
        self.create_section_header(self.left_panel, "3. Khung hình & Tỷ lệ")
        
        # Resolution Menu
        self.create_label(self.left_panel, "Khung hình xuất (Resolution):")
        self.resolution_var = ctk.StringVar(value="1920x1080 (Full HD)")
        self.resolution_menu = ctk.CTkOptionMenu(
            self.left_panel,
            values=["1920x1080 (Full HD)", "1304x720 (Video gốc)", "1280x720 (HD)"],
            variable=self.resolution_var,
            command=self.on_resolution_changed
        )
        self.resolution_menu.grid(row=self.left_panel.grid_size()[1], column=0, padx=10, pady=5, sticky="ew")
        
        # Background Scaling
        self.create_label(self.left_panel, "Co giãn Ảnh nền (BG Scale):")
        self.scale_mode_var = ctk.StringVar(value="Crop to Fill (Cắt ảnh vừa khung)")
        self.scale_mode_menu = ctk.CTkOptionMenu(
            self.left_panel,
            values=["Crop to Fill (Cắt ảnh vừa khung)", "Stretch to Fit (Kéo giãn ảnh)"],
            variable=self.scale_mode_var,
            command=lambda v: [self.resize_bg_to_video(), self.update_preview()]
        )
        self.scale_mode_menu.grid(row=self.left_panel.grid_size()[1], column=0, padx=10, pady=5, sticky="ew")
        
        # Video Scale Slider
        self.lbl_video_scale = self.create_label(self.left_panel, "Tỷ lệ kích thước chữ (Video Scale): 1.00x")
        self.video_scale_var = ctk.DoubleVar(value=1.0)
        
        slider_frame = ctk.CTkFrame(self.left_panel, fg_color="transparent")
        slider_frame.grid(row=self.left_panel.grid_size()[1], column=0, padx=10, pady=5, sticky="ew")
        slider_frame.grid_columnconfigure(0, weight=1)
        slider_frame.grid_columnconfigure(1, weight=0)
        
        self.slider_video_scale = ctk.CTkSlider(
            slider_frame,
            from_=0.2,
            to=2.0,
            variable=self.video_scale_var,
            command=self.on_video_scale_changed
        )
        self.slider_video_scale.grid(row=0, column=0, sticky="ew", padx=(0, 5))
        
        self.btn_fit_video = ctk.CTkButton(slider_frame, text="Căn vừa", width=60, command=self.auto_fit_video)
        self.btn_fit_video.grid(row=0, column=1, sticky="e")
        
        # Video Encoder Selector
        default_encoder = self.detect_gpu_encoder()
        self.create_label(self.left_panel, "Bộ xử lý xuất (Video Encoder):")
        self.encoder_var = ctk.StringVar(value=default_encoder)
        self.encoder_menu = ctk.CTkOptionMenu(
            self.left_panel,
            values=[
                "CPU (libx264 - Chuẩn, Đẹp)", 
                "NVIDIA GPU (h264_nvenc - Nhanh nhất)", 
                "AMD GPU (h264_amf - Nhanh)", 
                "Intel GPU (h264_qsv - Nhanh)", 
                "Auto GPU (h264_mf - Tự động)"
            ],
            variable=self.encoder_var
        )
        self.encoder_menu.grid(row=self.left_panel.grid_size()[1], column=0, padx=10, pady=5, sticky="ew")
        
        # Video Compression Codec Selector (H.264 vs H.265)
        self.create_label(self.left_panel, "Chuẩn nén / Định dạng (Video Codec):")
        self.codec_var = ctk.StringVar(value="H.264 (Tương thích cao)")
        self.codec_menu = ctk.CTkOptionMenu(
            self.left_panel,
            values=[
                "H.264 (Tương thích cao)",
                "H.265/HEVC (Nén nhẹ nhất - Giữ chất lượng)"
            ],
            variable=self.codec_var
        )
        self.codec_menu.grid(row=self.left_panel.grid_size()[1], column=0, padx=10, pady=5, sticky="ew")
        
        # Initialize slider states
        self.toggle_luma_sliders(self.blend_mode_var.get())
        
        # ==========================================
        # RIGHT PANEL - PREVIEW & EXPORT PANEL
        # ==========================================
        self.right_panel = ctk.CTkFrame(self)
        self.right_panel.grid(row=0, column=1, padx=15, pady=15, sticky="nsew")
        self.right_panel.grid_columnconfigure(0, weight=1)
        self.right_panel.grid_rowconfigure(0, weight=1) # Video Preview space
        
        # Preview screen container
        self.preview_canvas_frame = ctk.CTkFrame(self.right_panel, fg_color="black")
        self.preview_canvas_frame.grid(row=0, column=0, padx=15, pady=15, sticky="nsew")
        
        # Preview label containing the rendered frames
        self.preview_label = ctk.CTkLabel(self.preview_canvas_frame, text="Nhấn 'Tải Video' ở bảng điều khiển để xem trước", text_color="gray")
        self.preview_label.pack(expand=True, fill="both")
        
        # Scrub Slider & Timeline controls
        self.timeline_frame = ctk.CTkFrame(self.right_panel, fg_color="transparent")
        self.timeline_frame.grid(row=1, column=0, padx=15, pady=5, sticky="ew")
        self.timeline_frame.grid_columnconfigure(0, weight=0) # play btn
        self.timeline_frame.grid_columnconfigure(1, weight=1) # slider
        self.timeline_frame.grid_columnconfigure(2, weight=0) # time text
        
        # Play/Pause Button
        self.btn_play = ctk.CTkButton(self.timeline_frame, text="▶ Play", width=70, command=self.toggle_play)
        self.btn_play.grid(row=0, column=0, padx=(0, 10), pady=5)
        
        # Scrub timeline slider
        self.scrub_slider = ctk.CTkSlider(self.timeline_frame, from_=0, to=100, command=self.on_scrub)
        self.scrub_slider.set(0)
        self.scrub_slider.grid(row=0, column=1, pady=5, sticky="ew")
        
        # Time display
        self.lbl_time = ctk.CTkLabel(self.timeline_frame, text="00:00 / 00:00", font=("Consolas", 12))
        self.lbl_time.grid(row=0, column=2, padx=(10, 0), pady=5)
        
        # --- EXPORT PANEL ---
        self.export_frame = ctk.CTkFrame(self.right_panel)
        self.export_frame.grid(row=2, column=0, padx=15, pady=15, sticky="ew")
        self.export_frame.grid_columnconfigure(0, weight=1)
        
        # Progress Bar & Text
        self.export_status_var = ctk.StringVar(value="Sẵn sàng xuất video...")
        self.lbl_export_status = ctk.CTkLabel(self.export_frame, textvariable=self.export_status_var, font=("Segoe UI", 12, "bold"))
        self.lbl_export_status.grid(row=0, column=0, padx=15, pady=(10, 2), sticky="w")
        
        self.progress_bar = ctk.CTkProgressBar(self.export_frame)
        self.progress_bar.set(0.0)
        self.progress_bar.grid(row=1, column=0, padx=15, pady=5, sticky="ew")
        
        # Action Buttons frame
        self.actions_frame = ctk.CTkFrame(self.export_frame, fg_color="transparent")
        self.actions_frame.grid(row=2, column=0, padx=15, pady=10, sticky="ew")
        self.actions_frame.grid_columnconfigure(0, weight=1)
        self.actions_frame.grid_columnconfigure(1, weight=1)
        
        # Export Button
        self.btn_export = ctk.CTkButton(
            self.actions_frame, 
            text="BẮT ĐẦU XUẤT VIDEO COMPLET", 
            fg_color="#2b712c", 
            hover_color="#1e4e1e",
            font=("Segoe UI", 13, "bold"),
            command=self.start_export
        )
        self.btn_export.grid(row=0, column=0, padx=(0, 5), pady=5, sticky="ew")
        
        # Cancel Button (hidden/disabled by default)
        self.btn_cancel = ctk.CTkButton(
            self.actions_frame, 
            text="Hủy Xuất", 
            fg_color="#c0392b", 
            hover_color="#962d22",
            state="disabled",
            command=self.cancel_export
        )
        self.btn_cancel.grid(row=0, column=1, padx=(5, 0), pady=5, sticky="ew")

    # Helper UI creators
    def create_section_header(self, parent, text):
        lbl = ctk.CTkLabel(parent, text=text, font=("Segoe UI", 14, "bold"), text_color="#3b8ed0")
        lbl.grid(row=parent.grid_size()[1], column=0, padx=10, pady=(15, 5), sticky="w")
        
    def create_label(self, parent, text):
        lbl = ctk.CTkLabel(parent, text=text, font=("Segoe UI", 12))
        lbl.grid(row=parent.grid_size()[1], column=0, padx=10, pady=(5, 2), sticky="w")
        return lbl
        
    def create_file_entry(self, parent, string_var, browse_cmd):
        frame = ctk.CTkFrame(parent, fg_color="transparent")
        frame.grid(row=parent.grid_size()[1], column=0, padx=10, pady=(0, 5), sticky="ew")
        frame.grid_columnconfigure(0, weight=1)
        frame.grid_columnconfigure(1, weight=0)
        
        entry = ctk.CTkEntry(frame, textvariable=string_var, font=("Segoe UI", 11))
        entry.grid(row=0, column=0, sticky="ew", padx=(0, 5))
        
        btn = ctk.CTkButton(frame, text="Chọn...", width=60, command=browse_cmd)
        btn.grid(row=0, column=1, sticky="e")
        return entry

    # Toggle sliders depending on blend mode
    def toggle_luma_sliders(self, blend_mode):
        if "Luma Key" in blend_mode:
            self.slider_luma_threshold.configure(state="normal")
            self.slider_luma_feather.configure(state="normal")
            self.lbl_luma_threshold.configure(text_color="white")
            self.lbl_luma_feather.configure(text_color="white")
        else:
            self.slider_luma_threshold.configure(state="disabled")
            self.slider_luma_feather.configure(state="disabled")
            self.lbl_luma_threshold.configure(text_color="gray")
            self.lbl_luma_feather.configure(text_color="gray")
        self.update_preview()

    def on_setting_changed(self, val_text, label_obj, base_text):
        label_obj.configure(text=f"{base_text}: {val_text.split(': ')[1]}")
        self.update_preview()

    # Auto-load defaults if files are present in 'New folder (203)'
    def auto_load_defaults(self):
        base_dir = "C:/Users/Namisme/Downloads/New folder (203)"
        
        default_video = os.path.join(base_dir, "CLDKGOC.avi")
        default_bg = os.path.join(base_dir, "cuoi_luon_duoc_khong_karaoke_remix.png")
        default_audio = os.path.join(base_dir, "CLDKBEAT.mp3")
        if not os.path.exists(default_audio):
            default_audio = os.path.join(base_dir, "CLDKGOC.mp3")
            
        # Convert path delimiters for Windows compatibility and set inputs
        if os.path.exists(default_video):
            self.video_path_var.set(os.path.abspath(default_video).replace('\\', '/'))
        if os.path.exists(default_bg):
            self.bg_path_var.set(os.path.abspath(default_bg).replace('\\', '/'))
        if os.path.exists(default_audio):
            self.audio_path_var.set(os.path.abspath(default_audio).replace('\\', '/'))
            
        if os.path.isdir(base_dir):
            self.output_dir_var.set(base_dir.replace('\\', '/'))
            self.output_filename_var.set("CLDK_HoanChinh.mp4")
        else:
            videos_dir = os.path.join(os.path.expanduser("~"), "Videos")
            default_out = videos_dir if os.path.isdir(videos_dir) else os.path.expanduser("~")
            self.output_dir_var.set(default_out.replace('\\', '/'))
            self.output_filename_var.set("Karaoke_HoanChinh.mp4")
        
        # If files were auto-filled, immediately try to load video properties
        if os.path.exists(default_video) and os.path.exists(default_bg):
            self.after(500, self.load_video_info)

    # File Browsers
    def browse_video(self):
        path = filedialog.askopenfilename(filetypes=[("AVI Video", "*.avi"), ("All Files", "*.*")])
        if path:
            self.video_path_var.set(path.replace('\\', '/'))
            # Auto update output directory and default filename
            dir_name = os.path.dirname(path)
            base_name = os.path.splitext(os.path.basename(path))[0]
            self.output_dir_var.set(dir_name.replace('\\', '/'))
            self.output_filename_var.set(f"{base_name}_hoanchinh.mp4")
            self.load_video_info()

    def browse_bg(self):
        path = filedialog.askopenfilename(filetypes=[("Image files", "*.png;*.jpg;*.jpeg"), ("All Files", "*.*")])
        if path:
            self.bg_path_var.set(path.replace('\\', '/'))
            self.load_bg_image()
            self.update_preview()

    def browse_audio(self):
        path = filedialog.askopenfilename(filetypes=[("Audio files", "*.mp3;*.wav"), ("All Files", "*.*")])
        if path:
            self.audio_path_var.set(path.replace('\\', '/'))
            # If video is already loaded, open audio in MCI immediately
            if self.video_reader:
                self.mci_send("close my_audio")
                mci_path = os.path.abspath(path).replace('/', '\\')
                res = self.mci_send(f'open "{mci_path}" type mpegvideo alias my_audio')
                if res != 0:
                    print(f"MCI open audio failed: {res}")

    def browse_output_dir(self):
        path = filedialog.askdirectory()
        if path:
            self.output_dir_var.set(path.replace('\\', '/'))

    # Load Background Image
    def load_bg_image(self):
        bg_path = self.bg_path_var.get()
        if not bg_path or not os.path.exists(bg_path):
            self.bg_image_raw = None
            self.bg_image_resized = None
            return False
        try:
            self.bg_image_raw = Image.open(bg_path)
            self.current_bg_path = bg_path
            # Trigger background resize if video is open
            if self.video_reader:
                self.resize_bg_to_video()
            return True
        except Exception as e:
            messagebox.showerror("Lỗi", f"Không thể tải ảnh nền:\n{str(e)}")
            self.bg_image_raw = None
            self.bg_image_resized = None
            return False

    def mci_send(self, cmd):
        try:
            return ctypes.windll.winmm.mciSendStringW(cmd, None, 0, 0)
        except Exception as e:
            print(f"MCI Error sending command '{cmd}': {e}")
            return -1

    def mci_status(self, cmd):
        try:
            buf = ctypes.create_unicode_buffer(100)
            res = ctypes.windll.winmm.mciSendStringW(cmd, buf, 100, 0)
            if res == 0:
                return buf.value.strip()
        except Exception as e:
            print(f"MCI Error status command '{cmd}': {e}")
        return ""

    # Load Video details
    def load_video_info(self):
        video_path = self.video_path_var.get()
        if not video_path:
            messagebox.showwarning("Cảnh báo", "Vui lòng chọn video trước.")
            return
            
        if not os.path.exists(video_path):
            messagebox.showerror("Lỗi", f"Tệp tin video không tồn tại:\n{video_path}")
            return
            
        self.stop_playback()
        
        # Close old audio in MCI if open
        self.mci_send("close my_audio")
        
        try:
            # Close old reader
            if self.video_reader:
                self.video_reader.close()
                self.video_reader = None
                
            self.video_reader = KaxVideoReader(video_path)
            self.current_video_path = video_path
            
            # Update Timeline Slider limits
            self.scrub_slider.configure(from_=0, to=self.video_reader.length - 1)
            self.current_frame_idx = 0
            self.scrub_slider.set(0)
            
            # Load Background if not loaded
            if not self.bg_image_raw or self.current_bg_path != self.bg_path_var.get():
                self.load_bg_image()
            else:
                self.resize_bg_to_video()
                
            # Load Audio into MCI
            audio_path = self.audio_path_var.get()
            if audio_path and os.path.exists(audio_path):
                mci_path = os.path.abspath(audio_path).replace('/', '\\')
                res = self.mci_send(f'open "{mci_path}" type mpegvideo alias my_audio')
                if res != 0:
                    print(f"MCI open audio failed with code {res}")
                
            self.update_time_display()
            self.update_preview()
            
            # Notify user
            dur_sec = self.video_reader.length / self.video_reader.fps
            min_part = int(dur_sec // 60)
            sec_part = int(dur_sec % 60)
            status_msg = f"Đã tải Video: {self.video_reader.width}x{self.video_reader.height} @ {self.video_reader.fps:.2f} FPS. Thời lượng: {min_part:02d}:{sec_part:02d} ({self.video_reader.length} frames)"
            self.export_status_var.set(status_msg)
            
        except Exception as e:
            messagebox.showerror("Lỗi nạp Video", f"Không thể giải mã video này bằng codec hệ thống.\n{str(e)}")
            if self.video_reader:
                self.video_reader.close()
                self.video_reader = None

    def get_canvas_size(self):
        res_str = self.resolution_var.get()
        if "1920x1080" in res_str:
            return 1920, 1080
        elif "1280x720" in res_str:
            return 1280, 720
        else: # Original video size or default
            if self.video_reader:
                return self.video_reader.width, self.video_reader.height
            return 1304, 720

    def on_resolution_changed(self, val):
        self.resize_bg_to_video()
        self.update_preview()

    def on_video_scale_changed(self, val):
        self.lbl_video_scale.configure(text=f"Tỷ lệ kích thước chữ (Video Scale): {float(val):.2f}x")
        self.update_preview()

    def auto_fit_video(self):
        if not self.video_reader:
            return
        canvas_w, canvas_h = self.get_canvas_size()
        v_w, v_h = self.video_reader.width, self.video_reader.height
        fit_scale = min(canvas_w / v_w, canvas_h / v_h)
        # Round to 2 decimals for cleaner display
        fit_scale = round(fit_scale, 2)
        self.video_scale_var.set(fit_scale)
        self.on_video_scale_changed(fit_scale)

    def resize_bg_to_video(self):
        if not self.bg_image_raw:
            self.bg_image_resized = None
            return
            
        canvas_w, canvas_h = self.get_canvas_size()
        target_size = (canvas_w, canvas_h)
        scale_mode = self.scale_mode_var.get()
        
        try:
            if "Stretch" in scale_mode:
                self.bg_image_resized = self.bg_image_raw.resize(target_size, Image.Resampling.LANCZOS)
            else: # Crop to Fill (Cover)
                bg_w, bg_h = self.bg_image_raw.size
                tg_w, tg_h = target_size
                
                bg_aspect = bg_w / bg_h
                tg_aspect = tg_w / tg_h
                
                if bg_aspect > tg_aspect:
                    new_h = tg_h
                    new_w = int(bg_w * (tg_h / bg_h))
                else:
                    new_w = tg_w
                    new_h = int(bg_h * (tg_w / bg_w))
                    
                bg_scaled = self.bg_image_raw.resize((new_w, new_h), Image.Resampling.LANCZOS)
                
                left = (new_w - tg_w) // 2
                top = (new_h - tg_h) // 2
                right = left + tg_w
                bottom = top + tg_h
                
                self.bg_image_resized = bg_scaled.crop((left, top, right, bottom))
                
            if self.bg_image_resized:
                self.bg_rgba_cached = self.bg_image_resized.convert("RGBA")
        except Exception as e:
            print(f"Error resizing background: {e}")
            self.bg_image_resized = None
            self.bg_rgba_cached = None

    # Frame Blending Core Logic
    def blend_frame(self, v_frame_pil):
        canvas_w, canvas_h = self.get_canvas_size()
        if not self.bg_image_resized or not self.bg_rgba_cached:
            return v_frame_pil.convert("RGB").resize((canvas_w, canvas_h), Image.Resampling.BILINEAR)
            
        blend_mode = self.blend_mode_var.get()
        opacity = self.opacity_var.get()
        video_scale = self.video_scale_var.get()
        
        # 1. Prepare key transparent frame
        if "Native Alpha" in blend_mode and v_frame_pil.mode == "RGBA":
            v_rgba = v_frame_pil
            if opacity < 1.0:
                r, g, b, a = v_rgba.split()
                a = a.point(lambda p: int(p * opacity))
                v_rgba = Image.merge("RGBA", (r, g, b, a))
        else:
            v_rgb = v_frame_pil.convert("RGB")
            threshold = self.luma_threshold_var.get()
            feather = self.luma_feather_var.get()
            
            v_np = np.array(v_rgb)
            y = 0.299 * v_np[..., 0] + 0.587 * v_np[..., 1] + 0.114 * v_np[..., 2]
            
            a_np = np.zeros_like(y, dtype=np.float32)
            if feather > 0:
                mask = (y - threshold) / feather
                np.clip(mask, 0.0, 1.0, out=a_np)
                a_np = (a_np * 255.0).astype(np.uint8)
            else:
                a_np[y > threshold] = 255
                a_np = a_np.astype(np.uint8)
                
            if opacity < 1.0:
                a_np = (a_np * opacity).astype(np.uint8)
                
            alpha_img = Image.fromarray(a_np, mode="L")
            r, g, b = v_rgb.split()
            v_rgba = Image.merge("RGBA", (r, g, b, alpha_img))
            
        # 2. Resize transparent frame according to video scale factor
        v_w, v_h = v_rgba.size
        new_w = int(v_w * video_scale)
        new_h = int(v_h * video_scale)
        if new_w < 10: new_w = 10
        if new_h < 10: new_h = 10
        
        v_scaled_rgba = v_rgba.resize((new_w, new_h), Image.Resampling.BILINEAR)
        
        # 3. Center the overlay on the canvas and paste directly using itself as alpha mask
        x = (canvas_w - new_w) // 2
        y = (canvas_h - new_h) // 2
        
        canvas = self.bg_rgba_cached.copy()
        canvas.paste(v_scaled_rgba, (x, y), v_scaled_rgba)
        return canvas.convert("RGB")

    # Render and update preview pane
    def update_preview(self):
        if not self.video_reader:
            return
            
        try:
            # Retrieve current raw frame
            v_frame = self.video_reader.get_frame(self.current_frame_idx)
            if v_frame is None:
                return
                
            # Blend frame with background image
            blended_img = self.blend_frame(v_frame)
            
            # Determine preview display size (scale down to fit the widget area)
            canvas_w = self.preview_canvas_frame.winfo_width()
            canvas_h = self.preview_canvas_frame.winfo_height()
            
            # Default fallback size if canvas isn't fully drawn yet
            if canvas_w < 50 or canvas_h < 50:
                canvas_w = 640
                canvas_h = 360
                
            # Calculate aspect ratio scaling
            v_w, v_h = blended_img.size
            v_aspect = v_w / v_h
            canvas_aspect = canvas_w / canvas_h
            
            if v_aspect > canvas_aspect:
                disp_w = canvas_w
                disp_h = int(canvas_w / v_aspect)
            else:
                disp_h = canvas_h
                disp_w = int(canvas_h * v_aspect)
                
            # Resize image for preview display
            preview_img = blended_img.resize((disp_w, disp_h), Image.Resampling.BILINEAR)
            
            # Convert to PhotoImage for Tkinter
            self.tk_image = ImageTk.PhotoImage(preview_img)
            self.preview_label.configure(image=self.tk_image, text="")
            
        except Exception as e:
            print(f"Error rendering preview frame: {e}")

    # Timeline controls
    def update_time_display(self):
        if not self.video_reader:
            self.lbl_time.configure(text="00:00 / 00:00")
            return
            
        fps = self.video_reader.fps
        cur_sec = self.current_frame_idx / fps
        tot_sec = self.video_reader.length / fps
        
        cur_min = int(cur_sec // 60)
        cur_sec_part = int(cur_sec % 60)
        
        tot_min = int(tot_sec // 60)
        tot_sec_part = int(tot_sec % 60)
        
        self.lbl_time.configure(text=f"{cur_min:02d}:{cur_sec_part:02d} / {tot_min:02d}:{tot_sec_part:02d}")

    def on_scrub(self, val):
        if self.exporting:
            return
        idx = int(float(val))
        if self.video_reader and idx != self.current_frame_idx:
            self.current_frame_idx = idx
            self.update_time_display()
            self.update_preview()
            
            # Keep audio seeked to same position
            ms = int((self.current_frame_idx / self.video_reader.fps) * 1000)
            if self.is_playing:
                self.mci_send(f"seek my_audio to {ms}")
                self.mci_send("play my_audio")
            else:
                self.mci_send(f"seek my_audio to {ms}")

    # Playback loop
    def toggle_play(self):
        if not self.video_reader or self.exporting:
            return
            
        if self.is_playing:
            self.stop_playback()
        else:
            self.start_playback()

    def start_playback(self):
        self.is_playing = True
        self.btn_play.configure(text="⏸ Pause")
        
        # Seek and play audio from current millisecond
        if self.video_reader:
            ms = int((self.current_frame_idx / self.video_reader.fps) * 1000)
            self.mci_send(f"seek my_audio to {ms}")
            self.mci_send("play my_audio")
            
        self.playback_loop()

    def stop_playback(self):
        self.is_playing = False
        self.btn_play.configure(text="▶ Play")
        # Pause audio
        self.mci_send("pause my_audio")

    def playback_loop(self):
        if not self.is_playing or not self.video_reader:
            return
            
        # Synchronize video frame to MCI audio position
        audio_pos = self.mci_status("status my_audio position")
        if audio_pos.isdigit():
            audio_ms = int(audio_pos)
            new_idx = int((audio_ms / 1000.0) * self.video_reader.fps)
            if new_idx >= self.video_reader.length:
                # End of video
                self.stop_playback()
                self.current_frame_idx = 0
                self.scrub_slider.set(0)
                self.mci_send("seek my_audio to start")
                self.update_time_display()
                self.update_preview()
                return
            else:
                self.current_frame_idx = new_idx
        else:
            # Fallback to standard frame increment if no audio loaded
            self.current_frame_idx += 1
            if self.current_frame_idx >= self.video_reader.length:
                self.current_frame_idx = 0
                self.stop_playback()
                self.scrub_slider.set(0)
                self.update_time_display()
                self.update_preview()
                return
            
        self.scrub_slider.set(self.current_frame_idx)
        self.update_time_display()
        self.update_preview()
        
        # Run loop at very short intervals (15ms) for fluid active AV synchronization
        self.after(15, self.playback_loop)

    # ==========================================
    # EXPORT LOGIC
    # ==========================================
    def cancel_export(self):
        if self.exporting:
            self.cancel_export_flag = True
            self.export_status_var.set("Đang yêu cầu hủy xuất video...")
            self.btn_cancel.configure(state="disabled")

    def start_export(self):
        if self.exporting:
            return
            
        if not self.video_reader:
            messagebox.showwarning("Cảnh báo", "Vui lòng tải thông tin video trước.")
            return
            
        if not self.bg_image_resized:
            messagebox.showwarning("Cảnh báo", "Vui lòng chọn ảnh nền hợp lệ.")
            return
            
        out_dir = self.output_dir_var.get()
        out_filename = self.output_filename_var.get()
        if not out_dir:
            messagebox.showwarning("Cảnh báo", "Vui lòng chọn thư mục lưu video.")
            return
        if not out_filename:
            messagebox.showwarning("Cảnh báo", "Vui lòng nhập tên file xuất (.mp4).")
            return
            
        if not out_filename.endswith(".mp4"):
            out_filename += ".mp4"
            self.output_filename_var.set(out_filename)
            
        output_path = os.path.join(out_dir, out_filename).replace('\\', '/')
        
        # Ensure directories exist
        if not os.path.exists(out_dir):
            try:
                os.makedirs(out_dir, exist_ok=True)
            except Exception as e:
                messagebox.showerror("Lỗi", f"Không thể tạo thư mục lưu video:\n{str(e)}")
                return
                
        # Stop preview play
        self.stop_playback()
        
        # Prepare UI for export
        self.exporting = True
        self.cancel_export_flag = False
        self.btn_export.configure(state="disabled", text="ĐANG XUẤT VIDEO...")
        self.btn_cancel.configure(state="normal")
        self.btn_play.configure(state="disabled")
        self.scrub_slider.configure(state="disabled")
        
        self.progress_bar.set(0.0)
        self.export_status_var.set("Đang chuẩn bị bộ mã hóa ffmpeg...")
        
        # Start export thread
        export_thread = threading.Thread(target=self.run_export_thread)
        export_thread.daemon = True
        export_thread.start()

    def run_export_thread(self):
        """
        Export pipeline v3.0 (delegates to export_engine.export_video_fast):
        - Multi-process parallel KAXC decoding over SharedMemory ring buffer
        - Instant skipping for empty-alpha & consecutive duplicate frames
        - CUDA GPU batched premultiplied grid_sample + ROI BT.601 NV12/I420 conversion
          (with multi-core CPU OpenCV/NumPy ROI fallback)
        - Zero-assembly slice streaming to FFmpeg + thread-safe throttled UI updates
        """
        video_path = self.video_path_var.get()
        audio_path = self.audio_path_var.get()

        out_dir = self.output_dir_var.get()
        out_filename = self.output_filename_var.get()
        if not out_filename.endswith(".mp4"):
            out_filename += ".mp4"
        output_path = os.path.join(out_dir, out_filename).replace('\\', '/')

        selected_encoder = self.encoder_var.get()
        selected_codec = self.codec_var.get()
        use_hevc = "H.265" in selected_codec

        # Snapshot UI blend settings once before entering worker pipeline
        blend_mode = self.blend_mode_var.get()
        use_native_alpha = "Native Alpha" in blend_mode
        opacity = float(self.opacity_var.get())
        video_scale = float(self.video_scale_var.get())
        luma_threshold = int(self.luma_threshold_var.get())
        luma_feather = int(self.luma_feather_var.get())
        canvas_w, canvas_h = self.get_canvas_size()

        bg_rgb_np = np.array(self.bg_image_resized.convert("RGB"))

        if "NVIDIA" in selected_encoder:
            encoders_to_try = ['hevc_nvenc' if use_hevc else 'h264_nvenc', 'libx265' if use_hevc else 'libx264']
        elif "AMD" in selected_encoder:
            encoders_to_try = ['hevc_amf' if use_hevc else 'h264_amf', 'libx265' if use_hevc else 'libx264']
        elif "Intel" in selected_encoder:
            encoders_to_try = ['hevc_qsv' if use_hevc else 'h264_qsv', 'libx265' if use_hevc else 'libx264']
        elif "Auto GPU" in selected_encoder:
            encoders_to_try = ['hevc_mf' if use_hevc else 'h264_mf', 'libx265' if use_hevc else 'libx264']
        else:
            encoders_to_try = ['libx265' if use_hevc else 'libx264']

        for encoder_idx, codec_name in enumerate(encoders_to_try):
            if self.cancel_export_flag:
                break

            start_time = time.time()

            def _on_progress(frames_done, total_frames, elapsed, skipped):
                self._update_export_progress(frames_done, total_frames, elapsed, skipped, codec_name)

            try:
                total_frames, skipped_frames, avg_fps, mode_lbl = export_video_fast(
                    video_path=video_path,
                    audio_path=audio_path,
                    bg_rgb_np=bg_rgb_np,
                    output_path=output_path,
                    codec_name=codec_name,
                    canvas_w=canvas_w,
                    canvas_h=canvas_h,
                    use_native_alpha=use_native_alpha,
                    luma_threshold=luma_threshold,
                    luma_feather=luma_feather,
                    opacity=opacity,
                    video_scale=video_scale,
                    cancel_check=lambda: self.cancel_export_flag,
                    progress_cb=_on_progress,
                )

                if self.cancel_export_flag:
                    if os.path.exists(output_path):
                        try:
                            os.remove(output_path)
                        except OSError:
                            pass
                    self.after(0, lambda: self.export_status_var.set("Đã hủy xuất video thành công."))
                    self.after(0, lambda: messagebox.showinfo("Đã Hủy", "Quá trình xuất video đã được hủy bỏ."))
                    break

                total_elapsed = time.time() - start_time
                min_elapsed = int(total_elapsed // 60)
                sec_elapsed = int(total_elapsed % 60)
                success_msg = (
                    f"⚡ Xuất Video hoàn chỉnh thành công! ({mode_lbl})\n"
                    f"Đường dẫn: {output_path}\n"
                    f"Thời gian xuất: {min_elapsed:02d}:{sec_elapsed:02d}\n"
                    f"Tốc độ trung bình: {avg_fps:.0f} fps\n"
                    f"Frame tối ưu (trống/trùng): {skipped_frames}/{total_frames}"
                )
                self.after(0, lambda: self.export_status_var.set("⚡ Hoàn thành xuất video!"))
                self.after(0, lambda msg=success_msg: messagebox.showinfo("Thành công", msg))
                break

            except (BrokenPipeError, OSError, RuntimeError) as e:
                if codec_name not in ('libx264', 'libx265') and (encoder_idx < len(encoders_to_try) - 1):
                    print(f"Encoder '{codec_name}' failed: {e}. Falling back to CPU.")
                    self.after(0, lambda: self.export_status_var.set("Lỗi GPU Encoder. Đang tự động chuyển sang CPU..."))
                    time.sleep(1.0)
                else:
                    err_str = str(e)
                    self.after(0, lambda: self.export_status_var.set("Lỗi trong quá trình xuất video."))
                    self.after(0, lambda m=err_str: messagebox.showerror("Lỗi xuất Video", f"Đã xảy ra lỗi trong quá trình ghi hình:\n{m}"))
                    break

        self.after(0, self.reset_ui_after_export)

    def _update_export_progress(self, frames_done, total_frames, elapsed, skipped, codec_name):
        """Schedule thread-safe progress bar and status label updates on the Tk main thread."""
        if total_frames <= 0:
            return
        fps_speed = frames_done / elapsed if elapsed > 0 else 0.0
        percent = min(1.0, frames_done / total_frames)
        eta_sec = (total_frames - frames_done) / fps_speed if fps_speed > 0 else 0.0
        eta_min = int(eta_sec // 60)
        eta_sec_part = int(eta_sec % 60)

        encoder_lbl = "GPU" if codec_name not in ('libx264', 'libx265') else "CPU"
        status_text = (
            f"⚡ Xuất ({encoder_lbl}): {frames_done}/{total_frames} ({percent*100:.1f}%) "
            f"- Tốc độ: {fps_speed:.0f} fps "
            f"- Còn ~{eta_min:02d}:{eta_sec_part:02d} "
            f"[Tối ưu {skipped} frame]"
        )
        self.after(0, lambda p=percent, s=status_text: (self.progress_bar.set(p), self.export_status_var.set(s)))


    def reset_ui_after_export(self):
        self.exporting = False
        self.cancel_export_flag = False
        self.btn_export.configure(state="normal", text="BẮT ĐẦU XUẤT VIDEO COMPLET")
        self.btn_cancel.configure(state="disabled")
        self.btn_play.configure(state="normal")
        self.scrub_slider.configure(state="normal")
        self.progress_bar.set(0.0)

    # Window cleanup
    def destroy(self):
        self.stop_playback()
        self.mci_send("close my_audio")
        if self.video_reader:
            self.video_reader.close()
            self.video_reader = None
        super().destroy()

def _run_frozen_self_test():
    """Headless self-test for frozen executable verification (no GUI)."""
    import tempfile
    import glob
    import cv2
    from export_engine import _get_ffmpeg_exe
    ff = _get_ffmpeg_exe()
    assert os.path.exists(ff), f"FFmpeg missing: {ff}"
    tmp_dir = tempfile.gettempdir()
    syn_avi = os.path.join(tmp_dir, "kve_selftest.avi")
    out_mp4 = os.path.join(tmp_dir, "kve_selftest.mp4")
    vw = cv2.VideoWriter(syn_avi, 0, 30.0, (320, 180))
    for i in range(36):
        frm = np.zeros((180, 320, 3), dtype=np.uint8)
        if i >= 6:
            cv2.putText(frm, "TEST", (40, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (50, 220, 255), 2)
        vw.write(frm)
    vw.release()
    bg = np.full((360, 640, 3), 32, dtype=np.uint8)
    tot, skip, fps_avg, mode = export_video_fast(
        syn_avi, "", bg, out_mp4, "libx264", 640, 360,
        True, 20, 10, 1.0, 1.5, lambda: False, lambda d, t, e, s: None
    )
    assert tot == 36 and os.path.getsize(out_mp4) > 500
    for p in (syn_avi, out_mp4):
        try:
            os.remove(p)
        except OSError:
            pass
    print(f"SELFTEST_OK tot={tot} skip={skip} fps={fps_avg:.1f} mode={mode}")


if __name__ == "__main__":
    mp.freeze_support()
    if "--self-test" in sys.argv:
        _run_frozen_self_test()
        sys.exit(0)
    app = VideoEditorApp()
    app.mainloop()
