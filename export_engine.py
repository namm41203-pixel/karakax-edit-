import os
import sys
import time
import ctypes
import queue
import threading
import subprocess
import multiprocessing as mp
from multiprocessing import shared_memory
import numpy as np
import cv2
import imageio_ffmpeg

from kax_reader import KaxVideoReader, BITMAPINFOHEADER

# Frame classification flags stored in block metadata
STATE_EMPTY = 0
STATE_SAME = 1
STATE_ACTIVE = 2

# Win32 AVIStreamFindSample flags
_FIND_NEXT = 0x00000001
_FIND_KEY = 0x00000010


def probe_avi_seekability(video_path):
    """
    Check if the AVI file supports fast O(1) random-access frame decoding
    across worker processes (e.g. KAXC where every frame is seekable).
    Returns (can_parallel, total_frames, width, height, fps, bit_count).
    """
    reader = KaxVideoReader(video_path)
    try:
        total = reader.length
        w, h, fps = reader.width, reader.height, reader.fps
        bits = 32
        if total > 0:
            p0 = reader.avifil32.AVIStreamGetFrame(reader.pg, 0)
            if p0:
                bits = BITMAPINFOHEADER.from_address(p0).biBitCount
        if total < 32:
            return False, total, w, h, fps, bits

        reader.avifil32.AVIStreamFindSample.argtypes = [ctypes.c_void_p, ctypes.c_long, ctypes.c_long]
        reader.avifil32.AVIStreamFindSample.restype = ctypes.c_long

        # Check if first several frames are keyframes
        all_keys = True
        for k in range(5):
            kf = reader.avifil32.AVIStreamFindSample(reader.pstream, k, _FIND_KEY | _FIND_NEXT)
            if kf != k:
                all_keys = False
                break

        if not all_keys:
            return False, total, w, h, fps, bits

        # Verify random jump to midpoint works cleanly and fast
        mid = min(total - 1, max(100, total // 4))
        t0 = time.perf_counter()
        p_dib = reader.avifil32.AVIStreamGetFrame(reader.pg, mid)
        dt = time.perf_counter() - t0
        if not p_dib or dt > 0.5:
            return False, total, w, h, fps, bits
        bits = BITMAPINFOHEADER.from_address(p_dib).biBitCount

        return True, total, w, h, fps, bits
    finally:
        reader.close()


def _extract_frame_info(p_dib, use_native_alpha, luma_threshold):
    """
    Inspect a DIB pointer returned by AVIStreamGetFrame.
    Returns (is_empty, is_bottom_up, bits, ps, pe, arr_view_or_none).
    When is_empty is True, caller can immediately emit STATE_EMPTY without copying pixels.
    """
    if not p_dib:
        return True, False, 0, 0, 0, None

    bih = BITMAPINFOHEADER.from_address(p_dib)
    w = bih.biWidth
    h = abs(bih.biHeight)
    bits = bih.biBitCount
    is_bu = bih.biHeight > 0

    if bits == 32:
        sz = w * 4 * h
        buf = (ctypes.c_ubyte * sz).from_address(p_dib + bih.biSize)
        arr = np.ctypeslib.as_array(buf).reshape(h, w, 4)

        if use_native_alpha:
            mask_src = arr[..., 3]
            if not np.any(mask_src):
                return True, is_bu, bits, 0, 0, None
            rows = np.any(mask_src, axis=1)
        else:
            # Fast conservative check for Luma Key: if max(B, G, R) <= threshold, luma <= threshold too
            max_rgb = np.maximum(np.maximum(arr[..., 0], arr[..., 1]), arr[..., 2])
            if not np.any(max_rgb > luma_threshold):
                return True, is_bu, bits, 0, 0, None
            rows = np.any(max_rgb > luma_threshold, axis=1)

        rs = int(np.argmax(rows))
        re = int(len(rows) - np.argmax(rows[::-1]))
        ps = max(0, rs - 2)
        pe = min(h, re + 2)
        return False, is_bu, bits, ps, pe, arr

    elif bits == 24:
        row_size = ((w * 3 + 3) // 4) * 4
        sz = row_size * h
        buf = (ctypes.c_ubyte * sz).from_address(p_dib + bih.biSize)
        if row_size == w * 3:
            arr = np.ctypeslib.as_array(buf).reshape(h, w, 3)
        else:
            arr = np.ctypeslib.as_array(buf).reshape(h, row_size)[:, :w * 3].reshape(h, w, 3)

        max_rgb = np.maximum(np.maximum(arr[..., 0], arr[..., 1]), arr[..., 2])
        if not np.any(max_rgb > luma_threshold):
            return True, is_bu, bits, 0, 0, None
        rows = np.any(max_rgb > luma_threshold, axis=1)
        rs = int(np.argmax(rows))
        re = int(len(rows) - np.argmax(rows[::-1]))
        ps = max(0, rs - 2)
        pe = min(h, re + 2)
        return False, is_bu, bits, ps, pe, arr

    return True, False, bits, 0, 0, None


def _decode_worker_gpu_shm(
    shm_name, slot_bytes, num_slots, v_w, v_h, vid_path,
    use_native_alpha, luma_threshold, task_q, res_q
):
    """
    Parallel KAXC decode worker for CUDA GPU pipeline.
    Decodes assigned frame blocks, detects empty/duplicate frames,
    flips bottom-up DIBs to top-down in parallel, and copies ONLY the active
    horizontal strip [ps:pe] as 4-channel BGRA into SharedMemory.
    """
    shm = shared_memory.SharedMemory(name=shm_name)
    shm_buf = np.ndarray((num_slots, slot_bytes), dtype=np.uint8, buffer=shm.buf)
    reader = KaxVideoReader(vid_path)
    prev_raw = None
    prev_ps = 0
    prev_pe = 0
    prev_global_idx = -2

    try:
        while True:
            item = task_q.get()
            if item is None:
                break
            block_id, start_idx, count, slot_base = item
            meta = []
            for k in range(count):
                idx = start_idx + k
                p_dib = reader.avifil32.AVIStreamGetFrame(reader.pg, idx)
                is_empty, is_bu, bits, ps, pe, arr = _extract_frame_info(
                    p_dib, use_native_alpha, luma_threshold
                )
                if is_empty:
                    meta.append((STATE_EMPTY, 0, 0, 0))
                    prev_raw = None
                    prev_global_idx = -2
                    continue

                strip_src = arr[ps:pe]
                if is_bu:
                    strip_src = strip_src[::-1]
                    td_s, td_e = v_h - pe, v_h - ps
                else:
                    td_s, td_e = ps, pe

                if (
                    prev_global_idx == idx - 1
                    and prev_raw is not None
                    and td_s == prev_ps
                    and td_e == prev_pe
                    and bits == 32
                    and np.array_equal(strip_src, prev_raw)
                ):
                    meta.append((STATE_SAME, 0, 0, 0))
                    prev_global_idx = idx
                    continue

                strip_h = pe - ps
                strip_bytes = strip_h * v_w * 4
                slot_idx = slot_base + k
                dst = shm_buf[slot_idx, :strip_bytes].reshape(strip_h, v_w, 4)

                if bits == 32:
                    np.copyto(dst, strip_src)
                    prev_raw = dst
                else:
                    # 24-bit BGR: pack into BGRA with alpha=255
                    dst[..., :3] = strip_src
                    dst[..., 3] = 255
                    prev_raw = None

                prev_ps = td_s
                prev_pe = td_e
                prev_global_idx = idx
                meta.append((STATE_ACTIVE, slot_idx, td_s, td_e))

            res_q.put((block_id, start_idx, count, meta))
    finally:
        reader.close()
        shm.close()


def _blend_strip_to_i420(
    strip_src, bits, td_s, td_e, v_w, v_h, bg_bgr,
    canvas_w, canvas_h, new_w, new_h,
    dst_x1, dst_x2, dst_y1, dst_y2, src_x1, src_x2, src_y1, src_y2,
    use_native_alpha, luma_threshold, luma_feather, opacity,
):
    """
    Fast uint8 strip-only premultiplied alpha blend + BT.601 I420 conversion.
    Operates only on active rows [td_s:td_e] to avoid full-frame float32 churn.
    Returns (cy_start, cy_end, yuv_sub) or (0, 0, None) if empty.
    """
    need_resize = (new_w != v_w or new_h != v_h)
    apply_opacity = opacity < 0.999
    opacity_int = max(0, min(256, int(opacity * 256)))

    st_h = td_e - td_s
    pre_u8 = np.empty((st_h, v_w, 4), dtype=np.uint8)

    if bits == 32 and use_native_alpha:
        a_u16 = strip_src[..., 3:4].astype(np.uint16)
        if apply_opacity:
            a_u16 = (a_u16 * opacity_int + 128) >> 8
        fg_u16 = strip_src[..., :3].astype(np.uint16)
        pre_u8[..., :3] = (fg_u16 * a_u16 + 128) >> 8
        pre_u8[..., 3:4] = a_u16
    else:
        bgr = strip_src[..., :3]
        b = bgr[..., 0].astype(np.float32)
        g = bgr[..., 1].astype(np.float32)
        r = bgr[..., 2].astype(np.float32)
        luma = 0.299 * r + 0.587 * g + 0.114 * b
        if luma_feather > 0:
            a_f = np.clip((luma - luma_threshold) / luma_feather, 0.0, 1.0)
        else:
            a_f = (luma > luma_threshold).astype(np.float32)
        if apply_opacity:
            a_f *= float(opacity)
        a_u16 = (a_f * 255.0 + 0.5).astype(np.uint16)[..., None]
        fg_u16 = bgr.astype(np.uint16)
        pre_u8[..., :3] = (fg_u16 * a_u16 + 128) >> 8
        pre_u8[..., 3:4] = a_u16

    if need_resize:
        scale_y = new_h / float(v_h)
        dst_r0 = int(td_s * scale_y)
        dst_r1 = max(dst_r0 + 2, int(np.ceil(td_e * scale_y)))
        sub_new_h = dst_r1 - dst_r0
        res_u8 = cv2.resize(pre_u8, (new_w, sub_new_h), interpolation=cv2.INTER_LINEAR)
    else:
        dst_r0 = td_s
        dst_r1 = td_e
        res_u8 = pre_u8

    # Intersect scaled strip [dst_r0, dst_r1) with visible canvas ROI [src_y1, src_y2)
    vis_r0 = max(src_y1, dst_r0)
    vis_r1 = min(src_y2, dst_r1)
    if vis_r1 <= vis_r0 or dst_x2 <= dst_x1:
        return 0, 0, None

    roi_u8 = res_u8[vis_r0 - dst_r0:vis_r1 - dst_r0, src_x1:src_x2]
    rows_act = np.any(roi_u8[..., 3], axis=1)
    if not np.any(rows_act):
        return 0, 0, None

    rs_a = int(np.argmax(rows_act))
    re_a = int(len(rows_act) - np.argmax(rows_act[::-1]))
    base_canvas_y = dst_y1 + (vis_r0 - src_y1)
    cy_start = (base_canvas_y + rs_a) & ~1
    cy_end = min(canvas_h, (base_canvas_y + re_a + 1) & ~1)
    if cy_end <= cy_start:
        return 0, 0, None

    ov_y1 = max(cy_start, base_canvas_y + rs_a)
    ov_y2 = min(cy_end, base_canvas_y + re_a)
    strip_canvas = bg_bgr[cy_start:cy_end].copy()
    if ov_y2 > ov_y1:
        s_off = ov_y1 - base_canvas_y
        s_end = ov_y2 - base_canvas_y
        d_off = ov_y1 - cy_start
        d_end = ov_y2 - cy_start
        fg_box = roi_u8[s_off:s_end, :, :3].astype(np.uint16)
        inv_a = (255 - roi_u8[s_off:s_end, :, 3:4]).astype(np.uint16)
        bg_box = strip_canvas[d_off:d_end, dst_x1:dst_x2].astype(np.uint16)
        blended = fg_box + ((bg_box * inv_a + 128) >> 8)
        np.clip(blended, 0, 255, out=blended)
        strip_canvas[d_off:d_end, dst_x1:dst_x2] = blended.astype(np.uint8)

    yuv_sub = cv2.cvtColor(strip_canvas, cv2.COLOR_BGR2YUV_I420)
    return cy_start, cy_end, yuv_sub


def _decode_and_blend_worker_cpu_shm(
    shm_name, slot_bytes, num_slots, v_w, v_h, vid_path, bg_bgr,
    canvas_w, canvas_h, new_w, new_h, x_off, y_off,
    dst_x1, dst_x2, dst_y1, dst_y2, src_x1, src_x2, src_y1, src_y2,
    use_native_alpha, luma_threshold, luma_feather, opacity,
    task_q, res_q
):
    """
    Parallel decode + ROI blend + I420 worker for systems without CUDA GPU.
    Every CPU core decodes, resizes, premul-blends its active strip, and converts
    ONLY the even-aligned active strip [cy_start:cy_end] to YUV I420.
    """
    shm = shared_memory.SharedMemory(name=shm_name)
    shm_buf = np.ndarray((num_slots, slot_bytes), dtype=np.uint8, buffer=shm.buf)
    reader = KaxVideoReader(vid_path)
    prev_strip = None
    prev_ps = 0
    prev_pe = 0
    prev_global_idx = -2

    try:
        while True:
            item = task_q.get()
            if item is None:
                break
            block_id, start_idx, count, slot_base = item
            meta = []
            for k in range(count):
                idx = start_idx + k
                p_dib = reader.avifil32.AVIStreamGetFrame(reader.pg, idx)
                is_empty, is_bu, bits, ps, pe, arr = _extract_frame_info(
                    p_dib, use_native_alpha, luma_threshold
                )
                if is_empty:
                    meta.append((STATE_EMPTY, 0, 0, 0))
                    prev_strip = None
                    prev_global_idx = -2
                    continue

                strip_src = arr[ps:pe]
                if is_bu:
                    strip_src = strip_src[::-1]
                    td_s, td_e = v_h - pe, v_h - ps
                else:
                    td_s, td_e = ps, pe

                if (
                    prev_global_idx == idx - 1
                    and prev_strip is not None
                    and td_s == prev_ps
                    and td_e == prev_pe
                    and np.array_equal(strip_src, prev_strip)
                ):
                    meta.append((STATE_SAME, 0, 0, 0))
                    prev_global_idx = idx
                    continue

                prev_strip = np.array(strip_src, copy=True)
                prev_ps = td_s
                prev_pe = td_e
                prev_global_idx = idx

                cy_start, cy_end, yuv_sub = _blend_strip_to_i420(
                    strip_src, bits, td_s, td_e, v_w, v_h, bg_bgr,
                    canvas_w, canvas_h, new_w, new_h,
                    dst_x1, dst_x2, dst_y1, dst_y2, src_x1, src_x2, src_y1, src_y2,
                    use_native_alpha, luma_threshold, luma_feather, opacity,
                )
                if yuv_sub is None:
                    prev_strip = None
                    meta.append((STATE_EMPTY, 0, 0, 0))
                    continue

                sub_bytes = yuv_sub.size
                slot_idx = slot_base + k
                shm_buf[slot_idx, :sub_bytes] = yuv_sub.ravel()
                meta.append((STATE_ACTIVE, slot_idx, cy_start, cy_end))

            res_q.put((block_id, start_idx, count, meta))
    finally:
        reader.close()
        shm.close()


def _get_ffmpeg_exe():
    """Resolve bundled or installed ffmpeg executable path reliably in frozen builds."""
    try:
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.exists(exe):
            return exe
    except Exception:
        pass
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    for root_dir in (base, os.path.dirname(sys.executable)):
        bin_dir = os.path.join(root_dir, "imageio_ffmpeg", "binaries")
        if os.path.isdir(bin_dir):
            for fn in os.listdir(bin_dir):
                if fn.lower().endswith(".exe") and "ffmpeg" in fn.lower():
                    return os.path.join(bin_dir, fn)
    raise FileNotFoundError("Không tìm thấy ffmpeg.exe đi kèm ứng dụng.")


def _bgr_to_yuv_gpu(t_bgr, out_fmt):
    """
    Convert (N, 3, H, W) float16 BGR tensor on GPU to BT.601 limited-range
    NV12 or YUV420p (I420) uint8 planes. H and W must be even.
    """
    import torch
    import torch.nn.functional as F

    B, G, R = t_bgr[:, 0], t_bgr[:, 1], t_bgr[:, 2]
    Y = (0.257 * R + 0.504 * G + 0.098 * B + 16.0).clamp_(0, 255).to(torch.uint8)
    c2 = F.avg_pool2d(t_bgr, 2)
    B2, G2, R2 = c2[:, 0], c2[:, 1], c2[:, 2]
    U = (-0.148 * R2 - 0.291 * G2 + 0.439 * B2 + 128.0).clamp_(0, 255).to(torch.uint8)
    V = (0.439 * R2 - 0.368 * G2 - 0.071 * B2 + 128.0).clamp_(0, 255).to(torch.uint8)
    if out_fmt == "nv12":
        UV = torch.stack([U, V], dim=-1).reshape(t_bgr.shape[0], t_bgr.shape[2] // 2, t_bgr.shape[3])
        return (Y, UV)
    return (Y, U, V)


def _bgr_to_yuv_cpu(bgr_img, out_fmt):
    """
    Convert (H, W, 3) uint8 BGR numpy array to exact BT.601 limited-range
    Y, UV (nv12) or Y, U, V (yuv420p) matching GPU output bit-for-bit.
    """
    i420 = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2YUV_I420)
    h, w = bgr_img.shape[:2]
    y_plane = np.ascontiguousarray(i420[:h])
    uv_flat = i420[h:].ravel()
    u_len = (h // 2) * (w // 2)
    u_plane = np.ascontiguousarray(uv_flat[:u_len].reshape(h // 2, w // 2))
    v_plane = np.ascontiguousarray(uv_flat[u_len:].reshape(h // 2, w // 2))
    if out_fmt == "nv12":
        uv_plane = np.ascontiguousarray(np.stack([u_plane, v_plane], axis=-1).reshape(h // 2, w))
        return (y_plane, uv_plane)
    return (y_plane, u_plane, v_plane)


def _build_ffmpeg_cmd(ffmpeg_exe, canvas_w, canvas_h, fps, in_pix_fmt, audio_path, codec_name, output_path):
    cmd = [
        ffmpeg_exe,
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{canvas_w}x{canvas_h}",
        "-pix_fmt", in_pix_fmt,
        "-r", f"{fps:.3f}",
        "-i", "-",
    ]

    has_audio = bool(audio_path and os.path.exists(audio_path))
    if has_audio:
        cmd.extend(["-i", audio_path])

    out_pix_fmt = "yuv420p" if codec_name in ("libx264", "libx265") else in_pix_fmt
    cmd.extend(["-c:v", codec_name, "-pix_fmt", out_pix_fmt])

    if codec_name == "libx264":
        cmd.extend(["-preset", "ultrafast", "-crf", "18", "-threads", "0"])
    elif codec_name == "libx265":
        cmd.extend(["-preset", "ultrafast", "-crf", "22"])
    elif codec_name == "h264_nvenc":
        cmd.extend(["-preset", "p1", "-rc", "constqp", "-qp", "20", "-spatial-aq", "0", "-temporal-aq", "0"])
    elif codec_name == "hevc_nvenc":
        cmd.extend(["-preset", "p1", "-rc", "constqp", "-qp", "22"])
    elif codec_name in ("h264_amf", "hevc_amf"):
        cmd.extend(["-quality", "speed"])
    elif codec_name in ("h264_qsv", "hevc_qsv"):
        cmd.extend(["-preset", "veryfast"])

    if has_audio:
        cmd.extend(["-c:a", "aac", "-b:a", "192k", "-map", "0:v:0", "-map", "1:a:0", "-shortest"])
    else:
        cmd.extend(["-map", "0:v:0"])

    cmd.extend(["-movflags", "+faststart", output_path])
    return cmd


def export_video_fast(
    video_path,
    audio_path,
    bg_rgb_np,
    output_path,
    codec_name,
    canvas_w,
    canvas_h,
    use_native_alpha,
    luma_threshold,
    luma_feather,
    opacity,
    video_scale,
    cancel_check,
    progress_cb,
):
    """
    Ultra-fast parallel video export engine.
    Combines:
      1. Multi-process KAXC random-access decoding via SharedMemory ring buffer
      2. Instant skipping of empty-alpha & consecutive duplicate frames
      3. CUDA GPU batched premultiplied grid_sample + ROI BT.601 NV12/I420 conversion
         (or multi-core parallel OpenCV/NumPy ROI CPU fallback if CUDA unavailable)
      4. Zero-assembly slice streaming straight into FFmpeg stdin pipe
    Returns (total_frames, skipped_frames, avg_fps, mode_label).
    """
    # Ensure even dimensions required by NV12 / YUV420p
    enc_w = canvas_w & ~1
    enc_h = canvas_h & ~1
    if bg_rgb_np.shape[0] != enc_h or bg_rgb_np.shape[1] != enc_w:
        bg_rgb_np = bg_rgb_np[:enc_h, :enc_w]
    bg_bgr_np = np.ascontiguousarray(bg_rgb_np[..., ::-1])

    can_parallel, total_frames, v_w, v_h, fps, bit_count = probe_avi_seekability(video_path)
    # Native alpha is only supported on 32-bit BGRA streams; 24-bit streams use Luma Key
    effective_native_alpha = bool(use_native_alpha and bit_count == 32)

    # Check CUDA GPU availability
    use_cuda = False
    try:
        import torch
        if torch.cuda.is_available():
            use_cuda = True
    except Exception:
        use_cuda = False

    # Use native NV12 for hardware encoders on CUDA, YUV420p otherwise
    use_nv12 = use_cuda and codec_name not in ("libx264", "libx265")
    in_pix_fmt = "nv12" if use_nv12 else "yuv420p"

    # Compute overlay geometry
    new_w = max(10, int(v_w * video_scale))
    new_h = max(10, int(v_h * video_scale))
    x_off = (enc_w - new_w) // 2
    y_off = (enc_h - new_h) // 2
    dst_x1, dst_x2 = max(0, x_off), min(enc_w, x_off + new_w)
    dst_y1, dst_y2 = max(0, y_off), min(enc_h, y_off + new_h)
    src_x1, src_x2 = dst_x1 - x_off, dst_x2 - x_off
    src_y1, src_y2 = dst_y1 - y_off, dst_y2 - y_off

    # Prepare static background YUV planes (exact same BT.601 math for GPU & CPU)
    if use_cuda:
        import torch
        import torch.nn.functional as F
        device = torch.device("cuda")
        bg_gpu = torch.from_numpy(bg_bgr_np).to(device=device, dtype=torch.float16).permute(2, 0, 1).unsqueeze(0)
        bg_planes_gpu = _bgr_to_yuv_gpu(bg_gpu, in_pix_fmt)
        bg_planes_np = [p[0].cpu().numpy() for p in bg_planes_gpu]
    else:
        bg_planes_np = list(_bgr_to_yuv_cpu(bg_bgr_np, "yuv420p"))

    bg_full_yuv_np = np.concatenate(
        [bg_planes_np[0]] + [p.reshape(-1, enc_w) if p.shape[1] == enc_w else p.reshape(-1, enc_w) for p in bg_planes_np[1:]],
        axis=0,
    ) if in_pix_fmt == "nv12" else np.concatenate([p.ravel() for p in bg_planes_np])
    bg_full_mv = memoryview(bg_full_yuv_np)

    # Launch FFmpeg subprocess
    ffmpeg_exe = _get_ffmpeg_exe()
    cmd = _build_ffmpeg_cmd(ffmpeg_exe, enc_w, enc_h, fps, in_pix_fmt, audio_path, codec_name, output_path)
    startupinfo = subprocess.STARTUPINFO()
    startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startupinfo.wShowWindow = subprocess.SW_HIDE

    frame_bytes_len = enc_w * enc_h * 3 // 2
    process = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        startupinfo=startupinfo,
        bufsize=frame_bytes_len * 32,
    )

    # Fast path when opacity == 0 (pure background)
    if opacity <= 0.001:
        t0 = time.perf_counter()
        try:
            for i in range(total_frames):
                if cancel_check():
                    break
                process.stdin.write(bg_full_mv)
                if i % 120 == 0 or i == total_frames - 1:
                    progress_cb(i + 1, total_frames, time.perf_counter() - t0, i + 1)
            if process.stdin:
                process.stdin.close()
            _, stderr_data = process.communicate()
            if not cancel_check() and process.returncode != 0:
                raise RuntimeError(stderr_data.decode("utf-8", errors="ignore")[-400:])
            elapsed = max(0.001, time.perf_counter() - t0)
            return total_frames, total_frames, total_frames / elapsed, "Instant BG"
        finally:
            if process.poll() is None:
                try:
                    process.kill()
                except Exception:
                    pass

    cpu_count = os.cpu_count() or 4
    num_workers = min(8, max(2, cpu_count)) if can_parallel else 1
    block_size = 8 if total_frames >= 64 else max(1, total_frames)
    batch_size = 16

    # Setup SharedMemory if multi-process parallel decode is enabled
    shm = None
    workers = []
    task_q = None
    res_q = None

    if num_workers > 1:
        max_in_flight = num_workers * 2
        num_slots = max_in_flight * block_size
        if use_cuda:
            slot_bytes = v_w * v_h * 4
        else:
            slot_bytes = enc_w * enc_h * 3 // 2
        shm = shared_memory.SharedMemory(create=True, size=num_slots * slot_bytes)
        shm_buf = np.ndarray((num_slots, slot_bytes), dtype=np.uint8, buffer=shm.buf)

        ctx = mp.get_context("spawn")
        task_q = ctx.Queue()
        res_q = ctx.Queue()
        target_fn = _decode_worker_gpu_shm if use_cuda else _decode_and_blend_worker_cpu_shm

        for _ in range(num_workers):
            if use_cuda:
                args = (
                    shm.name, slot_bytes, num_slots, v_w, v_h, video_path,
                    effective_native_alpha, luma_threshold, task_q, res_q,
                )
            else:
                args = (
                    shm.name, slot_bytes, num_slots, v_w, v_h, video_path, bg_bgr_np,
                    enc_w, enc_h, new_w, new_h, x_off, y_off,
                    dst_x1, dst_x2, dst_y1, dst_y2, src_x1, src_x2, src_y1, src_y2,
                    effective_native_alpha, luma_threshold, luma_feather, opacity,
                    task_q, res_q,
                )
            p = ctx.Process(target=target_fn, args=args, daemon=True)
            p.start()
            workers.append(p)

    # Ring buffers and queues
    NUM_RING = 6
    if use_cuda:
        import torch
        import torch.nn.functional as F

        pinned_Y_pool = [torch.empty((batch_size * enc_h * enc_w,), dtype=torch.uint8, pin_memory=True) for _ in range(NUM_RING)]
        if in_pix_fmt == "nv12":
            pinned_C1_pool = [torch.empty((batch_size * (enc_h // 2) * enc_w,), dtype=torch.uint8, pin_memory=True) for _ in range(NUM_RING)]
            pinned_C2_pool = None
        else:
            pinned_C1_pool = [torch.empty((batch_size * (enc_h // 2) * (enc_w // 2),), dtype=torch.uint8, pin_memory=True) for _ in range(NUM_RING)]
            pinned_C2_pool = [torch.empty((batch_size * (enc_h // 2) * (enc_w // 2),), dtype=torch.uint8, pin_memory=True) for _ in range(NUM_RING)]
        free_ring_q = queue.Queue()
        for r_id in range(NUM_RING):
            free_ring_q.put(r_id)

        NUM_PIN_IN = 4
        pinned_in_pool = [torch.empty((batch_size, v_h, v_w, 4), dtype=torch.uint8, pin_memory=True) for _ in range(NUM_PIN_IN)]
        free_pin_q = queue.Queue()
        for p_id in range(NUM_PIN_IN):
            free_pin_q.put(p_id)
        gpu_q = queue.Queue(maxsize=NUM_PIN_IN)

        # Precompute horizontal sampling grid
        x_out = torch.arange(src_x1, src_x2, device=device, dtype=torch.float32)
        x_in = ((x_out + 0.5) * (v_w / new_w)) - 0.5
        x_in = x_in.clamp(0.0, max(0.0, float(v_w - 1)))
        gx_1d = ((x_in + 0.5) * (2.0 / v_w)) - 1.0

        # Warmup CUDA kernels
        if dst_x2 > dst_x1:
            _ = F.grid_sample(
                torch.zeros((1, 4, min(v_h, 64), v_w), device=device, dtype=torch.float16),
                torch.zeros((1, 32, dst_x2 - dst_x1, 2), device=device, dtype=torch.float16),
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            )
            torch.cuda.synchronize()
    else:
        # CPU worker mode uses slot_idx directly via ring callback or small staging buffer
        cpu_staging_pool = [np.empty((enc_h * enc_w * 3 // 2,), dtype=np.uint8) for _ in range(64)]
        free_stage_q = queue.Queue()
        for s_id in range(64):
            free_stage_q.put(s_id)

    write_q = queue.Queue(maxsize=64)
    write_error = [None]
    frames_written = [0]
    t0 = time.perf_counter()

    def _writer_thread_fn():
        last_is_empty = True
        last_cy_s = 0
        last_cy_e = 0
        bg_y = bg_planes_np[0]
        last_y = np.empty((enc_h, enc_w), dtype=np.uint8)

        if in_pix_fmt == "nv12":
            bg_uv = bg_planes_np[1]
            last_uv = np.empty((enc_h // 2, enc_w), dtype=np.uint8)

            def write_active_nv12(y_arr, uv_arr, cy_s, cy_e):
                if cy_s > 0:
                    process.stdin.write(memoryview(bg_y[:cy_s]))
                process.stdin.write(memoryview(y_arr))
                if cy_e < enc_h:
                    process.stdin.write(memoryview(bg_y[cy_e:]))
                uv_s, uv_e = cy_s // 2, cy_e // 2
                if uv_s > 0:
                    process.stdin.write(memoryview(bg_uv[:uv_s]))
                process.stdin.write(memoryview(uv_arr))
                if uv_e < enc_h // 2:
                    process.stdin.write(memoryview(bg_uv[uv_e:]))
        else:
            bg_u = bg_planes_np[1]
            bg_v = bg_planes_np[2]
            last_u = np.empty((enc_h // 2, enc_w // 2), dtype=np.uint8)
            last_v = np.empty((enc_h // 2, enc_w // 2), dtype=np.uint8)

            def write_active_i420(y_arr, u_arr, v_arr, cy_s, cy_e):
                if cy_s > 0:
                    process.stdin.write(memoryview(bg_y[:cy_s]))
                process.stdin.write(memoryview(y_arr))
                if cy_e < enc_h:
                    process.stdin.write(memoryview(bg_y[cy_e:]))
                uv_s, uv_e = cy_s // 2, cy_e // 2
                if uv_s > 0:
                    process.stdin.write(memoryview(bg_u[:uv_s]))
                process.stdin.write(memoryview(u_arr))
                if uv_e < enc_h // 2:
                    process.stdin.write(memoryview(bg_u[uv_e:]))
                if uv_s > 0:
                    process.stdin.write(memoryview(bg_v[:uv_s]))
                process.stdin.write(memoryview(v_arr))
                if uv_e < enc_h // 2:
                    process.stdin.write(memoryview(bg_v[uv_e:]))

        try:
            flush_counter = 0
            while True:
                if cancel_check():
                    break
                try:
                    msg = write_q.get(timeout=0.2)
                except queue.Empty:
                    continue
                if msg is None:
                    break

                if use_cuda:
                    r_id, k_cnt, cy_s, cy_e, ops = msg
                    if r_id >= 0:
                        h_sub = cy_e - cy_s
                        y_np = pinned_Y_pool[r_id][:k_cnt * h_sub * enc_w].numpy().reshape(k_cnt, h_sub, enc_w)
                        if in_pix_fmt == "nv12":
                            uv_np = pinned_C1_pool[r_id][:k_cnt * (h_sub // 2) * enc_w].numpy().reshape(k_cnt, h_sub // 2, enc_w)
                        else:
                            u_np = pinned_C1_pool[r_id][:k_cnt * (h_sub // 2) * (enc_w // 2)].numpy().reshape(k_cnt, h_sub // 2, enc_w // 2)
                            v_np = pinned_C2_pool[r_id][:k_cnt * (h_sub // 2) * (enc_w // 2)].numpy().reshape(k_cnt, h_sub // 2, enc_w // 2)

                    n_ops = len(ops)
                    for idx_op, op in enumerate(ops):
                        kind = op[0]
                        if kind == "E":
                            last_is_empty = True
                            process.stdin.write(bg_full_mv)
                        elif kind == "S":
                            if last_is_empty:
                                process.stdin.write(bg_full_mv)
                            else:
                                h_last = last_cy_e - last_cy_s
                                if in_pix_fmt == "nv12":
                                    write_active_nv12(last_y[:h_last], last_uv[:h_last // 2], last_cy_s, last_cy_e)
                                else:
                                    write_active_i420(last_y[:h_last], last_u[:h_last // 2], last_v[:h_last // 2], last_cy_s, last_cy_e)
                        else:
                            b_idx = op[1]
                            h_sub = cy_e - cy_s
                            need_save = (idx_op + 1 < n_ops and ops[idx_op + 1][0] == "S") or (idx_op == n_ops - 1)
                            if in_pix_fmt == "nv12":
                                write_active_nv12(y_np[b_idx], uv_np[b_idx], cy_s, cy_e)
                                if need_save:
                                    last_y[:h_sub] = y_np[b_idx]
                                    last_uv[:h_sub // 2] = uv_np[b_idx]
                            else:
                                write_active_i420(y_np[b_idx], u_np[b_idx], v_np[b_idx], cy_s, cy_e)
                                if need_save:
                                    last_y[:h_sub] = y_np[b_idx]
                                    last_u[:h_sub // 2] = u_np[b_idx]
                                    last_v[:h_sub // 2] = v_np[b_idx]
                            last_is_empty = False
                            if need_save:
                                last_cy_s, last_cy_e = cy_s, cy_e

                        frames_written[0] += 1
                        flush_counter += 1
                        if flush_counter >= 120:
                            flush_counter = 0
                            process.stdin.flush()
                            if process.poll() is not None:
                                raise BrokenPipeError("FFmpeg process terminated prematurely.")

                    if r_id >= 0:
                        free_ring_q.put(r_id)
                else:
                    # CPU-only mode: msg is (kind, stg_id, cy_s, cy_e)
                    kind, stg_id, cy_s, cy_e = msg
                    if kind == "E":
                        last_is_empty = True
                        process.stdin.write(bg_full_mv)
                    elif kind == "S":
                        if last_is_empty:
                            process.stdin.write(bg_full_mv)
                        else:
                            h_last = last_cy_e - last_cy_s
                            write_active_i420(last_y[:h_last], last_u[:h_last // 2], last_v[:h_last // 2], last_cy_s, last_cy_e)
                    else:
                        h_sub = cy_e - cy_s
                        y_len = h_sub * enc_w
                        u_len = (h_sub // 2) * (enc_w // 2)
                        flat = cpu_staging_pool[stg_id]
                        y_arr = flat[:y_len].reshape(h_sub, enc_w)
                        u_arr = flat[y_len:y_len + u_len].reshape(h_sub // 2, enc_w // 2)
                        v_arr = flat[y_len + u_len:y_len + 2 * u_len].reshape(h_sub // 2, enc_w // 2)
                        write_active_i420(y_arr, u_arr, v_arr, cy_s, cy_e)
                        last_y[:h_sub] = y_arr
                        last_u[:h_sub // 2] = u_arr
                        last_v[:h_sub // 2] = v_arr
                        last_cy_s, last_cy_e = cy_s, cy_e
                        last_is_empty = False
                        free_stage_q.put(stg_id)

                    frames_written[0] += 1
                    flush_counter += 1
                    if flush_counter >= 120:
                        flush_counter = 0
                        process.stdin.flush()
                        if process.poll() is not None:
                            raise BrokenPipeError("FFmpeg process terminated prematurely.")
        except Exception as e:
            write_error[0] = e

    writer_thread = threading.Thread(target=_writer_thread_fn, daemon=True)
    writer_thread.start()

    gpu_thread = None
    if use_cuda:
        def _gpu_worker_fn():
            try:
                apply_opacity = opacity < 0.999
                while True:
                    if cancel_check() or write_error[0]:
                        break
                    try:
                        job = gpu_q.get(timeout=0.2)
                    except queue.Empty:
                        continue
                    if job is None:
                        break
                    p_id, k, min_td_s, max_td_e, ops = job
                    if k == 0:
                        while not cancel_check() and not write_error[0]:
                            try:
                                write_q.put((-1, 0, 0, 0, ops), timeout=0.2)
                                break
                            except queue.Full:
                                continue
                        free_pin_q.put(p_id)
                        continue

                    sub_in_h = max_td_e - min_td_s
                    top_min = y_off + int(min_td_s * (new_h / v_h)) - 2
                    bot_max = y_off + int(np.ceil(max_td_e * (new_h / v_h))) + 2
                    cy_start = max(dst_y1 & ~1, top_min & ~1)
                    cy_end = min(enc_h, min((dst_y2 + 1) & ~1, (bot_max + 1) & ~1))
                    if cy_end <= cy_start:
                        cy_start = dst_y1 & ~1
                        cy_end = min(enc_h, (dst_y2 + 1) & ~1)
                    ov_y1 = max(cy_start, dst_y1)
                    ov_y2 = min(cy_end, dst_y2)

                    g = pinned_in_pool[p_id][:k, min_td_s:max_td_e].to(device=device, non_blocking=True)
                    g = g.permute(0, 3, 1, 2).to(torch.float16)

                    # Compute alpha and premultiply BGR on GPU BEFORE resampling (matches PIL bilinear quality)
                    if effective_native_alpha:
                        a_in = g[:, 3:4] * ((opacity / 255.0) if apply_opacity else (1.0 / 255.0))
                    else:
                        luma = 0.299 * g[:, 2:3] + 0.587 * g[:, 1:2] + 0.114 * g[:, 0:1]
                        if luma_feather > 0:
                            a_in = ((luma - float(luma_threshold)) / float(luma_feather)).clamp_(0.0, 1.0)
                        else:
                            a_in = (luma > float(luma_threshold)).to(torch.float16)
                        if apply_opacity:
                            a_in.mul_(float(opacity))

                    g[:, :3].mul_(a_in)
                    g[:, 3:4].copy_(a_in)

                    strip = bg_gpu[:, :, cy_start:cy_end, :].expand(k, -1, -1, -1).clone()
                    if ov_y2 > ov_y1 and dst_x2 > dst_x1:
                        ov_h = ov_y2 - ov_y1
                        ov_w = dst_x2 - dst_x1
                        y_out = torch.arange(
                            src_y1 + (ov_y1 - dst_y1),
                            src_y1 + (ov_y2 - dst_y1),
                            device=device,
                            dtype=torch.float32,
                        )
                        y_in = (y_out + 0.5) * (v_h / new_h) - 0.5
                        if min_td_s == 0:
                            y_in = y_in.clamp_min(0.0)
                        if max_td_e == v_h:
                            y_in = y_in.clamp_max(float(v_h - 1))
                        y_in = y_in - float(min_td_s)
                        gy_1d = ((y_in + 0.5) * (2.0 / sub_in_h)) - 1.0
                        gy = gy_1d.view(1, ov_h, 1, 1).expand(k, ov_h, ov_w, 1)
                        gx = gx_1d.view(1, 1, ov_w, 1).expand(k, ov_h, ov_w, 1)
                        grid = torch.cat([gx, gy], dim=-1).to(torch.float16)
                        r_roi = F.grid_sample(g, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
                        a_out = r_roi[:, 3:4]
                        strip[:, :, ov_y1 - cy_start:ov_y2 - cy_start, dst_x1:dst_x2].mul_(1.0 - a_out).add_(r_roi[:, :3])

                    planes = _bgr_to_yuv_gpu(strip, in_pix_fmt)
                    h_sub = cy_end - cy_start

                    r_id = None
                    while not cancel_check() and not write_error[0]:
                        try:
                            r_id = free_ring_q.get(timeout=0.2)
                            break
                        except queue.Empty:
                            continue
                    if r_id is None:
                        free_pin_q.put(p_id)
                        break

                    pinned_Y_pool[r_id][:k * h_sub * enc_w].view(k, h_sub, enc_w).copy_(planes[0], non_blocking=True)
                    if in_pix_fmt == "nv12":
                        pinned_C1_pool[r_id][:k * (h_sub // 2) * enc_w].view(k, h_sub // 2, enc_w).copy_(planes[1], non_blocking=True)
                    else:
                        pinned_C1_pool[r_id][:k * (h_sub // 2) * (enc_w // 2)].view(k, h_sub // 2, enc_w // 2).copy_(planes[1], non_blocking=True)
                        pinned_C2_pool[r_id][:k * (h_sub // 2) * (enc_w // 2)].view(k, h_sub // 2, enc_w // 2).copy_(planes[2], non_blocking=True)
                    torch.cuda.synchronize()
                    free_pin_q.put(p_id)

                    while not cancel_check() and not write_error[0]:
                        try:
                            write_q.put((r_id, k, cy_start, cy_end, ops), timeout=0.2)
                            break
                        except queue.Full:
                            continue
            except Exception as e:
                write_error[0] = e

        gpu_thread = threading.Thread(target=_gpu_worker_fn, daemon=True)
        gpu_thread.start()

    skipped_frames = 0
    processed_frames = 0
    last_ui_time = 0.0

    def _q_get(q_obj):
        while not cancel_check() and not write_error[0]:
            try:
                return q_obj.get(timeout=0.2)
            except queue.Empty:
                continue
        return None

    def _q_put(q_obj, item):
        while not cancel_check() and not write_error[0]:
            try:
                q_obj.put(item, timeout=0.2)
                return True
            except queue.Full:
                continue
        return False

    try:
        if num_workers > 1:
            # Build blocks
            blocks = []
            pos = 0
            bid = 0
            while pos < total_frames:
                cnt = min(block_size, total_frames - pos)
                blocks.append((bid, pos, cnt, (bid % max_in_flight) * block_size))
                pos += cnt
                bid += 1

            next_dispatch = 0
            while next_dispatch < len(blocks) and next_dispatch < max_in_flight:
                task_q.put(blocks[next_dispatch])
                next_dispatch += 1

            pending = {}
            next_consume = 0

            if use_cuda:
                cur_p_id = _q_get(free_pin_q)
                batch_items = []
                min_td_s = v_h
                max_td_e = 0
                stream_ops = []

                while next_consume < len(blocks) and cur_p_id is not None:
                    if cancel_check():
                        break
                    if write_error[0]:
                        raise BrokenPipeError(f"FFmpeg pipe error: {write_error[0]}")

                    while next_consume not in pending:
                        if cancel_check():
                            break
                        try:
                            b = res_q.get(timeout=0.2)
                            pending[b[0]] = b
                        except queue.Empty:
                            if write_error[0]:
                                raise BrokenPipeError(f"FFmpeg pipe error: {write_error[0]}")
                    if cancel_check():
                        break

                    _, _, _, meta = pending.pop(next_consume)
                    for st, slot_idx, td_s, td_e in meta:
                        processed_frames += 1
                        if st == STATE_EMPTY:
                            stream_ops.append(("E",))
                            skipped_frames += 1
                        elif st == STATE_SAME:
                            stream_ops.append(("S",))
                            skipped_frames += 1
                        else:
                            strip_h = td_e - td_s
                            strip_bytes = strip_h * v_w * 4
                            src_strip = shm_buf[slot_idx, :strip_bytes].reshape(strip_h, v_w, 4)
                            b_i = len(batch_items)
                            pinned_in_pool[cur_p_id][b_i, td_s:td_e].copy_(torch.from_numpy(src_strip))
                            if td_s < min_td_s:
                                min_td_s = td_s
                            if td_e > max_td_e:
                                max_td_e = td_e
                            batch_items.append((td_s, td_e))
                            stream_ops.append(("A", b_i))
                            if len(batch_items) == batch_size:
                                for idx_b, (b_s, b_e) in enumerate(batch_items):
                                    if b_s > min_td_s:
                                        pinned_in_pool[cur_p_id][idx_b, min_td_s:b_s].zero_()
                                    if b_e < max_td_e:
                                        pinned_in_pool[cur_p_id][idx_b, b_e:max_td_e].zero_()
                                if not _q_put(gpu_q, (cur_p_id, len(batch_items), min_td_s, max_td_e, list(stream_ops))):
                                    free_pin_q.put(cur_p_id)
                                    cur_p_id = None
                                    break
                                cur_p_id = _q_get(free_pin_q)
                                batch_items.clear()
                                min_td_s = v_h
                                max_td_e = 0
                                stream_ops.clear()
                                if cur_p_id is None:
                                    break

                    if next_dispatch < len(blocks) and not cancel_check():
                        task_q.put(blocks[next_dispatch])
                        next_dispatch += 1
                    next_consume += 1

                    now = time.perf_counter()
                    if now - last_ui_time >= 0.25 or next_consume == len(blocks):
                        last_ui_time = now
                        progress_cb(processed_frames, total_frames, now - t0, skipped_frames)

                if cur_p_id is not None:
                    if stream_ops and not cancel_check() and not write_error[0]:
                        for idx_b, (b_s, b_e) in enumerate(batch_items):
                            if b_s > min_td_s:
                                pinned_in_pool[cur_p_id][idx_b, min_td_s:b_s].zero_()
                            if b_e < max_td_e:
                                pinned_in_pool[cur_p_id][idx_b, b_e:max_td_e].zero_()
                        if not _q_put(gpu_q, (cur_p_id, len(batch_items), min_td_s, max_td_e, list(stream_ops))):
                            free_pin_q.put(cur_p_id)
                    else:
                        free_pin_q.put(cur_p_id)
            else:
                # Multi-core CPU worker path
                while next_consume < len(blocks):
                    if cancel_check():
                        break
                    if write_error[0]:
                        raise BrokenPipeError(f"FFmpeg pipe error: {write_error[0]}")

                    while next_consume not in pending:
                        if cancel_check():
                            break
                        try:
                            b = res_q.get(timeout=0.2)
                            pending[b[0]] = b
                        except queue.Empty:
                            if write_error[0]:
                                raise BrokenPipeError(f"FFmpeg pipe error: {write_error[0]}")
                    if cancel_check():
                        break

                    _, _, _, meta = pending.pop(next_consume)
                    for st, slot_idx, cy_s, cy_e in meta:
                        processed_frames += 1
                        if st == STATE_EMPTY:
                            if not _q_put(write_q, ("E", 0, 0, 0)):
                                break
                            skipped_frames += 1
                        elif st == STATE_SAME:
                            if not _q_put(write_q, ("S", 0, 0, 0)):
                                break
                            skipped_frames += 1
                        else:
                            h_sub = cy_e - cy_s
                            sub_bytes = (h_sub * enc_w) + 2 * ((h_sub // 2) * (enc_w // 2))
                            stg_id = _q_get(free_stage_q)
                            if stg_id is None:
                                break
                            cpu_staging_pool[stg_id][:sub_bytes] = shm_buf[slot_idx, :sub_bytes]
                            if not _q_put(write_q, ("A", stg_id, cy_s, cy_e)):
                                free_stage_q.put(stg_id)
                                break

                    if next_dispatch < len(blocks) and not cancel_check():
                        task_q.put(blocks[next_dispatch])
                        next_dispatch += 1
                    next_consume += 1

                    now = time.perf_counter()
                    if now - last_ui_time >= 0.25 or next_consume == len(blocks):
                        last_ui_time = now
                        progress_cb(processed_frames, total_frames, now - t0, skipped_frames)
        else:
            # Sequential single-reader fallback (non-seekable AVI or very short video)
            reader = KaxVideoReader(video_path)
            try:
                prev_seq = None
                if use_cuda:
                    cur_p_id = _q_get(free_pin_q)
                    batch_items = []
                    min_td_s = v_h
                    max_td_e = 0
                    stream_ops = []

                    for i in range(total_frames):
                        if cancel_check() or cur_p_id is None:
                            break
                        if write_error[0]:
                            raise BrokenPipeError(f"FFmpeg pipe error: {write_error[0]}")
                        p_dib = reader.avifil32.AVIStreamGetFrame(reader.pg, i)
                        is_empty, is_bu, bits, ps, pe, arr = _extract_frame_info(
                            p_dib, effective_native_alpha, luma_threshold
                        )
                        processed_frames += 1
                        if is_empty:
                            stream_ops.append(("E",))
                            skipped_frames += 1
                            prev_seq = None
                        else:
                            strip_src = arr[ps:pe]
                            if is_bu:
                                strip_src = strip_src[::-1]
                                td_s, td_e = v_h - pe, v_h - ps
                            else:
                                td_s, td_e = ps, pe
                            if prev_seq is not None and prev_seq[0] == td_s and prev_seq[1] == td_e and bits == 32 and np.array_equal(strip_src, prev_seq[2]):
                                stream_ops.append(("S",))
                                skipped_frames += 1
                            else:
                                b_i = len(batch_items)
                                if bits == 32:
                                    copied = np.ascontiguousarray(strip_src)
                                    pinned_in_pool[cur_p_id][b_i, td_s:td_e].copy_(torch.from_numpy(copied))
                                    prev_seq = (td_s, td_e, copied)
                                else:
                                    tmp = np.empty((pe - ps, v_w, 4), dtype=np.uint8)
                                    tmp[..., :3] = strip_src
                                    tmp[..., 3] = 255
                                    pinned_in_pool[cur_p_id][b_i, td_s:td_e].copy_(torch.from_numpy(tmp))
                                    prev_seq = None
                                if td_s < min_td_s:
                                    min_td_s = td_s
                                if td_e > max_td_e:
                                    max_td_e = td_e
                                batch_items.append((td_s, td_e))
                                stream_ops.append(("A", b_i))
                                if len(batch_items) == batch_size:
                                    for idx_b, (b_s, b_e) in enumerate(batch_items):
                                        if b_s > min_td_s:
                                            pinned_in_pool[cur_p_id][idx_b, min_td_s:b_s].zero_()
                                        if b_e < max_td_e:
                                            pinned_in_pool[cur_p_id][idx_b, b_e:max_td_e].zero_()
                                    if not _q_put(gpu_q, (cur_p_id, len(batch_items), min_td_s, max_td_e, list(stream_ops))):
                                        free_pin_q.put(cur_p_id)
                                        cur_p_id = None
                                        break
                                    cur_p_id = _q_get(free_pin_q)
                                    batch_items.clear()
                                    min_td_s = v_h
                                    max_td_e = 0
                                    stream_ops.clear()

                        now = time.perf_counter()
                        if now - last_ui_time >= 0.25 or i == total_frames - 1:
                            last_ui_time = now
                            progress_cb(processed_frames, total_frames, now - t0, skipped_frames)

                    if cur_p_id is not None:
                        if stream_ops and not cancel_check() and not write_error[0]:
                            for idx_b, (b_s, b_e) in enumerate(batch_items):
                                if b_s > min_td_s:
                                    pinned_in_pool[cur_p_id][idx_b, min_td_s:b_s].zero_()
                                if b_e < max_td_e:
                                    pinned_in_pool[cur_p_id][idx_b, b_e:max_td_e].zero_()
                            if not _q_put(gpu_q, (cur_p_id, len(batch_items), min_td_s, max_td_e, list(stream_ops))):
                                free_pin_q.put(cur_p_id)
                        else:
                            free_pin_q.put(cur_p_id)
                else:
                    # Single-reader CPU fallback
                    need_resize = (new_w != v_w or new_h != v_h)
                    apply_opacity = opacity < 0.999
                    opacity_f = float(opacity)
                    for i in range(total_frames):
                        if cancel_check():
                            break
                        if write_error[0]:
                            raise BrokenPipeError(f"FFmpeg pipe error: {write_error[0]}")
                        p_dib = reader.avifil32.AVIStreamGetFrame(reader.pg, i)
                        is_empty, is_bu, bits, ps, pe, arr = _extract_frame_info(
                            p_dib, effective_native_alpha, luma_threshold
                        )
                        processed_frames += 1
                        if is_empty:
                            if not _q_put(write_q, ("E", 0, 0, 0)):
                                break
                            skipped_frames += 1
                            prev_seq = None
                        else:
                            strip_src = arr[ps:pe]
                            if is_bu:
                                strip_src = strip_src[::-1]
                                td_s, td_e = v_h - pe, v_h - ps
                            else:
                                td_s, td_e = ps, pe
                            if prev_seq is not None and prev_seq[0] == td_s and prev_seq[1] == td_e and np.array_equal(strip_src, prev_seq[2]):
                                if not _q_put(write_q, ("S", 0, 0, 0)):
                                    break
                                skipped_frames += 1
                            else:
                                prev_seq = (td_s, td_e, np.array(strip_src, copy=True))
                                cy_s, cy_e, yuv_sub = _blend_strip_to_i420(
                                    strip_src, bits, td_s, td_e, v_w, v_h, bg_bgr_np,
                                    enc_w, enc_h, new_w, new_h,
                                    dst_x1, dst_x2, dst_y1, dst_y2, src_x1, src_x2, src_y1, src_y2,
                                    effective_native_alpha, luma_threshold, luma_feather, opacity,
                                )
                                if yuv_sub is None:
                                    prev_seq = None
                                    if not _q_put(write_q, ("E", 0, 0, 0)):
                                        break
                                    skipped_frames += 1
                                else:
                                    stg_id = _q_get(free_stage_q)
                                    if stg_id is None:
                                        break
                                    cpu_staging_pool[stg_id][:yuv_sub.size] = yuv_sub.ravel()
                                    if not _q_put(write_q, ("A", stg_id, cy_s, cy_e)):
                                        free_stage_q.put(stg_id)
                                        break

                        now = time.perf_counter()
                        if now - last_ui_time >= 0.25 or i == total_frames - 1:
                            last_ui_time = now
                            progress_cb(processed_frames, total_frames, now - t0, skipped_frames)
            finally:
                reader.close()

        # Drain GPU & Writer threads cleanly
        if gpu_thread is not None:
            try:
                gpu_q.put(None, timeout=1.0)
            except queue.Full:
                pass
            gpu_thread.join(timeout=5 if cancel_check() else 60)

        try:
            write_q.put(None, timeout=1.0)
        except queue.Full:
            pass
        writer_thread.join(timeout=5 if cancel_check() else 60)

        if write_error[0] and not cancel_check():
            raise BrokenPipeError(f"FFmpeg pipe error: {write_error[0]}")

        if cancel_check():
            if process.poll() is None:
                try:
                    process.kill()
                except Exception:
                    pass
            # Close raw stdin fd to avoid BufferedWriter flush OSError on GC
            if process.stdin is not None:
                try:
                    raw = getattr(process.stdin, "raw", None)
                    if raw is not None:
                        raw.close()
                except Exception:
                    pass
            return processed_frames, skipped_frames, 0.0, "Canceled"

        if process.stdin:
            try:
                process.stdin.close()
            except Exception:
                pass

        _, stderr_data = process.communicate()
        if process.returncode != 0:
            err_msg = stderr_data.decode("utf-8", errors="ignore")[-400:]
            raise RuntimeError(f"FFmpeg kết thúc với mã lỗi {process.returncode}.\nChi tiết: {err_msg}")

        elapsed = max(0.001, time.perf_counter() - t0)
        mode_lbl = f"{num_workers}x CPU + {'CUDA GPU' if use_cuda else 'CPU ROI'}"
        return total_frames, skipped_frames, total_frames / elapsed, mode_lbl

    finally:
        # Shut down worker processes
        if task_q is not None:
            for _ in workers:
                try:
                    task_q.put(None)
                except Exception:
                    pass
        for w in workers:
            w.join(timeout=2)
            if w.is_alive():
                try:
                    w.terminate()
                except Exception:
                    pass
        if shm is not None:
            try:
                shm.close()
            except Exception:
                pass
            try:
                shm.unlink()
            except Exception:
                pass
        if process.poll() is None:
            try:
                process.kill()
            except Exception:
                pass
        for pipe in (process.stdin, process.stdout, process.stderr):
            if pipe is not None:
                try:
                    raw = getattr(pipe, "raw", None)
                    if raw is not None:
                        raw.close()
                    else:
                        pipe.close()
                except Exception:
                    pass
