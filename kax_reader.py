import ctypes
from ctypes import wintypes
import os
from PIL import Image

# ==================== Win32 AVI File API Constants & Structs ====================
OF_READ = 0x00000000
streamtypeVIDEO = 0x73646976  # mmioFOURCC('v', 'i', 'd', 's')

class RECT(ctypes.Structure):
    _fields_ = [
        ("left", wintypes.LONG),
        ("top", wintypes.LONG),
        ("right", wintypes.LONG),
        ("bottom", wintypes.LONG)
    ]

class AVISTREAMINFOW(ctypes.Structure):
    _fields_ = [
        ("fccType", wintypes.DWORD),
        ("fccHandler", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("dwCaps", wintypes.DWORD),
        ("wPriority", wintypes.WORD),
        ("wLanguage", wintypes.WORD),
        ("dwScale", wintypes.DWORD),
        ("dwRate", wintypes.DWORD),
        ("dwStart", wintypes.DWORD),
        ("dwLength", wintypes.DWORD),
        ("dwInitialFrames", wintypes.DWORD),
        ("dwSuggestedBufferSize", wintypes.DWORD),
        ("dwQuality", wintypes.DWORD),
        ("dwSampleSize", wintypes.DWORD),
        ("rcFrame", RECT),
        ("dwEditCount", wintypes.DWORD),
        ("dwFormatChangeCount", wintypes.DWORD),
        ("szName", wintypes.WCHAR * 64)
    ]

class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD)
    ]

class KaxVideoReader:
    """
    Decodes AVI video files using the Video for Windows API (avifil32.dll).
    This allows reading AVI files compressed with codecs registered on the Windows OS
    (like KaraBox's KAXC codec) even when FFmpeg or standard OpenCV fail to decode them.
    """
    def __init__(self, filepath):
        self.filepath = filepath
        self.avifil32 = ctypes.windll.avifil32
        
        # Initialize the AVI library
        self.avifil32.AVIFileInit()
        
        # Set up Win32 function signatures for ctypes (essential on 64-bit Python)
        self.avifil32.AVIFileOpenW.argtypes = [
            ctypes.POINTER(ctypes.c_void_p), 
            ctypes.c_wchar_p, 
            ctypes.c_uint, 
            ctypes.c_void_p
        ]
        self.avifil32.AVIFileOpenW.restype = ctypes.c_long
        
        self.avifil32.AVIFileGetStream.argtypes = [
            ctypes.c_void_p, 
            ctypes.POINTER(ctypes.c_void_p), 
            ctypes.c_ulong, 
            ctypes.c_long
        ]
        self.avifil32.AVIFileGetStream.restype = ctypes.c_long
        
        self.avifil32.AVIStreamInfoW.argtypes = [
            ctypes.c_void_p, 
            ctypes.POINTER(AVISTREAMINFOW), 
            ctypes.c_long
        ]
        self.avifil32.AVIStreamInfoW.restype = ctypes.c_long
        
        self.avifil32.AVIStreamGetFrameOpen.argtypes = [
            ctypes.c_void_p, 
            ctypes.c_void_p
        ]
        self.avifil32.AVIStreamGetFrameOpen.restype = ctypes.c_void_p
        
        self.avifil32.AVIStreamGetFrame.argtypes = [
            ctypes.c_void_p, 
            ctypes.c_long
        ]
        self.avifil32.AVIStreamGetFrame.restype = ctypes.c_void_p
        
        self.avifil32.AVIStreamGetFrameClose.argtypes = [ctypes.c_void_p]
        self.avifil32.AVIStreamGetFrameClose.restype = ctypes.c_long
        
        self.avifil32.AVIStreamRelease.argtypes = [ctypes.c_void_p]
        self.avifil32.AVIStreamRelease.restype = ctypes.c_ulong
        
        self.avifil32.AVIFileRelease.argtypes = [ctypes.c_void_p]
        self.avifil32.AVIFileRelease.restype = ctypes.c_ulong
        
        # Open the file
        self.pfile = ctypes.c_void_p()
        res = self.avifil32.AVIFileOpenW(ctypes.byref(self.pfile), filepath, OF_READ, None)
        if res != 0:
            raise IOError(f"Failed to open AVI file: {filepath}. Win32 Error Code: {res}")
            
        # Retrieve the video stream
        self.pstream = ctypes.c_void_p()
        res = self.avifil32.AVIFileGetStream(self.pfile, ctypes.byref(self.pstream), streamtypeVIDEO, 0)
        if res != 0:
            self.avifil32.AVIFileRelease(self.pfile)
            self.avifil32.AVIFileExit()
            raise IOError(f"Failed to get video stream from: {filepath}. Win32 Error Code: {res}")
            
        # Read stream info
        self.info = AVISTREAMINFOW()
        self.avifil32.AVIStreamInfoW(self.pstream, ctypes.byref(self.info), ctypes.sizeof(self.info))
        
        self.length = self.info.dwLength
        self.fps = self.info.dwRate / self.info.dwScale if self.info.dwScale != 0 else 30.0
        self.width = self.info.rcFrame.right - self.info.rcFrame.left
        self.height = self.info.rcFrame.bottom - self.info.rcFrame.top
        
        # Open get frame decompressor (None/Null lpbiWanted decodes to default uncompressed RGB/RGBA DIB)
        self.pg = self.avifil32.AVIStreamGetFrameOpen(self.pstream, None)
        if not self.pg:
            self.close()
            raise IOError("AVIStreamGetFrameOpen failed to initialize decompressor. Codec may be missing.")
            
    def get_frame(self, index):
        """
        Retrieves a frame at a specific index as a PIL Image (RGB or RGBA).
        """
        if index < 0 or index >= self.length:
            return None
            
        p_dib = self.avifil32.AVIStreamGetFrame(self.pg, index)
        if not p_dib:
            return None
            
        bih = BITMAPINFOHEADER.from_address(p_dib)
        image_data_addr = p_dib + bih.biSize
        
        width = bih.biWidth
        height = bih.biHeight
        bits = bih.biBitCount
        
        # Read bitmap bytes from pointer and construct PIL image using zero-copy buffer sharing
        if bits == 24:
            row_size = ((width * 3 + 3) // 4) * 4
            size_image = row_size * abs(height)
            buffer = (ctypes.c_char * size_image).from_address(image_data_addr)
            img = Image.frombuffer("RGB", (width, abs(height)), buffer, "raw", "BGR", row_size, -1 if height > 0 else 1)
            return img
        elif bits == 32:
            row_size = width * 4
            size_image = row_size * abs(height)
            buffer = (ctypes.c_char * size_image).from_address(image_data_addr)
            img = Image.frombuffer("RGBA", (width, abs(height)), buffer, "raw", "BGRA", row_size, -1 if height > 0 else 1)
            return img
        else:
            raise ValueError(f"Unsupported bitmap bit depth: {bits}")
            
    def close(self):
        """
        Releases Win32 handles and cleans up the AVI library.
        """
        if hasattr(self, 'pg') and self.pg:
            self.avifil32.AVIStreamGetFrameClose(self.pg)
            self.pg = None
        if hasattr(self, 'pstream') and self.pstream:
            self.avifil32.AVIStreamRelease(self.pstream)
            self.pstream = None
        if hasattr(self, 'pfile') and self.pfile:
            self.avifil32.AVIFileRelease(self.pfile)
            self.pfile = None
        self.avifil32.AVIFileExit()
        
    def __enter__(self):
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
