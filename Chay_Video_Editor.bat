@echo off
title Khoi Chay Karaoke Video Background Editor
echo Dang khoi chay ung dung, vui long cho...
python video_editor.py
if %errorlevel% neq 0 (
    echo.
    echo [Loi] Khong the chay ung dung. Vui long kiem tra lai phien ban Python hoac cac thu vien lien quan.
    pause
)
