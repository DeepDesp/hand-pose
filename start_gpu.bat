@echo off
cd /d "%~dp0"
python gpu_camera.py
if errorlevel 1 pause
