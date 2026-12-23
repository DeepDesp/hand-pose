@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe python -m venv .venv
.venv\Scripts\python.exe -c "import mediapipe, cv2" || .venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto fail
if not exist hand_landmarker.task (
 curl.exe -fsSL https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task -o download.tmp
 if errorlevel 1 goto fail
 move /y download.tmp hand_landmarker.task
)
.venv\Scripts\python.exe hand.py %*
if not errorlevel 1 exit /b
:fail
pause
