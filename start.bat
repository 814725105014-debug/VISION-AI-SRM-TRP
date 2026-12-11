@echo off
rem Start VISION AI and open the dashboard. Keep this window open while the gate is in use.
setlocal EnableExtensions
cd /d "%~dp0"
title VISION AI
if not exist ".venv\Scripts\python.exe" (
  echo  VISION AI is not installed yet. Double-click install.bat first.
  pause
  exit /b 1
)
echo.
echo  VISION AI is starting. The dashboard opens in your browser: http://127.0.0.1:8000
echo  Keep this window open. Close it, or press Ctrl+C, to stop VISION AI.
echo.
start "" /min cmd /c "timeout /t 8 /nobreak >nul & start http://127.0.0.1:8000"
".venv\Scripts\python.exe" -m vision_ai run %*
echo.
echo  VISION AI has stopped.
pause
