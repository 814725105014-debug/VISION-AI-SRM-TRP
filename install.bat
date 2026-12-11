@echo off
rem VISION AI one-time setup for Windows. Double-click this file. Safe to run again.
setlocal EnableExtensions
cd /d "%~dp0"
title VISION AI setup
echo.
echo  VISION AI setup
echo  ===============
echo  This installs VISION AI in this folder, downloads the AI models once (about 40 MB)
echo  and creates the first administrator account. It needs internet only for this step.
echo.

set "PY="
for %%v in (3.12 3.11 3.13 3.10) do (
  if not defined PY (
    py -%%v -c "import sys" >nul 2>&1 && set "PY=py -%%v"
  )
)
if not defined PY (
  python -c "import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,13) else 1)" >nul 2>&1 && set "PY=python"
)
if not defined PY (
  echo  Python 3.10 to 3.13 was not found.
  echo  Install Python 3.12 from https://www.python.org/downloads/windows/
  echo  and tick "Add python.exe to PATH" on the first screen. Then run this file again.
  goto fail
)
echo  [1/5] Using %PY%

if not exist ".venv\Scripts\python.exe" (
  echo  [2/5] Creating the program environment in .venv ...
  %PY% -m venv .venv || goto fail
) else (
  echo  [2/5] Program environment already exists.
)
set "VPY=.venv\Scripts\python.exe"

echo  [3/5] Installing VISION AI and its libraries (a few minutes the first time) ...
"%VPY%" -m pip install --disable-pip-version-check -q --upgrade pip || goto fail
"%VPY%" -m pip install --disable-pip-version-check -q -e ".[onnx,dashboard]" || goto fail

echo  [4/5] Downloading and checking the AI models ...
"%VPY%" -m vision_ai models download || goto fail
"%VPY%" -m vision_ai models verify || goto fail

set "HASUSER="
for /f "usebackq delims=" %%u in (`.venv\Scripts\python.exe -m vision_ai user list`) do set "HASUSER=1"
if defined HASUSER (
  echo  [5/5] An account already exists. Skipping.
) else (
  echo  [5/5] Create the administrator account. Choose a password of at least 10 characters.
  echo        Typing is hidden. You will use this to sign in to the dashboard.
  "%VPY%" -m vision_ai user add admin --role admin || goto fail
)

echo.
echo  Setup finished. Double-click start.bat to run VISION AI.
echo.
pause
exit /b 0

:fail
echo.
echo  Setup did not finish. Read the message above, fix it and run install.bat again.
echo.
pause
exit /b 1
