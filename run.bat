@echo off
rem Starts PDF Narrator (GPU install) without a console window.
if not exist "%~dp0.venv\Scripts\pythonw.exe" (
  echo PDF Narrator is not installed here: .venv is missing.
  pause
  exit /b 1
)
start "" /d "%~dp0." "%~dp0.venv\Scripts\pythonw.exe" "%~dp0main.py"
