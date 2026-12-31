@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Python environment is missing. Please follow README.md to install.
  pause
  exit /b 1
)
echo Open http://127.0.0.1:8502 in your browser.
".venv\Scripts\python.exe" -m streamlit run app.py --server.port 8502
pause
