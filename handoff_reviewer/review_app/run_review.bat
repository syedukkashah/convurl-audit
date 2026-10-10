@echo off
rem CONVURL listening review - double-click to start.
rem Opens the review app in your web browser. Close this window to stop the app.
cd /d "%~dp0"
set "PY="
if exist "%~dp0..\..\.venv\Scripts\python.exe" (
  "%~dp0..\..\.venv\Scripts\python.exe" --version >nul 2>nul
  if not errorlevel 1 set "PY=%~dp0..\..\.venv\Scripts\python.exe"
)
if not defined PY (
  python --version >nul 2>nul
  if not errorlevel 1 set "PY=python"
)
if not defined PY (
  py -3 --version >nul 2>nul
  if not errorlevel 1 set "PY=py -3"
)
if not defined PY if exist "%USERPROFILE%\anaconda3\python.exe" set "PY=%USERPROFILE%\anaconda3\python.exe"
if not defined PY if exist "%USERPROFILE%\miniconda3\python.exe" set "PY=%USERPROFILE%\miniconda3\python.exe"
if not defined PY (
  echo Python was not found. Install Python 3 from https://www.python.org/downloads/
  echo and tick "Add python.exe to PATH" in the installer, then run this file again.
  pause
  exit /b 1
)
if "%PY%"=="py -3" (set "RUN=py -3") else (set "RUN="%PY%"")
%RUN% -c "import streamlit, pandas" 2>nul
if errorlevel 1 (
  echo Streamlit or pandas is not installed. Run:  python -m pip install streamlit pandas
  pause
  exit /b 1
)
echo Starting the review app. A browser tab will open; if not, go to http://localhost:8501
%RUN% -m streamlit run app.py --browser.gatherUsageStats false --server.headless false --server.address localhost
pause
