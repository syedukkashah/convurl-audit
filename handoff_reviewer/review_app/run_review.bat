@echo off
rem CONVURL listening review - double-click to start.
rem Opens the review app in your web browser. Close this window to stop the app.
cd /d "%~dp0"
set "PY=python"
if exist "%~dp0..\..\.venv\Scripts\python.exe" (
  "%~dp0..\..\.venv\Scripts\python.exe" --version >nul 2>nul
  if not errorlevel 1 set "PY=%~dp0..\..\.venv\Scripts\python.exe"
)
if "%PY%"=="python" if exist "%USERPROFILE%\anaconda3\python.exe" set "PY=%USERPROFILE%\anaconda3\python.exe"
if "%PY%"=="python" if exist "%USERPROFILE%\miniconda3\python.exe" set "PY=%USERPROFILE%\miniconda3\python.exe"
%PY% -c "import streamlit, pandas" 2>nul
if errorlevel 1 (
  echo Streamlit or pandas is not installed. Run:  python -m pip install streamlit pandas
  pause
  exit /b 1
)
%PY% -m streamlit run app.py --browser.gatherUsageStats false --server.headless false --server.address localhost
pause
