@echo off
setlocal
cd /d "%~dp0"
set "PLANNER_PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%PLANNER_PYTHON%" (
  echo Creating the local Python environment...
  python -m venv .venv
  if errorlevel 1 goto failed
)
"%PLANNER_PYTHON%" -c "import streamlit, numpy, pandas, scipy, plotly, pypdf" >nul 2>&1
if errorlevel 1 (
  echo Installing SupplyShield dependencies from requirements.txt...
  "%PLANNER_PYTHON%" -m pip install -r requirements.txt
  if errorlevel 1 goto failed
)
echo Starting SupplyShield in your browser...
"%PLANNER_PYTHON%" -m streamlit run app.py
if errorlevel 1 goto failed
exit /b 0
:failed
echo.
echo SupplyShield could not start. Check that Python is installed and that dependencies can be downloaded.
pause
exit /b 1
