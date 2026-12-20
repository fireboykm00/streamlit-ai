@echo off
cd /d "%~dp0"
where uv >nul 2>nul
if errorlevel 1 (
  echo uv is required. Install it from https://docs.astral.sh/uv/ or run bootstrap.ps1
  pause
  exit /b 1
)
uv run streamlit run app.py
