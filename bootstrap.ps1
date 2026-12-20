# One-command setup for Windows. Installs uv if needed, syncs the locked
# environment (Python 3.11 is provisioned automatically) and starts the app.
# Pass -SetupOnly to stop before launching Streamlit.
param([switch]$SetupOnly)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    if (Test-Path "$env:USERPROFILE\.local\bin\uv.exe") {
        $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
    } else {
        Write-Host "uv not found; installing it..."
        irm https://astral.sh/uv/install.ps1 | iex
        $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
    }
}

uv sync

if ($SetupOnly) {
    Write-Host "Setup complete. Start with: uv run streamlit run app.py"
    exit 0
}
uv run streamlit run app.py
