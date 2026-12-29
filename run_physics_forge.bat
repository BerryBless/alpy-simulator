@echo off
setlocal
cd /d "%~dp0"
if exist "target\release\physics-forge-studio.exe" (
    start "" "target\release\physics-forge-studio.exe" %*
) else (
    echo Release binary not built yet. Running cargo build --release...
    cargo build --release --bin physics-forge-studio
    if errorlevel 1 exit /b 1
    start "" "target\release\physics-forge-studio.exe" %*
)
