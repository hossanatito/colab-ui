@echo off
rem Colab-Ollama Bridge launcher.
rem   run_windows.bat              install/update what's needed, then start the app (no console window)
rem   run_windows.bat --console    start with this console window, showing the log (for troubleshooting);
rem                                other options follow it, e.g. --console --headless
rem   run_windows.bat --setup-only install/update only
setlocal
cd /d "%~dp0"
set "UV_VERSION=0.11.32"

where uv >nul 2>nul
if not errorlevel 1 goto have_uv
rem uv may be installed but not on PATH yet (PATH updates only reach new windows)
set "PATH=%USERPROFILE%\.local\bin;%LOCALAPPDATA%\Microsoft\WinGet\Links;%PATH%"
where uv >nul 2>nul
if not errorlevel 1 goto have_uv

echo Installing uv, the tool that sets up Python for this app...
winget install --id astral-sh.uv -e --accept-source-agreements --accept-package-agreements
where uv >nul 2>nul
if not errorlevel 1 goto have_uv
echo winget didn't work; using uv's official installer (version %UV_VERSION%)...
powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/%UV_VERSION%/install.ps1 | iex"
where uv >nul 2>nul
if errorlevel 1 (
    echo.
    echo Could not install uv. Install it from https://docs.astral.sh/uv/ and run this again.
    pause
    exit /b 1
)

:have_uv
if not exist ".venv\Scripts\pythonw.exe" echo First run: downloading Python and the app's libraries. This takes a few minutes...
uv sync --frozen --no-dev --quiet
if errorlevel 1 (
    echo.
    echo Setup failed. See the messages above.
    pause
    exit /b 1
)

if /i "%~1"=="--setup-only" exit /b 0
if /i "%~1"=="--console" goto console
rem pythonw: no console window. The tray icon and the browser show the app.
start "" ".venv\Scripts\pythonw.exe" -m colab_bridge %*
exit /b 0

:console
rem %* ignores shift, so collect the arguments after --console one by one.
set "CB_ARGS="
:console_args
shift
if "%~1"=="" goto console_run
set CB_ARGS=%CB_ARGS% %1
goto console_args
:console_run
".venv\Scripts\python.exe" -m colab_bridge%CB_ARGS%
exit /b %errorlevel%
