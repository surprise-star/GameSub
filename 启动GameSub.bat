@echo off
rem GameSub launcher - double-click to open the GUI (P6a-lite preview).
rem Uses pythonw.exe so no console window is left open.
rem If the app fails to start, check data\logs\gamesub.log
cd /d "%~dp0"

if not exist ".venv\Scripts\pythonw.exe" (
    echo [ERROR] .venv\Scripts\pythonw.exe not found.
    echo The virtualenv may have been deleted - see PROGRESS.md env notes.
    pause
    exit /b 1
)

start "" ".venv\Scripts\pythonw.exe" -m gamesub --gui %*
exit /b 0
