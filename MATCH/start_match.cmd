@echo off
setlocal
chcp 65001 >nul
pushd "%~dp0.."
if not exist ".venv\python.exe" (
    echo ERROR: project Python not found: "%CD%\.venv\python.exe"
    popd
    pause
    exit /b 1
)
".venv\python.exe" -B -X utf8 "%~dp0launch.py" --config "%~dp0config.toml" %*
set "MATCH_EXIT=%ERRORLEVEL%"
popd
if not "%MATCH_EXIT%"=="0" (
    echo Match stopped with exit code %MATCH_EXIT%. Check MATCH\config.toml and the displayed error.
    if /i not "%~1"=="--check" pause
)
exit /b %MATCH_EXIT%
