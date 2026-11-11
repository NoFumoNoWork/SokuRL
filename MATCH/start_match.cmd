@echo off
setlocal
set "MATCH_DIR=%~dp0"
set "PYTHON=%MATCH_DIR%runtime\python\python.exe"
if exist "%MATCH_DIR%runtime" goto checkpython
set "PYTHON=%MATCH_DIR%..\.venv\Scripts\python.exe"
if not exist "%PYTHON%" set "PYTHON=%MATCH_DIR%..\.venv\python.exe"
:checkpython
if not exist "%PYTHON%" (
    echo ERROR: MATCH runtime is missing. Extract the complete MATCH portable package.
    pause
    exit /b 1
)
if not "%~1"=="" goto cli
for %%I in ("%PYTHON%") do set "PYTHONW=%%~dpIpythonw.exe"
if exist "%PYTHONW%" (
    start "SokuRL MATCH Launcher" "%PYTHONW%" -B -X utf8 "%MATCH_DIR%launch.py"
) else (
    "%PYTHON%" -B -X utf8 "%MATCH_DIR%launch.py"
)
exit /b %errorlevel%

:cli
"%PYTHON%" -B -X utf8 "%MATCH_DIR%launch.py" %*
exit /b %errorlevel%
