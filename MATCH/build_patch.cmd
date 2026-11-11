@echo off
setlocal
for %%I in ("%~dp0..") do set "ROOT=%%~fI"
if not defined SOKURL_VSDEV set "SOKURL_VSDEV=T:\VisualStudio\Common7\Tools\VsDevCmd.bat"
if not defined SOKURL_CMAKE set "SOKURL_CMAKE=T:\VisualStudio\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
if not defined SOKURL_MATCH_BUILD_DIR set "SOKURL_MATCH_BUILD_DIR=%TEMP%\SokuRL-MATCH-Win32"
if "%~1"=="" (set "LOADER=%ROOT%\th123_jp\d3d9.dll") else (set "LOADER=%~f1")
set "PYTHON=%ROOT%\.venv\Scripts\python.exe"
if not exist "%PYTHON%" set "PYTHON=%ROOT%\.venv\python.exe"
call "%SOKURL_VSDEV%" -arch=x86 -host_arch=x64
if errorlevel 1 exit /b 1
"%SOKURL_CMAKE%" -S "%ROOT%\platform\native\SokuRLBridge" -B "%SOKURL_MATCH_BUILD_DIR%" -A Win32
if errorlevel 1 exit /b 1
"%SOKURL_CMAKE%" --build "%SOKURL_MATCH_BUILD_DIR%" --config Release --parallel 4
if errorlevel 1 exit /b 1
"%PYTHON%" -B -X utf8 "%~dp0launch.py" --install-patch "%SOKURL_MATCH_BUILD_DIR%\Release\SokuRLBridge.dll" "%LOADER%"
exit /b %errorlevel%
