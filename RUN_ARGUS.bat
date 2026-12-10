@echo off
setlocal
cd /d "%~dp0"
title ARGUS
echo ==========================================
echo             ARGUS
echo      VISUAL SOCIAL TRANSLATOR
echo ==========================================
echo.
echo No packages are being installed.
echo Python is used only as a local web server.
echo.
set "PY="
where py >nul 2>nul && set "PY=py"
if not defined PY (
  where python >nul 2>nul && set "PY=python"
)
if not defined PY (
  echo Python was not found.
  echo Open this folder with VS Code Live Server instead.
  pause
  exit /b 1
)
start "" "http://localhost:8765/index.html"
%PY% -m http.server 8765
endlocal
