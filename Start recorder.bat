@echo off
REM Double-click to start the recorder. Keep this window open while recording; close it to stop.
title T-Edge recorder
cd /d "%~dp0"
if not "%~1"=="" goto start
REM Already running: only open the page again.
curl -s -f -o nul --max-time 2 http://127.0.0.1:8770/api/list && (start "" http://127.0.0.1:8770/sign_recorder.html & exit /b)
:start
set "PY=python"
where python >nul 2>nul || set "PY=py -3"
%PY% tools\sign_server.py %*
echo.
echo The recorder has stopped.
pause
