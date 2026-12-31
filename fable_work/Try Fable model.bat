@echo off
REM Double-click to try Fable's model with the glove, or to look at the recordings with its guesses. Nothing is saved.
REM Keep this window open while using the page; close it to stop.
title T-Edge: try Fable's model
cd /d "%~dp0"
if not "%~1"=="" goto start
REM Already running: only open the page again.
curl -s -f -o nul --max-time 2 http://127.0.0.1:8771/api/list || goto start
start "" http://127.0.0.1:8771/sign_recorder.html
exit /b
:start
set "PY=python"
where python >nul 2>nul || set "PY=py -3"
%PY% tools\sign_server.py %*
echo.
echo The page has stopped.
pause
