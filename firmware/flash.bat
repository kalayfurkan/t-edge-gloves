@echo off
REM Builds GloveStream, uploads it to the board, writes the board's first 8 seconds of output to flash_log.txt.
REM Usage: double-click (default COM6) or: FLASH.bat COM7
REM First CLOSE flex_diag / flex_ohm / a recorder page connected over USB / Arduino Serial Monitor.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0flash_and_check.ps1" %*
pause
