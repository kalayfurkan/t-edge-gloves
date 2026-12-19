@echo off
REM GloveStream'i derler, karta yukler, kartin ilk 8 saniyelik ciktisini flash_log.txt'ye yazar.
REM Kullanim: cift tikla (varsayilan COM6) ya da: FLASH.bat COM7
REM Once glove_recorder / flex_diag / hand_twin / Arduino Serial Monitor KAPALI olmali.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0flash_and_check.ps1" %*
pause
