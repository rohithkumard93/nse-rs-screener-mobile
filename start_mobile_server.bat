@echo off
title NSE RS Screener Mobile (Port 5000)
cd /d "%~dp0"
set PYTHONPATH=%~dp0
echo ====================================================
echo   NSE RS Screener Mobile - UI + API on Port 5000
echo   Open http://localhost:5000 or http://YOUR_PC_IP:5000
echo ====================================================
python app.py
pause