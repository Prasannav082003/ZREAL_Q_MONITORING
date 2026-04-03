@echo off
cd /d "%~dp0"
title Monitor Backend - Auto Restart
color 0B

:START
echo.
echo ==========================================
echo Starting Monitor Backend on Port 4456
echo Time: %date% %time%
echo ==========================================

python monitor_server.py

echo.
echo ==========================================
echo ❌ Monitor Backend Stopped!
echo Restarting in 5 seconds...
echo ==========================================

timeout /t 5 > nul
goto START
