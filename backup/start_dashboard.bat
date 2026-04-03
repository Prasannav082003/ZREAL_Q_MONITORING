@echo off
:: Kill any existing Node processes
taskkill /F /IM node.exe /T 2>NUL

cd /d "%~dp0dashboard"
echo Starting Dashboard on NEW PORT 4458 (Bypassing Cache)...
echo Please wait for "Local: http://localhost:4458/" to appear.
npm run dev -- --host
pause
