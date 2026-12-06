@echo off
chcp 65001 > nul
rem フォワードテストを1回実行し、結果を forward\run.log に追記する (タスク スケジューラからの定期実行用)
rem 終わったら結果を画面右下に 5 秒だけ通知する (notify_forward.ps1)
cd /d "%~dp0"
echo ==== %date% %time% ==== >> forward\run.log
".venv\Scripts\python.exe" -W ignore forward.py >> forward\run.log 2>&1
set RC=%ERRORLEVEL%
powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File "%~dp0notify_forward.ps1" -ExitCode %RC%
exit /b %RC%
