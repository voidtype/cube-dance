@echo off
rem NOT IN USE until agreed. The same show as show.cmd, plus a log of stalls in maps\stalls.log
cd /d "%~dp0.."
.venv\Scripts\python.exe maps\stall_log.py --sacn 192.168.0.10 --sacn-universe-offset 1 --led-brightness 0.6 %*
