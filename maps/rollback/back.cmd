@echo off
rem Go back to the version that ran from 20:33 on 30 Dec 2026. Close Cube Dance first, then run this.
cd /d "%~dp0..\.."
copy /y maps\rollback\before\app.py cube_dance\app.py >nul || exit /b 1
copy /y maps\rollback\before\dj_link.py cube_dance\dj_link.py >nul || exit /b 1
copy /y maps\rollback\before\stall_log.py maps\stall_log.py >nul || exit /b 1
echo Back on the earlier version. Starting the show.
if "%1"=="--copy-only" exit /b 0
call maps\show_stall_log.cmd --dj-link-udp --dj-link-announce
