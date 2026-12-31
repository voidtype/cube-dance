@echo off
rem Test mode: Simple CDJ playing the rekordbox USB, and Cube Dance following it on the real cube, with the F1.
rem It mixes by itself: press A in Simple CDJ to stop that and mix yourself. Close both windows to finish.
cd /d "%~dp0.."
start "Cube Dance" /b .venv\Scripts\python.exe -m cube_dance --cdj --map-config maps\all-corners.toml --sacn 192.168.0.10 --sacn-universe-offset 1 --led-brightness 0.6
.venv\Scripts\python.exe -m cube_dance.cdj_app --usb --automix %*
