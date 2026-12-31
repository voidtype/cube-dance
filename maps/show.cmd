@echo off
rem The full show on the real cube: S/PDIF music in, Traktor F1, mapped lights. Extra options pass through, e.g. --led-brightness 1
cd /d "%~dp0.."
.venv\Scripts\python.exe maps\run_spdif.py --sacn 192.168.0.10 --sacn-universe-offset 1 --led-brightness 0.6 %*
