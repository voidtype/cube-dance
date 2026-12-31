@echo off
rem Maja's pink and white ceremony picture on the real cube. It stays still and plays no sound.
rem DON'T start this while another Cube Dance is open: both would send to the same lights.
cd /d "%~dp0.."
.venv\Scripts\python.exe -m cube_dance --program wedding\pink_and_white.py --mute --map-config maps\all-corners.toml --sacn 192.168.0.10 --sacn-universe-offset 1 --led-brightness 0.6 %*
