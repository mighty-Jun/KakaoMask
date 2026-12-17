@echo off
rem 단일 exe 빌드: dist\KakaoMask.exe   (먼저 pip install pyinstaller)
cd /d "%~dp0"
python -m PyInstaller --noconfirm --clean --onefile --windowed ^
  --name KakaoMask ^
  --icon "%~dp0src\assets\kakaomask.ico" ^
  --add-data "%~dp0src\assets\kakaomask.ico;assets" ^
  --collect-all windows_capture ^
  --specpath build --workpath build\work --distpath dist ^
  src\client.py
if errorlevel 1 pause
