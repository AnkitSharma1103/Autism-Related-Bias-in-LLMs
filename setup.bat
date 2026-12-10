@echo off
if not exist "data\transcripts" mkdir "data\transcripts"
if not exist "charts" mkdir "charts"
if not exist "venv" python -m venv venv
venv\Scripts\python.exe -m pip install --upgrade pip
venv\Scripts\pip.exe install -r requirements.txt
if not exist ".env" if exist ".env.example" copy .env.example .env >nul
echo Setup Complete! Add your API keys in .env
pause