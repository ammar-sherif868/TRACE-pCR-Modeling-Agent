@echo off
cd /d "%~dp0"
echo Starting TRACE-pCR Modeling Agent on http://localhost:7860 ...
start "" http://localhost:7860
python -m uvicorn api:app --host 127.0.0.1 --port 7860 --reload
pause
