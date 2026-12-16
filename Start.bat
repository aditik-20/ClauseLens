@echo off
setlocal
cd /d "%~dp0"
where ollama >nul 2>nul
if errorlevel 1 set "PATH=%LOCALAPPDATA%\Programs\Ollama;%PATH%"
where ollama >nul 2>nul
if errorlevel 1 (
 echo Install Ollama for Windows from https://ollama.com/download/windows then reopen this file.
 goto fail
)
if not exist ".venv\Scripts\python.exe" (
 py -3.11 -m venv .venv
 if errorlevel 1 (
 echo Please install Python 3.11 x64 with the Python launcher.
 goto fail
 )
)
set "PY=.venv\Scripts\python.exe"
if not exist ".venv\ready.txt" (
 "%PY%" -m pip install torch --index-url https://download.pytorch.org/whl/cpu
 if errorlevel 1 goto fail
 "%PY%" -m pip install -r requirements.txt
 if errorlevel 1 goto fail
 "%PY%" -c "import streamlit, sentence_transformers, faiss, pymupdf"
 if errorlevel 1 goto fail
 echo installed>.venv\ready.txt
)
ollama list >nul 2>&1
if errorlevel 1 (
 start "ClauseLens local model" /min ollama serve
 timeout /t 5 /nobreak >nul
)
ollama show qwen2.5:3b-instruct-q4_K_M >nul 2>&1
if errorlevel 1 (
 ollama pull qwen2.5:3b-instruct-q4_K_M
 if errorlevel 1 goto fail
)
"%PY%" -m streamlit run app.py --server.address 127.0.0.1
if errorlevel 1 goto fail
exit /b 0
:fail
echo Setup could not finish. Check the message above and see README.txt.
pause
exit /b 1
