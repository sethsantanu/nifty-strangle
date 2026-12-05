@echo off
REM Starts the Nifty strangle planner on this PC and opens it in your browser.
cd /d "%~dp0"
python -m streamlit run app.py --server.port 8501 --server.address 127.0.0.1
