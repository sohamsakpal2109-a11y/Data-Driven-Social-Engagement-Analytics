@echo off
REM One-click launcher for Windows: sets up, builds data, opens the dashboard.
if not exist venv ( python -m venv venv )
call venv\Scripts\activate
python -m pip install -q -r requirements.txt
python run_pipeline.py
python -m streamlit run app\dashboard.py
