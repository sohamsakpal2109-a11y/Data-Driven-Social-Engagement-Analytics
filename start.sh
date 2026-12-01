#!/usr/bin/env bash
# One-click launcher for Mac/Linux
set -e
[ -d venv ] || python3 -m venv venv
source venv/bin/activate
python -m pip install -q -r requirements.txt
python run_pipeline.py
python -m streamlit run app/dashboard.py
