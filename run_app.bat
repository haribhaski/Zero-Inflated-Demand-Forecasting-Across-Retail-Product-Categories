@echo off
echo Installing dependencies...
pip install streamlit pandas numpy matplotlib plotly statsmodels pmdarima xgboost scikit-learn scipy
echo.
echo Starting M5 Forecasting Dashboard...
python -m streamlit run app.py --server.port 8501
pause
