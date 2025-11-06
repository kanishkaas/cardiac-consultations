@echo off
echo Creating Python 3.10 virtual environment...

REM Use Python 3.10 to create the environment
py -3.10 -m venv venv310

IF EXIST "venv310\Scripts\activate.bat" (
    echo Activating virtual environment...
    call venv310\Scripts\activate.bat

    echo Installing compatible dependencies...
    pip install streamlit==0.73.0 pandas==1.0.5 numpy==1.17.3 scikit-learn==0.24.2 matplotlib seaborn

    echo Starting the Streamlit app...
    streamlit run app.py
) ELSE (
    echo Failed to create virtual environment. Make sure Python 3.10 is installed and added to PATH.
)
pause
