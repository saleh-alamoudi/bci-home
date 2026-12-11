@echo off
rem BCI Home - TWO-LEVEL MENU mode (Radio / Devices, then 3 options) with the real headset. Needs internet.
rem BEFORE: EmotivPRO open, EPOC X connected, LSL outlet ON.
rem Usage: run_menu_headset.bat [SUBJECT]   (default S01 - uses live_model_<SUBJECT>.joblib made by live_train.py)
rem Run from a terminal where 'python' is the environment with the requirements installed.
set "SUBJ=%~1"
if "%SUBJ%"=="" set "SUBJ=S01"
rem If Tk cannot find its library, set TCL_LIBRARY and TK_LIBRARY to the tcl folder of your Python 3.10 install.
cd /d "%~dp0"
start "BCI decoder - live_bci %SUBJ%" python "%~dp0..\live_bci.py" --subject %SUBJ% --mode toggle --publish-p --minutes 60
echo Decoder starting in its own window. Waiting 15 s for its buffer to fill...
timeout /t 15 /nobreak >nul
python bci_home.py --source lsl --menu
pause
