@echo off
rem Launch BCI Home TWO-LEVEL MENU mode (Radio / Devices) with the keyboard (hold SPACE = "counting").
rem If Tk cannot find its library, set TCL_LIBRARY and TK_LIBRARY to the tcl folder of your Python 3.10 install.
cd /d "%~dp0"
python bci_home.py --source keyboard --menu
pause
