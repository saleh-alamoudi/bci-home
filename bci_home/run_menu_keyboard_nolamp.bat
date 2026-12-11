@echo off
rem BCI Home - TWO-LEVEL MENU with the keyboard (hold SPACE = "counting"), WITHOUT the Shelly lamp and the Telegram alert.
rem The Light and Alert tiles are virtual only; no hotspot, relay or Telegram bot needed.
rem If Tk cannot find its library, set TCL_LIBRARY and TK_LIBRARY to the tcl folder of your Python 3.10 install.
cd /d "%~dp0"
python bci_home.py --source keyboard --menu --no-lamp --no-alert
pause
