@echo off
setlocal EnableExtensions EnableDelayedExpansion
REM ==================================================================
REM  CSA Compressor - install (command-line version)
REM  Creates .venv and installs the packages. Log: setup_log.txt
REM
REM  Needs the STANDARD Python (3.10 - 3.14). The "free-threaded" Python
REM  (python3.14t, no GIL) cannot be used: OpenCV has no package for it,
REM  so pip tries to compile OpenCV from source and fails.
REM ==================================================================
cd /d "%~dp0"
set "LOG=%~dp0setup_log.txt"
echo CSA Compressor setup %DATE% %TIME% > "%LOG%"

if not exist "csa_cli.py" (
  echo This file must be run from the extracted project folder, not from inside the zip.
  pause & exit /b 1
)

REM ---- 1. find a standard (not free-threaded) Python ------------------
set "CHECK=import sys, sysconfig; sys.exit(1 if sysconfig.get_config_var('Py_GIL_DISABLED') else 0)"
set "PY="
for %%V in (3.13 3.12 3.14 3.11 3.10) do (
  if not defined PY (
    py -%%V -c "!CHECK!" >nul 2>nul
    if !errorlevel! equ 0 set "PY=py -%%V"
  )
)
if not defined PY (
  python -c "!CHECK!" >nul 2>nul
  if !errorlevel! equ 0 set "PY=python"
)
if not defined PY goto :nopython
echo Using: %PY%
%PY% -c "import sys; print('Python', sys.version)"
%PY% -c "import sys; print('Python', sys.version)" >> "%LOG%" 2>&1

REM ---- 2. virtual environment (re-made if it is free-threaded) ---------
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -c "!CHECK!" >nul 2>nul
  if !errorlevel! neq 0 (
    echo The existing .venv uses the free-threaded Python - removing it...
    rmdir /s /q ".venv"
  )
)
if not exist ".venv\Scripts\python.exe" (
  echo Creating the virtual environment .venv ...
  %PY% -m venv .venv >> "%LOG%" 2>&1 || goto :fail
)

REM ---- 3. packages: ready-made wheels only (never compile OpenCV) ------
echo Installing packages (first run takes a minute)...
".venv\Scripts\python.exe" -m pip install --upgrade pip >> "%LOG%" 2>&1
".venv\Scripts\python.exe" -m pip install --only-binary=numpy,opencv-python-headless -r requirements.txt >> "%LOG%" 2>&1 || goto :fail

echo.
echo Installed. Optional next step for speed: build_native.bat
echo.
echo Try it:
echo   .venv\Scripts\activate
echo   python csa_cli.py --help
echo.
".venv\Scripts\python.exe" csa_cli.py --help
pause
exit /b 0

:nopython
echo.
echo No standard Python 3.10 - 3.14 was found.
echo The free-threaded Python (3.14t) does NOT work: OpenCV has no package for it.
echo Install the normal Python 3.13 (64-bit) from https://www.python.org/downloads/
echo and tick "Add python.exe to PATH". Do NOT choose the free-threaded option. Then run this again.
pause
exit /b 1

:fail
echo.
echo SETUP FAILED - see the last lines of setup_log.txt
pause
exit /b 1
