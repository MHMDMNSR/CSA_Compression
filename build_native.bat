@echo off
setlocal
REM ==================================================================
REM  Build the C++ speed-up module (cscompress\_csa_native.*.pyd)
REM  Needs: Python with pip, and "Microsoft C++ Build Tools"
REM  (https://visualstudio.microsoft.com/visual-cpp-build-tools/ -> Desktop development with C++)
REM  Run it from the project folder (double-click is fine).
REM ==================================================================
cd /d "%~dp0"
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"

echo Installing build tools (pybind11, setuptools)...
%PY% -m pip install --upgrade pybind11 setuptools wheel
if errorlevel 1 goto :fail

echo Compiling native\csa_native.cpp ...
%PY% setup_native.py build_ext --inplace
if errorlevel 1 goto :fail

echo Checking the module against the NumPy versions...
%PY% tests\test_native.py
if errorlevel 1 goto :fail

echo.
echo Done. The C++ module is in the cscompress folder and is used automatically.
pause
exit /b 0

:fail
echo.
echo BUILD FAILED. Most common cause: the C++ compiler is missing.
echo Install "Microsoft C++ Build Tools" with "Desktop development with C++", then run this again.
echo The program still works without the module (it uses NumPy instead).
pause
exit /b 1
