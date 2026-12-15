@echo off
setlocal EnableExtensions
REM ==================================================================
REM  Run the testing CLI on YOUR dataset (nothing is generated).
REM
REM    run_tests.bat  DATA_FOLDER  KB [KB ...]
REM    run_tests.bat  D:\my_dataset  128 256 512
REM
REM  DATA_FOLDER holds images\  gt\  meta.csv   (see README.md)
REM  Results: results\  (grid.csv, tables.md, summary.json, figures\)
REM  Needs: setup.bat run first, and Tesseract installed.
REM ==================================================================
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" ( echo Run setup.bat first. & pause & exit /b 1 )
if "%~2"=="" (
  echo Usage: run_tests.bat DATA_FOLDER KB [KB ...]
  echo Example: run_tests.bat D:\my_dataset 128 256 512
  pause & exit /b 1
)
set "DATA=%~1"
shift
set "BUDGETS="
:next
if "%~1"=="" goto :go
set "BUDGETS=%BUDGETS% %~1"
shift
goto :next
:go
echo [1/2] Installing the analysis packages
"%PY%" -m pip install --only-binary=:all: -r requirements-experiments.txt > experiments_log.txt 2>&1 || ( echo FAILED - see experiments_log.txt & pause & exit /b 1 )
echo [2/2] csa_test.py all  (the long step: compression + OCR of every candidate)
"%PY%" csa_test.py all --data "%DATA%" --budgets%BUDGETS% --out results --workers %NUMBER_OF_PROCESSORS%
if errorlevel 1 ( echo FAILED & pause & exit /b 1 )
echo.
echo Done. See results\tables.md, results\summary.json and results\figures\
pause
