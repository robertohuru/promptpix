@echo off
rem Runs promptpix.py with the project's .venv, from any folder:
rem   promptpix "remove watermarks"     (add this folder to PATH to use it
rem   promptpix init                     anywhere; in PowerShell here: .\promptpix)
"%~dp0.venv\Scripts\python.exe" "%~dp0promptpix.py" %*
