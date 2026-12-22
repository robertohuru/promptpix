@echo off
rem Runs imagetool.py with the project's .venv, from any folder:
rem   imagetool "remove watermarks"     (add this folder to PATH to use it
rem   imagetool init                     anywhere; in PowerShell here: .\imagetool)
"%~dp0.venv\Scripts\python.exe" "%~dp0imagetool.py" %*
