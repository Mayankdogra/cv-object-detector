@echo off
title Computer Vision Object Detector
cd /d "C:\Users\MAYANK DOGRA\OneDrive\Desktop\cv-object-detector"
echo ----------------------------------------------------
echo  Starting Computer Vision Object Detector...
echo  Please wait ~10 seconds for AI models to load.
echo ----------------------------------------------------
echo.
echo Launching web browser at http://localhost:8000...
start "" "http://localhost:8000"
echo.
.\.venv\Scripts\python.exe -m app.main
pause
