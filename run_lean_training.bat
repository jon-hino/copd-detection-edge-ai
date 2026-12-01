@echo off
cd /d C:\Users\teamdev\copd-detection-edge-ai

"C:\Users\teamdev\miniconda3\envs\copd-decoder\python.exe" -u src\train.py --model lean --dataset icbhi --epochs 30 --batch_size 16 --run_name lean_icbhi > logs\lean_icbhi.log 2>&1

if errorlevel 1 exit /b 1

"C:\Users\teamdev\miniconda3\envs\copd-decoder\python.exe" -u src\train.py --model lean --dataset combined --epochs 30 --batch_size 16 --run_name lean_combined > logs\lean_combined.log 2>&1

exit /b %errorlevel%
