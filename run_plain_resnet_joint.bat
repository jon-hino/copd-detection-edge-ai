@echo off
rem Plain ResNet18 (resnet_combined): the joint compression methods not yet run,
rem so it can be compared with the distilled ResNet18 on every method.
rem
rem     run_plain_resnet_joint.bat          full run
rem     run_plain_resnet_joint.bat smoke    tiny end-to-end test (outputs in _smoke folders)
rem
rem Runs hybrid, GETA INT8 and GETA mixed, then rebuilds the tables in
rem results\compression_resnet_combined\ and results\robustness\. The existing
rem INT8 and prune 0/30/50/70 results are kept.
rem
rem Each stage logs to logs\plain_joint_<stage>.log. A failed stage does not stop
rem the run. The last step writes results\compression_resnet_combined\DONE.txt
rem listing every stage as PASSED or FAILED (7 stage lines in a full run).
setlocal EnableDelayedExpansion
cd /d C:\Users\teamdev\copd-detection-edge-ai

set "PYTHONIOENCODING=utf-8"
set "COMPRESSION_MODEL=resnet"
set "COMPRESSION_RUN=resnet_combined"
set "COMPRESSION_OUT="
set "MAIN=C:\Users\teamdev\miniconda3\envs\copd-decoder"
set "GETA=C:\Users\teamdev\miniconda3\envs\copd-geta"
set "BASEPATH=%PATH%"

set "OUT=results\compression_resnet_combined"
set "SMOKE="
set "LOGTAG=plain_joint"
if /i "%~1"=="smoke" (
    set "OUT=results\compression_resnet_combined\_smoke"
    set "SMOKE= --smoke"
    set "LOGTAG=plain_joint_smoke"
)
if not exist logs mkdir logs
if not exist "%OUT%" mkdir "%OUT%"
set "DONE=%OUT%\DONE.txt"
set "TMP_DONE=%OUT%\DONE.tmp"
if exist "%DONE%" del "%DONE%"
echo Plain ResNet18 joint-compression run started %DATE% %TIME% > "%TMP_DONE%"
set /a NFAIL=0

call :run hybrid        "%MAIN%" "src\compression\run_hybrid_resnet.py%SMOKE%"
call :run geta_int8     "%GETA%" "src\compression\run_geta_resnet.py --config int8%SMOKE%"
call :run geta_mixed    "%GETA%" "src\compression\run_geta_resnet.py --config mixed%SMOKE%"
call :run geta_finalize "%MAIN%" "src\compression\geta_finalize_resnet.py%SMOKE%"
call :run deploy_prep   "%MAIN%" "src\compression\deploy_prep_resnet.py%SMOKE%"
call :run summary       "%MAIN%" "src\compression\summarize_resnet.py --tables-only%SMOKE%"
set "COMPRESSION_RUN="
if not defined SMOKE call :run robustness_tables "%MAIN%" "src\robustness_summary.py"

echo Finished %DATE% %TIME%, %NFAIL% stage(s) failed >> "%TMP_DONE%"
move /y "%TMP_DONE%" "%DONE%" > nul
echo.
type "%DONE%"
endlocal
exit /b 0

rem ---- :run <stage> <env dir> "<script and args>" --------------------------------
:run
set "PATH=%~2\Library\bin;%BASEPATH%"
set "LOG=logs\%LOGTAG%_%~1.log"
echo [%TIME%] %~1 ...
"%~2\python.exe" -u %~3 > "%LOG%" 2>&1
if errorlevel 1 (
    echo %~1 FAILED %LOG% >> "%TMP_DONE%"
    set /a NFAIL+=1
    echo            FAILED, see %LOG%
) else (
    echo %~1 PASSED %LOG% >> "%TMP_DONE%"
)
exit /b 0
