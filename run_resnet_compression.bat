@echo off
rem ResNet18 compression benchmark: every training / conversion stage in sequence.
rem
rem     run_resnet_compression.bat          full run
rem     run_resnet_compression.bat smoke    tiny end-to-end test (outputs in _smoke\)
rem
rem Each stage logs to logs\resnet_comp_<stage>.log. A failed stage does not stop
rem the run. The last step writes results\compression_resnet\DONE.txt listing
rem every stage as PASSED or FAILED with its log path.
setlocal EnableDelayedExpansion
cd /d C:\Users\teamdev\copd-detection-edge-ai

set "PYTHONIOENCODING=utf-8"
set "COMPRESSION_MODEL=resnet"
set "MAIN=C:\Users\teamdev\miniconda3\envs\copd-decoder"
set "GETA=C:\Users\teamdev\miniconda3\envs\copd-geta"
set "BASEPATH=%PATH%"

set "OUT=results\compression_resnet"
set "SMOKE="
set "LOGTAG=resnet_comp"
if /i "%~1"=="smoke" (
    set "OUT=results\compression_resnet\_smoke"
    set "SMOKE= --smoke"
    set "LOGTAG=resnet_comp_smoke"
)
if not exist logs mkdir logs
if not exist "%OUT%" mkdir "%OUT%"
set "DONE=%OUT%\DONE.txt"
set "TMP_DONE=%OUT%\DONE.tmp"
if exist "%DONE%" del "%DONE%"
echo ResNet18 compression run started %DATE% %TIME% > "%TMP_DONE%"
set /a NFAIL=0

rem ---- copd-decoder env --------------------------------------------------------
call :run ptq          "%MAIN%" "src\compression\run_ptq.py"
call :run prune0       "%MAIN%" "src\compression\run_prune_resnet.py --ratios 0.0"
call :run prune30      "%MAIN%" "src\compression\run_prune_resnet.py --ratios 0.3"
call :run prune50      "%MAIN%" "src\compression\run_prune_resnet.py --ratios 0.5"
call :run prune70      "%MAIN%" "src\compression\run_prune_resnet.py --ratios 0.7"
call :run hybrid       "%MAIN%" "src\compression\run_hybrid_resnet.py"
rem ---- copd-geta env (GETA needs torch 2.3) ------------------------------------
call :run geta_int8    "%GETA%" "src\compression\run_geta_resnet.py --config int8"
call :run geta_mixed   "%GETA%" "src\compression\run_geta_resnet.py --config mixed"
rem ---- copd-decoder env --------------------------------------------------------
call :run geta_finalize "%MAIN%" "src\compression\geta_finalize_resnet.py"
call :run deploy_prep  "%MAIN%" "src\compression\deploy_prep_resnet.py"

echo Finished %DATE% %TIME%, %NFAIL% stage(s) failed >> "%TMP_DONE%"
move /y "%TMP_DONE%" "%DONE%" > nul
echo.
type "%DONE%"
endlocal
exit /b 0

rem ---- :run <stage> <env dir> "<script and args>" ------------------------------
:run
set "PATH=%~2\Library\bin;%BASEPATH%"
set "LOG=logs\%LOGTAG%_%~1.log"
echo [%TIME%] %~1 ...
"%~2\python.exe" -u %~3%SMOKE% > "%LOG%" 2>&1
if errorlevel 1 (
    echo %~1 FAILED %LOG% >> "%TMP_DONE%"
    set /a NFAIL+=1
    echo            FAILED, see %LOG%
) else (
    echo %~1 PASSED %LOG% >> "%TMP_DONE%"
)
exit /b 0
