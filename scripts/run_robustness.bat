@echo off
rem Robustness runs for the distilled ResNet18: every stage in sequence.
rem
rem     run_robustness.bat          full run
rem     run_robustness.bat smoke    tiny end-to-end test (outputs in _smoke folders / *_smoke runs)
rem
rem   1. distilled ResNet18: the compression methods not yet run
rem      (FP32 + INT8 PTQ, fine-tune-only control, hybrid, GETA INT8, GETA mixed)
rem   2. plain ResNet18 (resnet_combined): INT8 PTQ and prune 0/30/50/70, same recipe
rem   3. training seeds 0-3, plain and distilled, on the original seed-42 split
rem   4. leave-one-dataset-out: AST teacher, plain ResNet18, distilled ResNet18
rem   5. tables in results\robustness\
rem
rem Each stage logs to logs\robust_<stage>.log. A failed stage does not stop the
rem run. The last step writes results\robustness\DONE.txt listing every stage as
rem PASSED, FAILED or SKIPPED. Training stages whose run already has a
rem test_metrics.json are skipped, so the file can be re-run after a failure; a
rem run folder left without test_metrics.json is deleted and trained again.
setlocal EnableDelayedExpansion
cd /d "%~dp0.."

set "PYTHONIOENCODING=utf-8"
set "COMPRESSION_MODEL=resnet"
set "COMPRESSION_OUT="
set "MAIN=C:\Users\teamdev\miniconda3\envs\copd-decoder"
set "GETA=C:\Users\teamdev\miniconda3\envs\copd-geta"
set "BASEPATH=%PATH%"

set "OUT=results\robustness"
set "SMOKE="
set "SFX="
set "LOGTAG=robust"
set "SEEDS=0 1 2 3"
if /i "%~1"=="smoke" (
    set "OUT=results\robustness\_smoke"
    set "SMOKE= --smoke"
    set "SFX=_smoke"
    set "LOGTAG=robust_smoke"
    set "SEEDS=0"
)
if not exist logs mkdir logs
if not exist "%OUT%" mkdir "%OUT%"
set "DONE=%OUT%\DONE.txt"
set "TMP_DONE=%OUT%\DONE.tmp"
if exist "%DONE%" del "%DONE%"
echo Robustness run started %DATE% %TIME% > "%TMP_DONE%"
set /a NFAIL=0

rem ---- 1. distilled ResNet18: remaining compression methods ---------------------
set "COMPRESSION_RUN=resnet_distilled_combined"
call :run dist_ptq           "%MAIN%" "src\compression\run_ptq.py%SMOKE%"
call :run dist_prune0        "%MAIN%" "src\compression\run_prune_resnet.py --ratios 0.0%SMOKE%"
call :run dist_hybrid        "%MAIN%" "src\compression\run_hybrid_resnet.py%SMOKE%"
call :run dist_geta_int8     "%GETA%" "src\compression\run_geta_resnet.py --config int8%SMOKE%"
call :run dist_geta_mixed    "%GETA%" "src\compression\run_geta_resnet.py --config mixed%SMOKE%"
call :run dist_geta_finalize "%MAIN%" "src\compression\geta_finalize_resnet.py%SMOKE%"
call :run dist_deploy_prep   "%MAIN%" "src\compression\deploy_prep_resnet.py%SMOKE%"
call :run dist_summary       "%MAIN%" "src\compression\summarize_resnet.py --tables-only%SMOKE%"

rem ---- 2. plain ResNet18: same sequential recipe, for a like-for-like comparison -
set "COMPRESSION_RUN=resnet_combined"
call :run plain_ptq          "%MAIN%" "src\compression\run_ptq.py%SMOKE%"
call :run plain_prune0       "%MAIN%" "src\compression\run_prune_resnet.py --ratios 0.0%SMOKE%"
call :run plain_prune30      "%MAIN%" "src\compression\run_prune_resnet.py --ratios 0.3%SMOKE%"
call :run plain_prune50      "%MAIN%" "src\compression\run_prune_resnet.py --ratios 0.5%SMOKE%"
call :run plain_prune70      "%MAIN%" "src\compression\run_prune_resnet.py --ratios 0.7%SMOKE%"
call :run plain_summary      "%MAIN%" "src\compression\summarize_resnet.py --tables-only%SMOKE%"
set "COMPRESSION_RUN="

rem ---- 3. training seeds on the seed-42 split (teacher: ast_pretrained_combined) -
for %%S in (%SEEDS%) do (
    call :train   resnet_combined_s%%S%SFX% "src\training\train.py --model resnet --dataset combined --seed %%S --split_from ast_pretrained_combined"
    call :distill resnet_distilled_combined_s%%S%SFX% "--teacher_run ast_pretrained_combined --student resnet --seed %%S"
)

rem ---- 4. leave one dataset out: train on two datasets, test on the third --------
for %%H in (icbhi kauh sprsound) do (
    call :train   ast_pretrained_lodo_%%H%SFX% "src\training\train.py --model ast_pretrained --dataset combined --holdout_dataset %%H --batch_size 16 --lr 3e-05"
    call :train   resnet_lodo_%%H%SFX% "src\training\train.py --model resnet --dataset combined --holdout_dataset %%H"
    call :distill resnet_distilled_lodo_%%H%SFX% "--teacher_run ast_pretrained_lodo_%%H%SFX% --student resnet"
)

rem ---- 5. tables -----------------------------------------------------------------
call :run summary "%MAIN%" "src\analysis\robustness_summary.py%SMOKE%"

echo Finished %DATE% %TIME%, %NFAIL% stage(s) failed >> "%TMP_DONE%"
move /y "%TMP_DONE%" "%DONE%" > nul
echo.
type "%DONE%"
endlocal
exit /b 0

rem ---- :train <run name> "<script and args>" -------------------------------------
:train
if "%~1"=="" exit /b 1
call :fresh %~1
if errorlevel 1 exit /b 0
call :run %~1 "%MAIN%" "%~2 --run_name %~1%SMOKE%"
exit /b 0

rem ---- :distill <run name> "<distill.py args>" -----------------------------------
:distill
if "%~1"=="" exit /b 1
call :fresh %~1
if errorlevel 1 exit /b 0
call :run %~1 "%MAIN%" "src\training\distill.py %~2 --run_name %~1%SMOKE%"
if exist "results\%~1\best_model.pt" call :run %~1_eval "%MAIN%" "src\training\evaluate.py --run_name %~1"
exit /b 0

rem ---- :fresh <run name>: errorlevel 1 when the run is already finished ----------
:fresh
if defined SFX if exist "results\%~1" rmdir /s /q "results\%~1"
if exist "results\%~1\test_metrics.json" (
    echo %~1 SKIPPED already finished >> "%TMP_DONE%"
    echo [%TIME%] %~1 already finished, skipped
    exit /b 1
)
if exist "results\%~1" rmdir /s /q "results\%~1"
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
