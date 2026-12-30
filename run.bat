@echo off
rem Chay tron goi tren Windows: (1) tao .venv + cai thu vien (uv), (2) tai du lieu tu Drive (gdown), (3) chay pipeline.
rem Buoc da xong thi bo qua. Chay xong: in thu muc ket qua va mo results\index.html (hinh) trong trinh duyet.
rem Cach dung:
rem   run.bat                                  menu chon kich ban thuc nghiem KB1-KB4
rem   run.bat download                         chi tao moi truong + tai du lieu
rem   run.bat pipeline                         chay moi giai doan (python -m src.main)
rem   run.bat pipeline splits classification   chi chay cac giai doan chon (--stage)
setlocal
chcp 65001 >nul
cd /d "%~dp0"

rem ======== Drive ID (TODO = chua co, bo qua tai) ========
set "ID_DATA=1nxVIIj7nBDX2US6sYkscOLHIqc2BDOwZ"
set "ID_EMB_D16=17I2dkBriTJkuNTN-NTwpYrw3j65FPpjC"
set "ID_EMB_D32=1i96rtdH7mI0olwk2zEZVHkEz4d_82ZDh"
set "ID_EMB_D64=1YCPo5S5kf0fouU6Mw1wSI4bMS3NTuSfp"
set "ID_MODEL_D16=1TJL2AalhW6biUHDrCH0zCAm7NkUaKob7"
set "ID_MODEL_D32=1mVeOEcZuZm6n_XdElDkZ4D_VOdWRwwbV"
set "ID_MODEL_D64=1VrugsRKyEk5irZZwn1jSAOTc9Se3Q988"
rem totalVI theo fold donor CV (scripts/run_totalvi_folds.py; §5.1, §6)
set "ID_FOLD_EMB_0=TODO"
set "ID_FOLD_EMB_1=TODO"
set "ID_FOLD_EMB_2=TODO"
set "ID_FOLD_MODEL_0=TODO"
set "ID_FOLD_MODEL_1=TODO"
set "ID_FOLD_MODEL_2=TODO"
rem ========================================================

set "PY=.venv\Scripts\python.exe"
set "DATA=data\raw\GSE194122_openproblems_neurips2021_cite_BMMC_processed.h5ad"
set "TV=results\reduction\totalvi"
set "TVF=results\reduction\totalvi_folds"

call :env || goto :fail
if /i "%~1"=="download" goto :download_only
if /i "%~1"=="pipeline" goto :pipeline
if not "%~1"=="" (
    echo Tham so khong hop le: %~1. Dung: run.bat [download ^| pipeline [giai doan ...]]
    exit /b 2
)
echo.
echo   Kich ban thuc nghiem (xem HUONG_DAN.txt Phan 3):
echo   1 = KB1 Khao sat du lieu (EDA)
echo   2 = KB2 Chia du lieu (donor 7/1/1, donor CV, random split)
echo   3 = KB3 Giam chieu: tien xu ly, PCA, totalVI (~2 gio; can KB2)
echo   4 = KB4 Phan loai + kiem tra do nhay (can KB2; totalVI tu KB3 hoac tai ve)
echo   5 = tat ca KB1 -^> KB4
echo   6 = KB2 + KB4 dung embedding totalVI tai ve (khong train lai)
echo   7 = chi tai du lieu
choice /c 1234567 /m "Chon"
set "ARGS="
set "MENU=1"
if errorlevel 7 goto :download_only
if errorlevel 6 (set "ARGS= --stage splits --stage classification" & goto :menu_run)
if errorlevel 5 goto :menu_run
if errorlevel 4 (set "ARGS= --stage classification" & goto :menu_run)
if errorlevel 3 (set "ARGS= --stage reduction" & goto :menu_run)
if errorlevel 2 (set "ARGS= --stage splits" & goto :menu_run)
set "ARGS= --stage eda"
:menu_run
call :data || goto :fail
goto :run

:download_only
call :data || goto :fail
if defined MENU pause
exit /b 0

:pipeline
call :data || goto :fail
set "ARGS="
shift
:args
if "%~1"=="" goto :run
set "ARGS=%ARGS% --stage %~1"
shift
goto :args
:run
echo [3] python -m src.main%ARGS%
"%PY%" -m src.main%ARGS%
set "RC=%errorlevel%"
if defined MENU pause
exit /b %RC%

rem ---- (1) moi truong: chi dung uv (tu tai Python 3.10, khong can Python he thong; can Internet) ----
:env
where uv >nul 2>nul
if not errorlevel 1 goto :env_uv
echo [1] Khong thay uv: cai bang trinh cai chinh thuc ...
powershell -NoProfile -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%PATH%"
where uv >nul 2>nul || exit /b 1
:env_uv
if not exist "%PY%" uv venv --python 3.10 .venv || exit /b 1
echo [1] Cai / kiem tra thu vien (requirements.txt) ...
uv pip install --python "%PY%" -r requirements.txt || exit /b 1
exit /b 0

rem ---- (2) du lieu: .h5ad bat buoc (loi -> dung); tep totalVI tuy chon (loi -> canh bao) ----
:data
call :get "%ID_DATA%" "%DATA%" || exit /b 1
call :download_optional || echo [2] CANH BAO: mot so tep totalVI tai that bai; phan loai se bo qua totalVI neu thieu.
exit /b 0

rem tra 1 neu co tep tuy chon tai that bai (tep TODO chi bao, khong tinh la loi)
:download_optional
set "DL_FAIL=0"
call :get "%ID_EMB_D16%" "%TV%\embeddings\d16.npz" || set "DL_FAIL=1"
call :get "%ID_EMB_D32%" "%TV%\embeddings\d32.npz" || set "DL_FAIL=1"
call :get "%ID_EMB_D64%" "%TV%\embeddings\d64.npz" || set "DL_FAIL=1"
call :get "%ID_MODEL_D16%" "%TV%\models\d16\model.pt" || set "DL_FAIL=1"
call :get "%ID_MODEL_D32%" "%TV%\models\d32\model.pt" || set "DL_FAIL=1"
call :get "%ID_MODEL_D64%" "%TV%\models\d64\model.pt" || set "DL_FAIL=1"
call :get "%ID_FOLD_EMB_0%" "%TVF%\embeddings\fold_0.npz" || set "DL_FAIL=1"
call :get "%ID_FOLD_EMB_1%" "%TVF%\embeddings\fold_1.npz" || set "DL_FAIL=1"
call :get "%ID_FOLD_EMB_2%" "%TVF%\embeddings\fold_2.npz" || set "DL_FAIL=1"
call :get "%ID_FOLD_MODEL_0%" "%TVF%\models\fold_0\model.pt" || set "DL_FAIL=1"
call :get "%ID_FOLD_MODEL_1%" "%TVF%\models\fold_1\model.pt" || set "DL_FAIL=1"
call :get "%ID_FOLD_MODEL_2%" "%TVF%\models\fold_2\model.pt" || set "DL_FAIL=1"
exit /b %DL_FAIL%

rem ---- tai mot tep: %1 = Drive ID, %2 = duong dan dich; tep 0 byte coi nhu chua co ----
:get
if not exist "%~2" goto :get_dl
if %~z2 GTR 0 (
    echo [2] Da co %~2, bo qua.
    exit /b 0
)
del "%~2"
:get_dl
if "%~1"=="TODO" (
    echo [2] Chua co Drive ID cho %~2, bo qua.
    exit /b 0
)
if not exist "%~dp2" mkdir "%~dp2" || exit /b 1
echo [2] Tai %~2 ...
"%PY%" -m gdown "%~1" -O "%~2"
if errorlevel 1 goto :get_fail
if not exist "%~2" goto :get_fail
for %%F in ("%~2") do if %%~zF EQU 0 goto :get_fail
exit /b 0
:get_fail
echo [2] Tai that bai: %~2 (tai tay theo HUONG_DAN.txt muc 1)
if exist "%~2" del "%~2"
exit /b 1

:fail
echo LOI: dung lai. Xem thong bao phia tren va HUONG_DAN.txt (muc "Loi thuong gap").
if defined MENU pause
exit /b 1
