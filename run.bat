@echo off
rem Chay tron goi tren Windows: (1) tao .venv + cai thu vien (uv), (2) tai du lieu tu Drive (gdown), (3) pipeline hoac UI.
rem Buoc da xong thi bo qua. Cach dung:
rem   run.bat                                  menu: pipeline / UI / chi tai du lieu (chua tai gi truoc khi chon)
rem   run.bat ui                               mo giao dien Streamlit (khong can tai du lieu truoc)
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
rem ========================================================

set "PY=.venv\Scripts\python.exe"
set "DATA=data\raw\GSE194122_openproblems_neurips2021_cite_BMMC_processed.h5ad"
set "TV=results\reduction\totalvi"

call :env || goto :fail
if /i "%~1"=="ui" goto :ui
if /i "%~1"=="download" goto :download_only
if /i "%~1"=="pipeline" goto :pipeline
if not "%~1"=="" (
    echo Tham so khong hop le: %~1. Dung: run.bat [ui ^| download ^| pipeline [giai doan ...]]
    exit /b 2
)
echo.
echo   1 = tai du lieu (neu thieu) + chay pipeline (moi giai doan)
echo   2 = mo giao dien (UI)
echo   3 = chi tai du lieu
choice /c 123 /m "Chon"
if errorlevel 3 goto :download_only
if errorlevel 2 goto :ui
goto :pipeline

:ui
"%PY%" -m streamlit run app.py
exit /b %errorlevel%

:download_only
call :data || goto :fail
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
exit /b %errorlevel%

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
echo LOI: dung lai. Xem thong bao phia tren va HUONG_DAN.txt (muc "Khac phuc loi").
exit /b 1
