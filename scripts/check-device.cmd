@echo off
setlocal
pushd "%~dp0"
echo Select the device to compare with CPU. First NPU compilation may take a minute.
set "backend="
choice /C GIA /M "G = DirectML GPU, I = Intel NPU, A = AMD NPU"
set "device=%errorlevel%"
if "%device%"=="1" set "backend=gpu"
if "%device%"=="2" set "backend=npu-intel"
if "%device%"=="3" set "backend=npu-amd"
if not defined backend exit /b 1
echo Testing %backend% ...
(
    echo position startpos moves e2e4 e7e5 g1f3 b8c6
    echo eval
    echo setoption name Backend value %backend%
    echo eval
    echo quit
) | .\slopaganda-chess.exe
echo.
echo Look for two "info string eval" lines and a device name above.
echo If a Visual C++ runtime is missing: https://aka.ms/vc14/vc_redist.x64.exe
popd
pause
