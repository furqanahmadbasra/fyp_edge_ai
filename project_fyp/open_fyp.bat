@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 (
    echo Failed to initialize Visual Studio 2022.
    pause
    exit /b 1
)

set "CUDA_HOME=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"
cd /d "C:\0_fyp\project_fyp"

echo.
echo Visual Studio 2022 and CUDA environment are ready.
echo Project: C:\0_fyp\project_fyp
echo.
cmd /k
