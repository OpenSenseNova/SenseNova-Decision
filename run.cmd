@echo off
setlocal DisableDelayedExpansion
if "%~1"=="--api" goto api
if not "%~2"=="" (echo Usage: run.cmd [request.json ^| - ^| --build] 1>&2 & exit /b 2)
if /I "%~1"=="--help" goto help
if /I "%~1"=="-h" goto help
set "build=%~dp0build\windows"
set "target=sensenova-decision-infer"
rem Preserve working builds. A failed configure may leave a cache but no project.
if exist "%build%\bin\%target%.exe" goto selected
if exist "%build%-retry\bin\%target%.exe" goto retrydir
if not exist "%build%\CMakeCache.txt" goto selected
if exist "%build%\build.ninja" goto selected
if exist "%build%\*.sln" goto selected
if exist "%build%\*.slnx" goto selected
:retrydir
set "build=%build%-retry"
:selected
set "program=%build%\bin\%target%.exe"
set "model=%SENSENOVA_DECISION_MODEL%"
if not defined model set "model=%~dp0model_gguf\model.gguf"
set "request=%~1"
if not defined request set "request=%~dp0request.json"

rem CUDA runtime libraries must also be visible when reusing an existing executable.
if not defined CUDA_PATH if defined CUDA_HOME set "CUDA_PATH=%CUDA_HOME%"
if defined CUDA_PATH if exist "%CUDA_PATH%\bin\." set "PATH=%PATH%;%CUDA_PATH%\bin"
if defined CUDA_PATH if exist "%CUDA_PATH%\bin\x64\." set "PATH=%PATH%;%CUDA_PATH%\bin\x64"

if /I "%request%"=="--build" goto configure
if not exist "%model%" (echo Cannot read: "%model%" - see README.md 1>&2 & exit /b 1)
if not "%request%"=="-" if not "%request%"=="--worker" if not exist "%request%" (echo Cannot read: "%request%" 1>&2 & exit /b 1)
if "%CUDA_VISIBLE_DEVICES%"=="-1" (echo CUDA is disabled. 1>&2 & exit /b 1)
nvidia-smi -L | findstr /b /c:"GPU " >nul
if errorlevel 1 (echo Cannot detect an NVIDIA GPU. 1>&2 & exit /b 1)
if not exist "%program%" goto configure
"%program%" --help 2>&1 | findstr /l /c:"Multiple images share the context budget" >nul
if not errorlevel 1 goto run

:configure
if not exist "%~dp0src\llama.cpp\tools\server\%target%.cpp" (echo Missing inference sources 1>&2 & exit /b 1)
if exist "%~dp0.venv\Scripts\cmake.exe" set "PATH=%~dp0.venv\Scripts;%PATH%"
where cmake.exe >nul 2>&1
if errorlevel 1 (echo Build tools unavailable. Set up uv in docs\build.md and run "uv pip install -r requirements.txt". 1>&2 & exit /b 1)
set "arch=%CUDAARCHS%"
if not defined arch set "arch=native"
rem Keep an existing generator. For fresh builds prefer Ninja in a configured MSVC shell.
if exist "%build%\CMakeCache.txt" goto cached
if /I "%CMAKE_GENERATOR%"=="Ninja" goto ninja
if /I "%CMAKE_GENERATOR%"=="Visual Studio 17 2022" goto visualstudio
where cl.exe >nul 2>&1
if errorlevel 1 goto visualstudio
where ninja.exe >nul 2>&1
if not errorlevel 1 goto ninja

:visualstudio
cmake -S "%~dp0." -B "%build%" -G "Visual Studio 17 2022" -A x64 "-DCMAKE_CUDA_ARCHITECTURES=%arch%" 1>&2
if errorlevel 1 goto configerror
goto build

:ninja
where cl.exe >nul 2>&1
if errorlevel 1 (echo Ninja needs an x64 MSVC environment with cl.exe and the Windows SDK. 1>&2 & exit /b 1)
cmake -S "%~dp0." -B "%build%" -G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CUDA_ARCHITECTURES=%arch%" 1>&2
if errorlevel 1 goto configerror
goto build

:cached
cmake -S "%~dp0." -B "%build%" 1>&2
if errorlevel 1 goto configerror

:build
cmake --build "%build%" --config Release --target "%target%" --parallel 4 1>&2
if errorlevel 1 exit /b 1
if not exist "%program%" (echo Missing executable: "%program%" 1>&2 & exit /b 1)
if /I "%request%"=="--build" goto built

:run
if "%request%"=="--worker" goto worker
if "%request%"=="-" goto stdin
"%program%" "%model%" < "%request%"
exit /b %errorlevel%

:worker
"%program%" "%model%" --worker
exit /b %errorlevel%

:api
set "py=python"
if exist "%~dp0.venv\Scripts\python.exe" set "py=%~dp0.venv\Scripts\python.exe"
"%py%" "%~dp0serve_sensenova_decision.py" %*
exit /b %errorlevel%

:stdin
"%program%" "%model%"
exit /b %errorlevel%

:built
"%program%" --help
exit /b %errorlevel%

:configerror
echo Configuration failed in "%build%". See the Windows recovery steps in docs\build.md. 1>&2
where nvcc.exe >nul 2>&1
if errorlevel 1 echo Check CUDA_PATH and run "nvcc --version" in the current terminal. 1>&2
echo Use a Developer PowerShell with the x64 C++ tools and Windows SDK. 1>&2
exit /b 1

:help
echo Usage: run.cmd [request.json ^| - ^| --build]
echo        run.cmd --api [--safetensors PATH] [--host ADDRESS] [--port PORT]
echo Use - for JSON on stdin or --build to compile without weights.
echo Set SENSENOVA_DECISION_MODEL to use a different GGUF path.
exit /b 0
