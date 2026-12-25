@echo off
rem neo2p: build on Windows in one step.
rem
rem   build.bat            build neo2p.exe and neo2p-view.exe into build\  (Release)
rem   build.bat test       ... and run the tests
rem   build.bat nomkl      without Intel MKL (neo2p's own FFT; for an exe to redistribute)
rem   build.bat public     public build: laboratory-only DeepCAD execution disabled
rem   build.bat nogui      the command-line tool alone (no Dear ImGui / ImPlot fetched)
rem   build.bat gcc        with MinGW-w64 g++ even when another compiler is there
rem   build.bat noavx2     for an older x86-64 CPU without AVX2 and FMA
rem   build.bat dist       as the download's scripts build (tools\package_windows.bat); else the version says "own build"
rem   (the words can be combined: build.bat nomkl test)
rem   NEO2P_BUILD_DIR=build-<name> selects an isolated folder in this worktree (default: build or build-gcc).
rem
rem Needs CMake 3.20+ and one compiler: Intel oneAPI (icx) with Visual Studio's build tools, or MinGW-w64 g++ on the PATH.
rem Visual Studio's own compiler (cl) is not used (2026-11-29: the slowest of the three). The first build fetches
rem nlohmann/json (and Dear ImGui and ImPlot for the window, with umappp and the libraries it includes, Eigen from GitLab) from GitHub, so it needs the network once.
setlocal EnableDelayedExpansion
set NoDefaultCurrentDirectoryInExePath=
cd /d "%~dp0"

set OPT_TEST=0
set OPT_MKL=ON
set OPT_GUI=ON
set OPT_GCC=0
set OPT_AVX2=ON
set OPT_DIST=OFF
set OPT_PUBLIC=OFF
for %%A in (%*) do (
  if /i "%%A"=="test" set OPT_TEST=1
  if /i "%%A"=="nomkl" set OPT_MKL=OFF
  if /i "%%A"=="nogui" set OPT_GUI=OFF
  if /i "%%A"=="gcc" set OPT_GCC=1
  if /i "%%A"=="noavx2" set OPT_AVX2=OFF
  if /i "%%A"=="dist" set OPT_DIST=ON
  if /i "%%A"=="public" set OPT_PUBLIC=ON
)

where cmake >nul 2>&1
if errorlevel 1 (
  echo CMake is not on the PATH. Install it from https://cmake.org/download/ ^(or: winget install Kitware.CMake^) and run this again.
  exit /b 1
)

rem ---- the compiler: icx (oneAPI), else g++ (MinGW-w64)
set COMPILER=
set VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe
set VSDIR=
if exist "%VSWHERE%" for /f "usebackq tokens=*" %%I in (`"%VSWHERE%" -latest -products * -property installationPath`) do set VSDIR=%%I
set ONEAPI=%ONEAPI_ROOT%
if "%ONEAPI%"=="" set ONEAPI=%ProgramFiles(x86)%\Intel\oneAPI
if "%OPT_GCC%"=="0" if exist "%ONEAPI%\setvars.bat" if not "%VSDIR%"=="" (
  call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
  call "%ONEAPI%\setvars.bat" intel64 >nul 2>&1
  where icx >nul 2>&1 && set COMPILER=icx
)
if "%COMPILER%"=="" (
  where g++ >nul 2>&1 && set COMPILER=g++
)
if "%COMPILER%"=="" (
  echo No compiler found. Install one of:
  echo   - MinGW-w64 g++ ^(e.g. winget install BrechtSanders.WinLibs.POSIX.UCRT^), or
  echo   - Intel oneAPI DPC++/C++ Compiler together with Visual Studio Build Tools ^(C++ workload^).
  exit /b 1
)

set GEN=
set GENNAME=Ninja
where ninja >nul 2>&1 && set GEN=-G Ninja
if "%GEN%"=="" (
  if "%COMPILER%"=="g++" ( set GEN=-G "MinGW Makefiles" ) else ( set GEN=-G "NMake Makefiles" )
  if "%COMPILER%"=="g++" ( set GENNAME=MinGW) else ( set GENNAME=NMake)
)

set BUILD=build
if "%OPT_GCC%"=="1" set BUILD=build-gcc
if defined NEO2P_BUILD_DIR set "BUILD=%NEO2P_BUILD_DIR%"
rem Only a direct build/build-* child is accepted, never another workspace or a junction.
set "NEO2P_CHECK_BUILD=%BUILD%"
powershell -NoProfile -Command "$n=$env:NEO2P_CHECK_BUILD; if($n -cnotmatch '\Abuild(?:-[A-Za-z0-9_-]+)?\z'){exit 1}; $p=Join-Path (Get-Location) $n; if(Test-Path -LiteralPath $p){$i=Get-Item -Force -LiteralPath $p; if((-not $i.PSIsContainer) -or ($i.Attributes -band [IO.FileAttributes]::ReparsePoint)){exit 1}}"
if errorlevel 1 (
  echo Invalid build folder: use a real build or build-name directory in this worktree.
  exit /b 1
)
rem A build folder configured for another compiler or generator cannot be configured again (CMake keeps the first one's
rem flags: g++ was then given another compiler's, in a folder first built with that one). Such a folder is removed and
rem made again; neo2p_build.txt in it says which compiler and generator it is for.
set OLDSTAMP=
if exist %BUILD%\neo2p_build.txt set /p OLDSTAMP=<%BUILD%\neo2p_build.txt
if exist %BUILD%\CMakeCache.txt if not "!OLDSTAMP!"=="%COMPILER% %GENNAME%" (
  echo neo2p: %BUILD%\ is not marked as made with %COMPILER% and %GENNAME%: removed, and built again from the start
  rmdir /s /q %BUILD%
)
echo neo2p: compiler %COMPILER%, MKL %OPT_MKL%, AVX2 %OPT_AVX2%, window %OPT_GUI%, into %BUILD%\
cmake -S . -B %BUILD% %GEN% -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=%COMPILER% -DNEO2P_USE_INTEL_LIBS=%OPT_MKL% -DNEO2P_BUILD_GUI=%OPT_GUI% -DNEO2P_REQUIRE_AVX2=%OPT_AVX2% -DNEO2P_DIST_BUILD=%OPT_DIST% -DNEO2P_PUBLIC_BUILD=%OPT_PUBLIC%
if not "%errorlevel%"=="0" exit /b 1
>%BUILD%\neo2p_build.txt echo %COMPILER% %GENNAME%
rem (NEO2P_JOBS=N in the environment: N compilations at a time, for a PC short of memory)
cmake --build %BUILD% --parallel %NEO2P_JOBS%
if not "%errorlevel%"=="0" exit /b 1

if "%OPT_TEST%"=="1" (
  set "FAILED=0"
  rem (the tests do not read the user's local cache setting nor put temporary files in its folder)
  set "NEO2P_LOCAL_CACHE_SETTINGS=%BUILD%\test-local-cache-none.json"
  for %%T in (fft linalg day_align nd2 dcimg tiff view_process local_cache roi_quality optimize lccd soma cnn cellpose suite2p_project scan_correct preprocess perf_mc raw_extract denoise scatter_trace plane_grid plane_slots roi_cluster roi_wand) do (
    if exist %BUILD%\neo2p_%%T_test.exe (
      %BUILD%\neo2p_%%T_test.exe >%BUILD%\test_%%T.log 2>&1
      if not "!errorlevel!"=="0" ( echo   FAILED neo2p_%%T_test ^(exit !errorlevel!, %BUILD%\test_%%T.log^) & set "FAILED=1" ) else ( echo   ok     neo2p_%%T_test )
    )
  )
  if "!FAILED!"=="1" exit /b 1
)

echo.
echo Done: %BUILD%\neo2p.exe
if exist %BUILD%\neo2p-view.exe echo       %BUILD%\neo2p-view.exe
exit /b 0
