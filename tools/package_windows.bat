@echo off
rem neo2p: the Windows download. Builds with icx if installed, without Intel MKL and with AVX2 required
rem (build.bat nomkl test dist), then dist\neo2p-<VERSION>-windows-x64.zip: neo2p.exe, neo2p-view.exe, README.md, README.ja.md,
rem Max guides, LICENSE, NOTICE.md. suite2p's default classifier is built into the programs (res\suite2p_classifier.json).
rem
rem   tools\package_windows.bat [VERSION] [mkl]     VERSION: v1.0 etc. (default: v<the commit's day>-<hash>)
rem
rem mkl (2026-11-30): with Intel MKL, as dist\neo2p-<VERSION>-windows-x64-mkl.zip, for use inside this project only (MKL's
rem license does not go with the GPL: NOTICE.md); the version in it says "internal, MKL". Without it the version has no
rem note; a build made otherwise (build.bat) says "own build".
rem
rem The exes are statically linked (MinGW-w64 g++: -static; icx: the static CRT): they need only what Windows has.
rem Not signed: Windows SmartScreen may ask once before a downloaded exe runs.
setlocal
cd /d "%~dp0\.."
set PACKAGE_BUILD=build
if defined NEO2P_BUILD_DIR set "PACKAGE_BUILD=%NEO2P_BUILD_DIR%"

set VERSION=%~1
if "%VERSION%"=="" (
  for /f "usebackq tokens=*" %%D in (`git log -1 --format^=%%cd --date^=format:%%Y%%m%%d`) do set DAY=%%D
  for /f "usebackq tokens=*" %%H in (`git rev-parse --short HEAD`) do set HASH=%%H
)
if "%VERSION%"=="" set VERSION=v%DAY%-%HASH%
set NAME=neo2p-%VERSION%-windows-x64
set MKLARG=nomkl
if /i "%~2"=="mkl" (
  set "MKLARG="
  set "NAME=%NAME%-mkl"
)

call "%~dp0..\build.bat" %MKLARG% test dist public
if errorlevel 1 exit /b 1

if exist dist\%NAME% rmdir /s /q dist\%NAME%
if exist dist\%NAME%.zip del dist\%NAME%.zip
mkdir dist\%NAME%
for %%F in (%PACKAGE_BUILD%\neo2p.exe %PACKAGE_BUILD%\neo2p-view.exe README.md README.ja.md LICENSE NOTICE.md) do (
  copy /y %%F dist\%NAME%\ >nul || (echo Cannot copy %%F & exit /b 1)
)
mkdir "dist\%NAME%\docs" || exit /b 1
for %%F in (docs\neosoma-max.md docs\neosoma-max.ja.md docs\neosoma-max-models.md docs\neosoma-max-models.ja.md) do (
  copy /y "%%F" "dist\%NAME%\docs\" >nul || (echo Cannot copy %%F & exit /b 1)
)
rem Windows' tar.exe (bsdtar, in Windows 10 1803 and later), not PowerShell 5.1's Compress-Archive: that one writes the
rem paths in the zip with \, which unzip on macOS and Linux warns about (2026-11-29).
"%SystemRoot%\System32\tar.exe" -a -c -f "dist\%NAME%.zip" -C dist "%NAME%" || exit /b 1
echo.
echo Done: dist\%NAME%.zip
powershell -NoProfile -Command "(Get-FileHash 'dist\%NAME%.zip' -Algorithm SHA256).Hash"
exit /b 0
