@echo off
setlocal
cd /d "%~dp0\.."

call "%~dp0build.bat"
if %ERRORLEVEL% NEQ 0 exit /b %ERRORLEVEL%

echo.
echo ========================================================
echo CHAY BO KIEM THU TU DONG (A1 va A2)
echo ========================================================

echo [1/2] Running build\test_dot_product.exe ...
build\test_dot_product.exe
if %ERRORLEVEL% NEQ 0 (
    echo [FAIL] test_dot_product.exe failed!
    exit /b %ERRORLEVEL%
)

echo.
echo [2/2] Running build\test_kmeans.exe ...
build\test_kmeans.exe
if %ERRORLEVEL% NEQ 0 (
    echo [FAIL] test_kmeans.exe failed!
    exit /b %ERRORLEVEL%
)

echo.
echo [OK] TOAN BO KIEM THU DA DAT 100%%!
endlocal
exit /b 0
