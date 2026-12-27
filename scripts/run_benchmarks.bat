@echo off
setlocal
cd /d "%~dp0\.."

call "%~dp0build.bat"
if %ERRORLEVEL% NEQ 0 exit /b %ERRORLEVEL%

if not exist results mkdir results

echo.
echo ========================================================
echo GHI THONG SO MOI TRUONG VAO results\environment.txt
echo ========================================================
powershell -NoProfile -Command "$cpu=(Get-CimInstance Win32_Processor | Select-Object -First 1).Name.Trim(); $ram=[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB,2); $os=(Get-CimInstance Win32_OperatingSystem).Caption; $gpp=(g++ --version | Select-Object -First 1); $py=(python --version 2>&1); @(\"Timestamp: $(Get-Date -Format o)\",\"CPU: $cpu\",\"Logical CPUs: $env:NUMBER_OF_PROCESSORS\",\"RAM: $ram GB\",\"OS: $os\",\"Compiler: $gpp\",\"Flags: -std=c++17 -O3 -fopenmp -Wall -Wextra\",\"Python: $py\") | Set-Content -Encoding UTF8 results\environment.txt"
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Failed to write results\environment.txt
    exit /b %ERRORLEVEL%
)
type results\environment.txt

echo.
echo ========================================================
echo CHAY BENCHMARK BAI A1 (DOT PRODUCT)
echo ========================================================
build\dot_product.exe %*
if %ERRORLEVEL% NEQ 0 exit /b %ERRORLEVEL%

echo.
echo ========================================================
echo CHAY BENCHMARK BAI A2 (K-MEANS - CHU DE 6)
echo ========================================================
build\kmeans.exe %*
if %ERRORLEVEL% NEQ 0 exit /b %ERRORLEVEL%

echo.
echo [OK] HOAN THANH TOAN BO BENCHMARK! Ket qua luu tai thu muc results\
endlocal
exit /b 0
