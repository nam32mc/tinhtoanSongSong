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
python -c "import datetime, os, platform, ctypes, subprocess, winreg; k=winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0'); cpu=winreg.QueryValueEx(k,'ProcessorNameString')[0].strip(); m=type('M',(ctypes.Structure,),{'_fields_':[('l',ctypes.c_ulong),('m',ctypes.c_ulong),('tp',ctypes.c_ulonglong),('ap',ctypes.c_ulonglong),('tf',ctypes.c_ulonglong),('af',ctypes.c_ulonglong),('tv',ctypes.c_ulonglong),('av',ctypes.c_ulonglong),('ae',ctypes.c_ulonglong)]})(); m.l=ctypes.sizeof(m); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); ram=m.tp/(1024**3); gpp=subprocess.check_output(['g++','--version'], text=True).splitlines()[0]; open('results/environment.txt','w',encoding='utf-8').write(f'Timestamp: {datetime.datetime.now().isoformat()}\nCPU: {cpu}\nLogical CPUs: {os.cpu_count()}\nRAM: {ram:.2f} GB\nOS: {platform.platform()} ({platform.machine()})\nCompiler: {gpp}\nFlags: -std=c++17 -O3 -fopenmp -Wall -Wextra\nPython: {platform.python_version()}\n')"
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
