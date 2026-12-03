@echo off
setlocal
cd /d "%~dp0\.."

if not exist build mkdir build

set CXXFLAGS=-std=c++17 -O3 -fopenmp -Wall -Wextra

echo ========================================================
echo BIEN DICH DU AN TINH TOAN SONG SONG (2026-1)
echo Co bien dich: g++ %CXXFLAGS%
echo ========================================================

echo [1/4] Compiling build\test_dot_product.exe ...
g++ %CXXFLAGS% tests\test_dot_product.cpp src\dot_product\dot_product_seq.cpp src\dot_product\dot_product_omp.cpp -o build\test_dot_product.exe
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Failed to compile test_dot_product.exe
    exit /b %ERRORLEVEL%
)

echo [2/4] Compiling build\test_kmeans.exe ...
g++ %CXXFLAGS% tests\test_kmeans.cpp src\kmeans\kmeans_data.cpp src\kmeans\kmeans_seq.cpp src\kmeans\kmeans_omp.cpp -o build\test_kmeans.exe
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Failed to compile test_kmeans.exe
    exit /b %ERRORLEVEL%
)

echo [3/4] Compiling build\dot_product.exe ...
g++ %CXXFLAGS% src\dot_product\main.cpp src\dot_product\dot_product_seq.cpp src\dot_product\dot_product_omp.cpp -o build\dot_product.exe
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Failed to compile dot_product.exe
    exit /b %ERRORLEVEL%
)

echo [4/4] Compiling build\kmeans.exe ...
g++ %CXXFLAGS% src\kmeans\main.cpp src\kmeans\kmeans_data.cpp src\kmeans\kmeans_seq.cpp src\kmeans\kmeans_omp.cpp -o build\kmeans.exe
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Failed to compile kmeans.exe
    exit /b %ERRORLEVEL%
)

echo [OK] Bien dich thanh cong 4 file trong thu muc build\
endlocal
exit /b 0
