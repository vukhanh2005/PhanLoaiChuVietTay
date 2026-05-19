@echo off
setlocal
set "ROOT=%~dp0"
if not exist "%ROOT%out\com\example\mnist\Main.class" call "%ROOT%build.cmd"
if errorlevel 1 exit /b 1
"C:\Program Files\Java\jdk-21\bin\java.exe" -cp "%ROOT%out" com.example.mnist.Main %*
