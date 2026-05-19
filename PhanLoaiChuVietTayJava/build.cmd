@echo off
setlocal
set "ROOT=%~dp0"
set "OUT=%ROOT%out"
if not exist "%OUT%" mkdir "%OUT%"
javac --release 8 -encoding UTF-8 -d "%OUT%" ^
  "%ROOT%src\main\java\com\example\mnist\MnistDataset.java" ^
  "%ROOT%src\main\java\com\example\mnist\MLP.java" ^
  "%ROOT%src\main\java\com\example\mnist\ModelIO.java" ^
  "%ROOT%src\main\java\com\example\mnist\Trainer.java" ^
  "%ROOT%src\main\java\com\example\mnist\DigitRecognizerFrame.java" ^
  "%ROOT%src\main\java\com\example\mnist\Main.java"
if errorlevel 1 exit /b 1
echo Build thanh cong.
