@echo off
chcp 65001 > nul
setlocal

:: --- НАСТРОЙКИ ---
:: Если python не открывается, укажите полный путь, например: C:\Python310\python.exe
set PYTHON_CMD=python
set VENV_DIR=venv
:: -----------------

echo ===================================================
echo   АВТОМАТИЧЕСКИЙ УСТАНОВЩИК И ЗАПУСК CLEANER AI
echo ===================================================

:: 1. Проверка наличия виртуального окружения
if exist %VENV_DIR% (
    echo [OK] Виртуальное окружение найдено.
    goto :LAUNCH
)

echo [INFO] Первичная настройка. Это займет время...
echo.

:: 2. Создание venv
echo 1/5 Создаю виртуальное окружение...
%PYTHON_CMD% -m venv %VENV_DIR%
if %errorlevel% neq 0 (
    echo [ERROR] Не удалось создать venv. Проверьте путь к Python.
    pause
    exit /b
)

:: 3. Активация и обновление pip
call %VENV_DIR%\Scripts\activate
echo 2/5 Обновление PIP...
python -m pip install --upgrade pip

:: 4. Установка PyTorch (CUDA 12.1)
echo 3/5 Установка PyTorch (около 2.5 ГБ)...
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

:: 5. Установка библиотек
echo 4/5 Установка зависимостей (BasicSR, GFPGAN...)...
:: Сначала numpy<2, чтобы не было конфликтов
pip install "numpy<2"
pip install basicsr facexlib gfpgan realesrgan opencv-python requests

:: 6. Применение патча и проверка
echo 5/5 Исправление ошибок библиотеки и проверка CUDA...
python setup_helper.py

echo.
echo ===================================================
echo   УСТАНОВКА ЗАВЕРШЕНА!
echo ===================================================
timeout /t 3 > nul
goto :RUN_SCRIPT

:LAUNCH
:: Просто запуск, если уже установлено
call %VENV_DIR%\Scripts\activate
echo [INFO] Запуск скрипта очистки...

:RUN_SCRIPT
python clean.py
echo.
echo [INFO] Работа завершена. Нажмите любую клавишу для выхода.
pause