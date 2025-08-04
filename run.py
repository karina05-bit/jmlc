#!/usr/bin/env python3
"""
Скрипт для запуска приложения прогнозирования временных рядов
"""

import subprocess
import sys
import time
import requests
import os
from pathlib import Path

def check_dependencies():
    """Проверяет наличие необходимых зависимостей"""
    try:
        import fastapi
        import streamlit
        import torch
        import pandas
        import numpy
        import sklearn
        print("✅ Все зависимости установлены")
        return True
    except ImportError as e:
        print(f"❌ Отсутствует зависимость: {e}")
        print("Установите зависимости: pip install -r requirements.txt")
        return False

def start_fastapi_server():
    """Запускает FastAPI сервер"""
    print("🚀 Запуск FastAPI сервера...")
    try:
        # Запуск сервера в фоновом режиме
        process = subprocess.Popen([
            sys.executable, "main.py"
        ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        
        # Ждем запуска сервера
        for i in range(30):  # Максимум 30 секунд
            try:
                response = requests.get("http://localhost:8000/health", timeout=2)
                if response.status_code == 200:
                    print("✅ FastAPI сервер запущен на http://localhost:8000")
                    return process
            except:
                time.sleep(1)
        
        print("❌ Не удалось запустить FastAPI сервер")
        return None
        
    except Exception as e:
        print(f"❌ Ошибка запуска FastAPI сервера: {e}")
        return None

def start_streamlit_app():
    """Запускает Streamlit приложение"""
    print("🌐 Запуск Streamlit интерфейса...")
    try:
        # Запуск Streamlit
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", "streamlit_app.py",
            "--server.port", "8501",
            "--server.address", "localhost"
        ])
    except KeyboardInterrupt:
        print("\n👋 Приложение остановлено")
    except Exception as e:
        print(f"❌ Ошибка запуска Streamlit: {e}")

def main():
    """Основная функция"""
    print("=" * 50)
    print("🎯 Прогнозирование временных рядов")
    print("=" * 50)
    
    # Проверка зависимостей
    if not check_dependencies():
        sys.exit(1)
    
    # Проверка наличия файлов
    required_files = ["main.py", "streamlit_app.py"]
    for file in required_files:
        if not Path(file).exists():
            print(f"❌ Файл {file} не найден")
            sys.exit(1)
    
    print("✅ Все файлы найдены")
    
    # Запуск FastAPI сервера
    fastapi_process = start_fastapi_server()
    if not fastapi_process:
        sys.exit(1)
    
    try:
        # Запуск Streamlit
        start_streamlit_app()
    finally:
        # Остановка FastAPI сервера
        if fastapi_process:
            print("🛑 Остановка FastAPI сервера...")
            fastapi_process.terminate()
            fastapi_process.wait()

if __name__ == "__main__":
    main() 