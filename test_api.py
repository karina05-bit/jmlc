#!/usr/bin/env python3
"""
Тестовый скрипт для проверки работы API
"""

import requests
import json
import time

# URL API
API_BASE_URL = "http://localhost:8009/api/v1"

def test_health():
    """Тест проверки здоровья API"""
    print("🔍 Тест проверки здоровья API...")
    try:
        response = requests.get(f"{API_BASE_URL.replace('/api/v1', '')}/health", timeout=5)
        if response.status_code == 200:
            data = response.json()
            print("✅ API работает корректно")
            print(f"   Устройство: {data.get('device', 'N/A')}")
            print(f"   PyTorch: {data.get('torch_version', 'N/A')}")
            return True
        else:
            print(f"❌ API вернул статус {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Ошибка подключения к API: {e}")
        return False

def test_models_list():
    """Тест получения списка моделей"""
    print("\n🔍 Тест получения списка моделей...")
    try:
        response = requests.get(f"{API_BASE_URL}/models/list", timeout=5)
        if response.status_code == 200:
            models = response.json()["models"]
            print(f"✅ Получено {len(models)} моделей")
            for model in models[:5]:  # Показываем первые 5
                print(f"   - {model['name']}: {model['description']}")
            if len(models) > 5:
                print(f"   ... и еще {len(models) - 5} моделей")
            return True
        else:
            print(f"❌ Ошибка получения списка моделей: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Ошибка: {e}")
        return False

def test_system_info():
    """Тест получения информации о системе"""
    print("\n🔍 Тест получения информации о системе...")
    try:
        response = requests.get(f"{API_BASE_URL.replace('/api/v1', '')}/system-info", timeout=5)
        if response.status_code == 200:
            info = response.json()
            print("✅ Информация о системе:")
            print(f"   Устройство: {info['device']}")
            print(f"   PyTorch: {info['torch_version']}")
            print(f"   CUDA доступна: {info['cuda_available']}")
            if info['cuda_available']:
                print(f"   CUDA устройство: {info['cuda_device_name']}")
            return True
        else:
            print(f"❌ Ошибка получения информации о системе: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Ошибка: {e}")
        return False

def create_test_data():
    """Создает тестовые данные"""
    import pandas as pd
    import numpy as np
    
    # Создаем простой временной ряд
    np.random.seed(42)
    dates = pd.date_range('2020-01-01', periods=1000, freq='D')
    trend = np.linspace(100, 150, 1000)
    noise = np.random.normal(0, 5, 1000)
    seasonal = 10 * np.sin(2 * np.pi * np.arange(1000) / 365)
    
    prices = trend + seasonal + noise
    
    df = pd.DataFrame({
        'date': dates,
        'price': prices
    })
    
    # Сохраняем во временный файл с разделителем точка с запятой
    test_file = 'test_data.csv'
    df.to_csv(test_file, index=False, sep=';')
    return test_file

def test_data_upload():
    """Тест загрузки данных"""
    print("\n🔍 Тест загрузки данных...")
    try:
        # Создаем тестовые данные
        test_file = create_test_data()
        
        with open(test_file, 'rb') as f:
            files = {'file': f}
            response = requests.post(f"{API_BASE_URL}/data/upload", files=files, timeout=10)
        
        if response.status_code == 200:
            result = response.json()
            if result["success"]:
                print("✅ Данные успешно загружены")
                print(f"   Размер: {result['data_info']['shape']}")
                print(f"   Столбцы: {', '.join(result['data_info']['columns'])}")
                
                # Тестируем подготовку данных
                print("\n🔍 Тест подготовки данных...")
                prepare_response = requests.post(
                    f"{API_BASE_URL}/data/prepare",
                    params={'price_column': 'price', 'train_ratio': 0.9},
                    timeout=10
                )
                
                if prepare_response.status_code == 200:
                    prepare_result = prepare_response.json()
                    if prepare_result["success"]:
                        print("✅ Данные успешно подготовлены")
                        print(f"   Обучающая выборка: {prepare_result['data_info']['train_size']}")
                        print(f"   Тестовая выборка: {prepare_result['data_info']['val_size']}")
                        return True
                    else:
                        print(f"❌ Ошибка подготовки данных: {prepare_result.get('error')}")
                        return False
                else:
                    print(f"❌ Ошибка подготовки данных: {prepare_response.status_code}")
                    return False
            else:
                print(f"❌ Ошибка загрузки данных: {result.get('error')}")
                return False
        else:
            print(f"❌ Ошибка загрузки данных: {response.status_code}")
            return False
            
    except Exception as e:
        print(f"❌ Ошибка: {e}")
        return False
    finally:
        # Удаляем тестовый файл
        import os
        if os.path.exists('test_data.csv'):
            os.remove('test_data.csv')

def main():
    """Основная функция тестирования"""
    print("=" * 60)
    print("🧪 Тестирование API прогнозирования временных рядов")
    print("=" * 60)
    
    # Проверяем, что API запущен
    if not test_health():
        print("\n❌ API не доступен. Убедитесь, что сервер запущен:")
        print("   python main.py")
        return
    
    # Тестируем основные функции
    tests = [
        test_models_list,
        test_system_info,
        test_data_upload
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        try:
            if test():
                passed += 1
        except Exception as e:
            print(f"❌ Ошибка в тесте {test.__name__}: {e}")
    
    print("\n" + "=" * 60)
    print(f"📊 Результаты тестирования: {passed}/{total} тестов пройдено")
    
    if passed == total:
        print("🎉 Все тесты пройдены успешно!")
        print("\n🚀 API готов к использованию!")
        print("   - Документация: http://localhost:8000/docs")
        print("   - ReDoc: http://localhost:8000/redoc")
        print("   - Streamlit: http://localhost:8501")
    else:
        print("⚠️  Некоторые тесты не пройдены")
        print("   Проверьте логи сервера для получения дополнительной информации")

if __name__ == "__main__":
    main() 