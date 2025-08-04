import streamlit as st
import pandas as pd
import numpy as np
import requests
import json
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any, List
import io
import base64

# Конфигурация страницы
st.set_page_config(
    page_title="Прогнозирование временных рядов",
    layout="wide",
    initial_sidebar_state="expanded"
)

# URL API
API_BASE_URL = "http://localhost:8009/api/v1"

# Функция для создания загружаемой ссылки на CSV
def get_table_download_link(df, filename, text):
    csv = df.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()
    href = f'<a href="data:file/csv;base64,{b64}" download="{filename}">{text}</a>'
    return href

# Функция для проверки подключения к API
def check_api_connection():
    try:
        response = requests.get(f"{API_BASE_URL.replace('/api/v1', '')}/health", timeout=5)
        return response.status_code == 200
    except:
        return False

# Функция для получения списка моделей
def get_available_models():
    try:
        response = requests.get(f"{API_BASE_URL}/models/list")
        response_data = response.json()
        
        # Проверяем, есть ли ошибка в ответе
        if response.status_code != 200:
            if "detail" in response_data:
                st.error(f"Ошибка при получении списка моделей: {response_data['detail']}")
                return []
            else:
                st.error(f"Ошибка при получении списка моделей: HTTP {response.status_code}")
                return []
        
        # Возвращаем список моделей
        return response_data.get("models", [])
    except Exception as e:
        st.error(f"Ошибка при получении списка моделей: {str(e)}")
        return []

# Функция для загрузки данных
def upload_data(file):
    try:
        files = {"file": file}
        response = requests.post(f"{API_BASE_URL}/data/upload", files=files)
        response_data = response.json()
        
        # Проверяем, есть ли ошибка в ответе
        if response.status_code != 200:
            if "detail" in response_data:
                return {"success": False, "error": response_data["detail"]}
            else:
                return {"success": False, "error": f"HTTP {response.status_code}: {response_data}"}
        
        # Если ответ успешный, добавляем флаг success
        if "success" not in response_data:
            response_data["success"] = True
            
        return response_data
    except Exception as e:
        return {"success": False, "error": str(e)}

# Функция для подготовки данных
def prepare_data(price_column, train_ratio):
    try:
        params = {"price_column": price_column, "train_ratio": train_ratio}
        response = requests.post(f"{API_BASE_URL}/data/prepare", params=params)
        response_data = response.json()
        
        # Проверяем, есть ли ошибка в ответе
        if response.status_code != 200:
            if "detail" in response_data:
                return {"success": False, "error": response_data["detail"]}
            else:
                return {"success": False, "error": f"HTTP {response.status_code}: {response_data}"}
        
        # Если ответ успешный, добавляем флаг success
        if "success" not in response_data:
            response_data["success"] = True
            
        return response_data
    except Exception as e:
        return {"success": False, "error": str(e)}

# Функция для обучения модели
def train_model(model_name, model_params, training_params, data_params, use_optimal_params):
    try:
        payload = {
            "model_name": model_name,
            "model_params": model_params,
            "training_params": training_params,
            "data_params": data_params,
            "use_optimal_params": use_optimal_params
        }
        response = requests.post(f"{API_BASE_URL}/models/train", json=payload)
        response_data = response.json()
        
        # Проверяем, есть ли ошибка в ответе
        if response.status_code != 200:
            if "detail" in response_data:
                return {"success": False, "error": response_data["detail"]}
            else:
                return {"success": False, "error": f"HTTP {response.status_code}: {response_data}"}
        
        # Если ответ успешный, добавляем флаг success
        if "success" not in response_data:
            response_data["success"] = True
            
        return response_data
    except Exception as e:
        return {"success": False, "error": str(e)}

# Функция для перебора параметров
def grid_search(models, use_optimal_params):
    try:
        payload = {
            "models": models,
            "use_optimal_params": use_optimal_params
        }
        response = requests.post(f"{API_BASE_URL}/models/grid-search", json=payload)
        response_data = response.json()
        
        # Проверяем, есть ли ошибка в ответе
        if response.status_code != 200:
            if "detail" in response_data:
                return {"success": False, "error": response_data["detail"]}
            else:
                return {"success": False, "error": f"HTTP {response.status_code}: {response_data}"}
        
        # Если ответ успешный, добавляем флаг success
        if "success" not in response_data:
            response_data["success"] = True
            
        return response_data
    except Exception as e:
        return {"success": False, "error": str(e)}

# Заголовок приложения
st.title('Прогнозирование временных рядов')
st.markdown('### Загрузите датасет и выберите параметры для обучения моделей')

# Проверка подключения к API
if not check_api_connection():
    st.error("❌ Не удается подключиться к API. Убедитесь, что сервер запущен на http://localhost:8000")
    st.stop()

st.success("✅ Подключение к API установлено")

# Получение списка доступных моделей
models = get_available_models()
model_options = {model["name"]: model["description"] for model in models}

# Сайдбар для параметров
st.sidebar.header('Параметры обучения')

# Переключатель для оптимальных параметров
use_optimal_params = st.sidebar.checkbox("Использовать оптимальные параметры для моделей", value=True)

# Параметры модели
st.sidebar.subheader("Параметры модели")
n_embd = st.sidebar.slider('Размерность эмбеддинга', 32, 256, 64, 32)
n_layer = st.sidebar.slider('Количество слоев', 2, 8, 4, 2)
dropout = st.sidebar.slider('Вероятность дропаута', 0.0, 0.5, 0.1, 0.1)
n_head = st.sidebar.slider('Количество голов внимания', 2, 8, 4, 2)
block_size = st.sidebar.slider('Размер контекста', 16, 64, 32, 8)
kernel_size = st.sidebar.slider('Размер ядра CNN', 3, 9, 3, 2)

# Параметры обучения
st.sidebar.subheader("Параметры обучения")
max_iters = st.sidebar.slider('Количество итераций обучения', 100, 2000, 1000, 100)
eval_interval = st.sidebar.slider('Интервал оценки', 50, 200, 100, 50)
learning_rate = st.sidebar.slider('Скорость обучения', 0.0001, 0.01, 0.001, 0.0001, format="%.4f")
batch_size = st.sidebar.slider('Размер пакета', 8, 128, 64, 8)
pred_steps = st.sidebar.slider('Количество шагов для прогноза', 30, 200, 100, 10)

# Загрузка данных
st.header('Загрузка данных')
st.info("""
📁 **Поддерживаемые форматы:**
- CSV файлы (с разделителями: запятая, точка с запятой, табуляция)
- Excel файлы (.xlsx)

💡 **Совет:** Если ваш CSV файл использует точку с запятой (;) как разделитель, он будет автоматически обработан.
""")
uploaded_file = st.file_uploader("Выберите файл", type=["csv", "xlsx"])

if uploaded_file is not None:
    try:
        # Загрузка данных через API
        result = upload_data(uploaded_file)
        
        if result["success"]:
            st.success('Данные успешно загружены!')
            
            # Отображение информации о данных
            data_info = result["data_info"]
            st.write(f"Размер данных: {data_info['shape']}")
            st.write(f"Столбцы: {', '.join(data_info['columns'])}")
            
            # Выбор столбцов
            st.header('Выбор данных')
            st.write('Выберите столбец с ценой/значением для прогнозирования:')
            price_column = st.selectbox('Столбец со значением', data_info['columns'])
            
            # Доля данных для обучения
            train_ratio = st.slider('Доля данных для обучения', 0.5, 0.95, 0.9, 0.05)
            
            # Кнопка для подготовки данных
            if st.button('Подготовить данные'):
                with st.spinner('Подготовка данных...'):
                    prepare_result = prepare_data(price_column, train_ratio)
                    
                    if prepare_result["success"]:
                        st.success('Данные успешно подготовлены!')
                        st.write(f"Размер обучающей выборки: {prepare_result['data_info']['train_size']}")
                        st.write(f"Размер тестовой выборки: {prepare_result['data_info']['val_size']}")
                        
                        # Выбор моделей для обучения
                        st.header('Выбор моделей')
                        available_models = list(model_options.keys())
                        default_models = available_models[:2] if len(available_models) >= 2 else available_models
                        
                        selected_models = st.multiselect(
                            'Выберите модели для обучения',
                            available_models,
                            default=default_models
                        )
                        
                        # Обучение моделей
                        if st.button('Запустить обучение и прогнозирование'):
                            if len(selected_models) > 0:
                                results = []
                                model_paths = []
                                
                                progress_bar = st.progress(0)
                                status_text = st.empty()
                                
                                for i, model_name in enumerate(selected_models):
                                    status_text.text(f'Обучение модели {model_name} ({i+1}/{len(selected_models)})')
                                    
                                    # Параметры модели
                                    model_params = {
                                        "n_embd": n_embd,
                                        "n_layer": n_layer,
                                        "dropout": dropout,
                                        "n_head": n_head,
                                        "block_size": block_size,
                                        "kernel_size": kernel_size
                                    }
                                    
                                    # Параметры обучения
                                    training_params = {
                                        "max_iters": max_iters,
                                        "eval_interval": eval_interval,
                                        "learning_rate": learning_rate,
                                        "batch_size": batch_size,
                                        "pred_steps": pred_steps
                                    }
                                    
                                    # Параметры данных
                                    data_params = {
                                        "price_column": price_column,
                                        "train_ratio": train_ratio
                                    }
                                    
                                    # Обучение модели
                                    train_result = train_model(
                                        model_name, model_params, training_params, 
                                        data_params, use_optimal_params
                                    )
                                    
                                    if train_result["success"]:
                                        results.append({
                                            "model": model_name,
                                            "metrics": train_result["metrics"],
                                            "model_path": train_result["model_path"]
                                        })
                                        model_paths.append(train_result["model_path"])
                                    else:
                                        st.error(f"Ошибка при обучении {model_name}: {train_result.get('error', 'Неизвестная ошибка')}")
                                    
                                    progress_bar.progress((i + 1) / len(selected_models))
                                
                                status_text.text('Обучение завершено!')
                                
                                # Отображение результатов
                                if results:
                                    st.header('Результаты обучения')
                                    
                                    # Таблица результатов
                                    results_df = pd.DataFrame([
                                        {
                                            "Модель": result["model"],
                                            "MSE": result["metrics"]["mse"],
                                            "RMSE": result["metrics"]["rmse"],
                                            "MAPE": result["metrics"]["mape"]
                                        }
                                        for result in results
                                    ])
                                    
                                    st.dataframe(results_df)
                                    
                                    # Скачивание результатов
                                    st.markdown(
                                        get_table_download_link(results_df, 'training_results.csv', 'Скачать результаты обучения'),
                                        unsafe_allow_html=True
                                    )
                                    
                                    # Информация о сохраненных моделях
                                    st.header('Сохраненные модели')
                                    for result in results:
                                        st.write(f'{result["model"]}: {result["model_path"]}')
                            else:
                                st.error('Выберите хотя бы одну модель для обучения')
                    else:
                        st.error(f'Ошибка при подготовке данных: {prepare_result.get("error", "Неизвестная ошибка")}')
        else:
            st.error(f'Ошибка при загрузке данных: {result.get("error", "Неизвестная ошибка")}')
            
    except Exception as e:
        st.error(f'Произошла ошибка: {str(e)}')

# Grid Search
st.header('Автоматический перебор параметров (Grid Search)')
st.write('Выберите модели для автоматического подбора параметров.')

# Получаем список доступных моделей
available_models = list(model_options.keys())
default_model = available_models[0] if available_models else None

grid_models = st.multiselect(
    'Выберите модели для перебора параметров',
    available_models,
    default=[default_model] if default_model else None
)

use_optimal_params_grid = st.checkbox("Использовать оптимальные параметры для базового перебора", value=True)

if st.button('Автоматический перебор параметров'):
    if len(grid_models) == 0:
        st.warning('Выберите хотя бы одну модель для перебора параметров!')
    else:
        with st.spinner('Выполняется перебор параметров...'):
            grid_result = grid_search(grid_models, use_optimal_params_grid)
            
            if grid_result["success"]:
                st.success('Перебор параметров завершен!')
                
                # Отображение результатов
                if grid_result["results"]:
                    results_df = pd.DataFrame(grid_result["results"])
                    st.dataframe(results_df)
                    
                    # Скачивание результатов
                    st.markdown(
                        get_table_download_link(results_df, 'grid_search_results.csv', 'Скачать результаты перебора'),
                        unsafe_allow_html=True
                    )
                    
                    # Лучшие результаты по каждой модели
                    st.subheader('Лучшие результаты по каждой модели')
                    best_results = []
                    
                    for model in grid_models:
                        model_results = results_df[results_df['model'] == model]
                        if not model_results.empty:
                            best_idx = model_results['mse'].idxmin()
                            best_results.append(model_results.loc[best_idx])
                    
                    if best_results:
                        best_df = pd.DataFrame(best_results)
                        st.dataframe(best_df)
                else:
                    st.warning('Не удалось получить результаты перебора параметров')
            else:
                st.error(f'Ошибка при переборе параметров: {grid_result.get("error", "Неизвестная ошибка")}')

# Информация о приложении
st.sidebar.markdown('---')
st.sidebar.subheader('О приложении')
st.sidebar.info('''
Это приложение позволяет делать прогнозирование временных рядов с использованием различных моделей глубокого обучения.

Доступные модели:
- RNN (рекуррентная нейронная сеть)
- LSTM (долгая краткосрочная память)
- GRU (управляемый рекуррентный блок)
- CNN+RNN/LSTM/GRU (CNN + рекуррентные сети)
- CNN+Transformer (CNN + трансформер)
''')

# Информация о системе
st.sidebar.subheader('Информация о системе')
try:
    system_info = requests.get(f"{API_BASE_URL.replace('/api/v1', '')}/system-info").json()
    st.sidebar.write(f"Устройство: {system_info['device']}")
    st.sidebar.write(f"PyTorch: {system_info['torch_version']}")
    if system_info['cuda_available']:
        st.sidebar.write(f"CUDA: {system_info['cuda_device_name']}")
    else:
        st.sidebar.write("CUDA: недоступна")
except:
    st.sidebar.write("Информация о системе недоступна") 