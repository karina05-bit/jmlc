from fastapi import APIRouter, HTTPException, Depends
from typing import Dict, Any, List
import torch

from ..schemas.models import (
    ModelsListResponse, ModelInfo, TrainingRequest, TrainingResponse,
    PredictionRequest, PredictionResponse, GridSearchRequest, GridSearchResponse,
    GridSearchResult
)
from ..services import model_service, data_service
from ..utils.optimal_params import get_optimal_params

router = APIRouter(prefix="/models", tags=["models"])


@router.get("/list", response_model=ModelsListResponse)
async def get_available_models():
    """
    Возвращает список доступных моделей
    """
    try:
        models = []
        for model_name in model_service.get_available_models():
            model_info = model_service.get_model_info(model_name)
            if "error" not in model_info:
                models.append(ModelInfo(
                    name=model_info["name"],
                    class_name=model_info["class"],
                    description=model_info["docstring"]
                ))
        
        return ModelsListResponse(models=models)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка при получении списка моделей: {str(e)}")


@router.get("/{model_name}/info", response_model=ModelInfo)
async def get_model_info(model_name: str):
    """
    Возвращает информацию о конкретной модели
    """
    try:
        model_info = model_service.get_model_info(model_name)
        
        if "error" in model_info:
            raise HTTPException(status_code=404, detail=model_info["error"])
        
        return ModelInfo(
            name=model_info["name"],
            class_name=model_info["class"],
            description=model_info["docstring"]
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка при получении информации о модели: {str(e)}")


@router.post("/train", response_model=TrainingResponse)
async def train_model(request: TrainingRequest):
    """
    Обучает модель на загруженных данных
    """
    try:
        # Проверяем, что данные загружены и подготовлены
        data_info = data_service.get_data_info()
        if not data_info["loaded"] or data_service.train_data is None:
            raise HTTPException(
                status_code=400, 
                detail="Данные не загружены или не подготовлены. Сначала загрузите и подготовьте данные."
            )
        
        # Получаем параметры модели
        model_params = request.model_params.dict()
        training_params = request.training_params.dict()
        
        # Если нужно использовать оптимальные параметры
        if request.use_optimal_params:
            optimal_params = get_optimal_params(request.model_name.value)
            if optimal_params:
                # Обновляем параметры оптимальными значениями
                for key, value in optimal_params.items():
                    if key in model_params:
                        model_params[key] = value
                    if key in training_params:
                        training_params[key] = value
        
        # Создаем модель
        model = model_service.create_model(request.model_name.value, model_params)
        
        # Обучаем модель
        training_result = model_service.train_model(model, data_service, training_params)
        
        # Делаем прогноз
        last_block = data_service.scaled_data[-training_params["block_size"]:]
        forecast = model_service.predict_future(
            model, last_block, training_params["pred_steps"], training_params["block_size"]
        )
        
        # Оцениваем качество
        evaluation = model_service.evaluate_forecast(
            forecast, data_service.val_data, data_service, training_params["block_size"]
        )
        
        # Сохраняем модель
        model_path = model_service.save_model(model, request.model_name.value)
        
        return TrainingResponse(
            success=True,
            model_path=model_path,
            metrics={
                "mse": evaluation["mse"],
                "rmse": evaluation["rmse"],
                "mape": evaluation["mape"]
            },
            training_history={
                "train_losses": training_result["train_losses"],
                "val_losses": training_result["val_losses"]
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка при обучении модели: {str(e)}")


@router.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """
    Делает прогноз с использованием сохраненной модели
    """
    try:
        # Проверяем, что данные загружены
        data_info = data_service.get_data_info()
        if not data_info["loaded"] or data_service.scaled_data is None:
            raise HTTPException(
                status_code=400, 
                detail="Данные не загружены. Сначала загрузите данные."
            )
        
        # Загружаем модель
        model_params = request.model_params.dict()
        model = model_service.load_model(request.model_name.value, model_params, request.model_path)
        
        # Делаем прогноз
        last_block = data_service.scaled_data[-model_params["block_size"]:]
        forecast = model_service.predict_future(
            model, last_block, request.steps, model_params["block_size"]
        )
        
        # Оцениваем качество, если есть валидационные данные
        metrics = None
        if data_service.val_data is not None:
            evaluation = model_service.evaluate_forecast(
                forecast, data_service.val_data, data_service, model_params["block_size"]
            )
            metrics = {
                "mse": evaluation["mse"],
                "rmse": evaluation["rmse"],
                "mape": evaluation["mape"]
            }
        
        return PredictionResponse(
            success=True,
            forecast=forecast.tolist(),
            metrics=metrics
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка при прогнозировании: {str(e)}")


@router.post("/grid-search", response_model=GridSearchResponse)
async def grid_search(request: GridSearchRequest):
    """
    Выполняет перебор параметров для выбранных моделей
    """
    try:
        # Проверяем, что данные загружены и подготовлены
        data_info = data_service.get_data_info()
        if not data_info["loaded"] or data_service.train_data is None:
            raise HTTPException(
                status_code=400, 
                detail="Данные не загружены или не подготовлены. Сначала загрузите и подготовьте данные."
            )
        
        results = []
        
        for model_name in request.models:
            if request.use_optimal_params:
                # Используем оптимальные параметры + вариации
                optimal_params = get_optimal_params(model_name.value)
                if optimal_params:
                    variations = [
                        optimal_params,
                        {**optimal_params, "learning_rate": optimal_params.get("learning_rate", 0.001) * 1.5},
                        {**optimal_params, "learning_rate": optimal_params.get("learning_rate", 0.001) * 0.5},
                        {**optimal_params, "dropout": min(optimal_params.get("dropout", 0.1) + 0.1, 0.5)},
                        {**optimal_params, "dropout": max(optimal_params.get("dropout", 0.1) - 0.1, 0.0)},
                        {**optimal_params, "n_embd": int(optimal_params.get("n_embd", 64) * 1.5)},
                        {**optimal_params, "n_embd": max(int(optimal_params.get("n_embd", 64) * 0.75), 32)},
                        {**optimal_params, "n_layer": min(optimal_params.get("n_layer", 2) + 1, 8)},
                        {**optimal_params, "n_layer": max(optimal_params.get("n_layer", 2) - 1, 1)}
                    ]
                    
                    for params in variations:
                        try:
                            # Создаем модель
                            model = model_service.create_model(model_name.value, params)
                            
                            # Быстрое обучение (100 итераций)
                            training_params = {
                                "max_iters": 100,
                                "eval_interval": 50,
                                "learning_rate": params.get("learning_rate", 0.001),
                                "block_size": params.get("block_size", 32),
                                "batch_size": params.get("batch_size", 64)
                            }
                            
                            model_service.train_model(model, data_service, training_params)
                            
                            # Прогноз
                            last_block = data_service.scaled_data[-params["block_size"]:]
                            forecast = model_service.predict_future(
                                model, last_block, params.get("pred_steps", 30), params["block_size"]
                            )
                            
                            # Оценка
                            evaluation = model_service.evaluate_forecast(
                                forecast, data_service.val_data, data_service, params["block_size"]
                            )
                            
                            results.append(GridSearchResult(
                                model=model_name.value,
                                block_size=params.get("block_size", 32),
                                n_embd=params.get("n_embd", 64),
                                n_layer=params.get("n_layer", 2),
                                learning_rate=params.get("learning_rate", 0.001),
                                dropout=params.get("dropout", 0.1),
                                pred_steps=params.get("pred_steps", 30),
                                batch_size=params.get("batch_size", 64),
                                mse=evaluation["mse"],
                                rmse=evaluation["rmse"],
                                mape=evaluation["mape"]
                            ))
                            
                        except Exception as e:
                            # Пропускаем неудачные комбинации
                            continue
            else:
                # Обычный перебор параметров
                param_combinations = [
                    {"block_size": 16, "n_embd": 32, "n_layer": 2, "learning_rate": 0.001, "dropout": 0.0},
                    {"block_size": 32, "n_embd": 64, "n_layer": 4, "learning_rate": 0.0005, "dropout": 0.1},
                    {"block_size": 16, "n_embd": 64, "n_layer": 2, "learning_rate": 0.001, "dropout": 0.2},
                ]
                
                for params in param_combinations:
                    try:
                        # Создаем модель
                        model = model_service.create_model(model_name.value, params)
                        
                        # Быстрое обучение
                        training_params = {
                            "max_iters": 100,
                            "eval_interval": 50,
                            "learning_rate": params["learning_rate"],
                            "block_size": params["block_size"],
                            "batch_size": 64
                        }
                        
                        model_service.train_model(model, data_service, training_params)
                        
                        # Прогноз
                        last_block = data_service.scaled_data[-params["block_size"]:]
                        forecast = model_service.predict_future(
                            model, last_block, 30, params["block_size"]
                        )
                        
                        # Оценка
                        evaluation = model_service.evaluate_forecast(
                            forecast, data_service.val_data, data_service, params["block_size"]
                        )
                        
                        results.append(GridSearchResult(
                            model=model_name.value,
                            block_size=params["block_size"],
                            n_embd=params["n_embd"],
                            n_layer=params["n_layer"],
                            learning_rate=params["learning_rate"],
                            dropout=params["dropout"],
                            pred_steps=30,
                            batch_size=64,
                            mse=evaluation["mse"],
                            rmse=evaluation["rmse"],
                            mape=evaluation["mape"]
                        ))
                        
                    except Exception as e:
                        # Пропускаем неудачные комбинации
                        continue
        
        return GridSearchResponse(
            success=True,
            results=results
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка при переборе параметров: {str(e)}") 