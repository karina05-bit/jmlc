from fastapi import APIRouter, UploadFile, File, HTTPException, Depends
from typing import Dict, Any
import torch

from ..schemas.models import DataLoadResponse, DataInfo
from ..services import data_service

router = APIRouter(prefix="/data", tags=["data"])


@router.post("/upload", response_model=DataLoadResponse)
async def upload_data(file: UploadFile = File(...)):
    """
    Загружает данные из файла
    
    Поддерживаемые форматы: CSV, Excel
    
    Для CSV файлов автоматически определяются разделители:
    - Запятая (,)
    - Точка с запятой (;)
    - Табуляция (\t)
    - Автоматическое определение
    """
    try:
        # Проверяем тип файла
        if not file.filename.endswith(('.csv', '.xlsx')):
            raise HTTPException(
                status_code=400, 
                detail="Неподдерживаемый формат файла. Поддерживаются только CSV и Excel файлы."
            )
        
        # Читаем содержимое файла
        file_content = await file.read()
        
        # Загружаем данные
        result = data_service.load_data(file_content, file.filename)
        
        if not result["success"]:
            raise HTTPException(status_code=400, detail=result["error"])
        
        # Формируем ответ
        data_info = DataInfo(
            loaded=True,
            columns=result["columns"],
            shape=result["shape"],
            train_size=0,  # Пока данные не подготовлены
            val_size=0
        )
        
        return DataLoadResponse(
            success=True,
            data_info=data_info
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка при загрузке файла: {str(e)}")


@router.post("/prepare", response_model=DataLoadResponse)
async def prepare_data(price_column: str, train_ratio: float = 0.9):
    """
    Подготавливает данные для обучения
    
    Args:
        price_column: Название столбца с ценой
        train_ratio: Доля данных для обучения (0.5-0.95)
    """
    try:
        if not 0.5 <= train_ratio <= 0.95:
            raise HTTPException(
                status_code=400, 
                detail="train_ratio должен быть в диапазоне [0.5, 0.95]"
            )
        
        # Подготавливаем данные
        result = data_service.prepare_data(price_column, train_ratio)
        
        if not result["success"]:
            raise HTTPException(status_code=400, detail=result["error"])
        
        # Формируем ответ
        data_info = DataInfo(
            loaded=True,
            columns=data_service.original_data.columns.tolist(),
            shape=data_service.original_data.shape,
            train_size=result["train_size"],
            val_size=result["val_size"]
        )
        
        return DataLoadResponse(
            success=True,
            data_info=data_info
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка при подготовке данных: {str(e)}")


@router.get("/info", response_model=DataLoadResponse)
async def get_data_info():
    """
    Возвращает информацию о загруженных данных
    """
    try:
        data_info_dict = data_service.get_data_info()
        
        if not data_info_dict["loaded"]:
            return DataLoadResponse(
                success=True,
                data_info=DataInfo(loaded=False)
            )
        
        data_info = DataInfo(
            loaded=True,
            columns=data_info_dict["columns"],
            shape=data_info_dict["original_shape"],
            train_size=data_info_dict["train_size"],
            val_size=data_info_dict["val_size"]
        )
        
        return DataLoadResponse(
            success=True,
            data_info=data_info
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка при получении информации о данных: {str(e)}")


@router.delete("/clear")
async def clear_data():
    """
    Очищает загруженные данные
    """
    try:
        data_service.original_data = None
        data_service.scaled_data = None
        data_service.train_data = None
        data_service.val_data = None
        
        return {"success": True, "message": "Данные успешно очищены"}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка при очистке данных: {str(e)}") 