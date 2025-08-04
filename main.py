from tapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import torch
import uvicorn

from app.routers import data_router, models_router

# Создание FastAPI приложения
app = FastAPI(
    title="Прогнозирование временных рядов API",
    description="API для прогнозирования временных рядов с использованием различных нейронных сетей",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Настройка CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # В продакшене замените на конкретные домены
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Подключение роутеров
app.include_router(data_router.router, prefix="/api/v1")
app.include_router(models_router.router, prefix="/api/v1")

# Обработчик ошибок
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    return JSONResponse(
        status_code=500,
        content={"success": False, "error": f"Внутренняя ошибка сервера: {str(exc)}"}
    )

# Корневой эндпоинт
@app.get("/")
async def root():
    """Корневой эндпоинт с информацией о приложении"""
    return {
        "message": "API для прогнозирования временных рядов",
        "version": "1.0.0",
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "docs": "/docs",
        "redoc": "/redoc"
    }

# Эндпоинт для проверки здоровья
@app.get("/health")
async def health_check():
    """Проверка здоровья приложения"""
    return {
        "status": "healthy",
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "torch_version": torch.__version__
    }

# Эндпоинт для получения информации о системе
@app.get("/system-info")
async def system_info():
    """Информация о системе"""
    return {
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    }

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8009,
        reload=True,
        log_level="info"
    ) 