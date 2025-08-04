from pydantic import BaseModel, Field, ConfigDict
from typing import List, Optional, Dict, Any
from enum import Enum


class ModelType(str, Enum):
    """Типы доступных моделей"""
    SIMPLE_RNN = "SimpleRNN"
    SIMPLE_LSTM = "SimpleLSTM"
    SIMPLE_GRU = "SimpleGRU"
    SIMPLE_CNN = "SimpleCNN"
    SIMPLE_TRANSFORMER = "SimpleTransformer"
    CNN_RNN = "CNNRNN"
    CNN_GRU = "CNNGRU"
    CNN_LSTM = "CNNLSTM"
    ATTENTION_RNN = "AttentionRNN"
    ATTENTION_LSTM = "AttentionLSTM"
    ATTENTION_GRU = "AttentionGRU"
    CNN_ATTENTION_RNN = "CNNAttentionRNN"
    CNN_ATTENTION_LSTM = "CNNAttentionLSTM"
    CNN_ATTENTION_GRU = "CNNAttentionGRU"
    RNN_CNN = "RNNCNN"
    LSTM_CNN = "LSTMCNN"
    GRU_CNN = "GRUCNN"
    CNN_TRANSFORMER = "CNNTransformer"
    RNN_TRANSFORMER = "RNNTransformer"
    LSTM_TRANSFORMER = "LSTMTransformer"
    GRU_TRANSFORMER = "GRUTransformer"
    CNN_RNN_TRANSFORMER = "CNNRNNTransformer"


class ModelParams(BaseModel):
    """Параметры модели"""
    model_config = ConfigDict(protected_namespaces=())
    
    n_embd: int = Field(default=64, ge=16, le=512, description="Размерность эмбеддинга")
    n_layer: int = Field(default=4, ge=1, le=12, description="Количество слоев")
    dropout: float = Field(default=0.1, ge=0.0, le=0.5, description="Вероятность дропаута")
    n_head: int = Field(default=4, ge=1, le=16, description="Количество голов внимания (для Transformer)")
    block_size: int = Field(default=32, ge=8, le=128, description="Размер контекста")
    kernel_size: int = Field(default=3, ge=3, le=9, description="Размер ядра CNN")


class TrainingParams(BaseModel):
    """Параметры обучения"""
    max_iters: int = Field(default=1000, ge=100, le=10000, description="Количество итераций обучения")
    eval_interval: int = Field(default=100, ge=10, le=1000, description="Интервал оценки")
    learning_rate: float = Field(default=0.001, ge=0.0001, le=0.01, description="Скорость обучения")
    batch_size: int = Field(default=64, ge=8, le=256, description="Размер пакета")
    pred_steps: int = Field(default=100, ge=10, le=500, description="Количество шагов для прогноза")


class DataParams(BaseModel):
    """Параметры данных"""
    price_column: str = Field(..., description="Название столбца с ценой")
    train_ratio: float = Field(default=0.9, ge=0.5, le=0.95, description="Доля данных для обучения")


class TrainingRequest(BaseModel):
    """Запрос на обучение модели"""
    model_config = ConfigDict(protected_namespaces=())
    
    model_name: ModelType = Field(..., description="Название модели")
    model_params: ModelParams = Field(default_factory=ModelParams, description="Параметры модели")
    training_params: TrainingParams = Field(default_factory=TrainingParams, description="Параметры обучения")
    data_params: DataParams = Field(..., description="Параметры данных")
    use_optimal_params: bool = Field(default=False, description="Использовать оптимальные параметры")


class TrainingResponse(BaseModel):
    """Ответ на запрос обучения"""
    success: bool = Field(..., description="Успешность операции")
    model_path: Optional[str] = Field(None, description="Путь к сохраненной модели")
    metrics: Optional[Dict[str, float]] = Field(None, description="Метрики качества")
    training_history: Optional[Dict[str, List[float]]] = Field(None, description="История обучения")
    error: Optional[str] = Field(None, description="Сообщение об ошибке")


class PredictionRequest(BaseModel):
    """Запрос на прогнозирование"""
    model_config = ConfigDict(protected_namespaces=())
    
    model_path: str = Field(..., description="Путь к модели")
    model_name: ModelType = Field(..., description="Название модели")
    model_params: ModelParams = Field(..., description="Параметры модели")
    steps: int = Field(default=100, ge=1, le=500, description="Количество шагов для прогноза")


class PredictionResponse(BaseModel):
    """Ответ на запрос прогнозирования"""
    success: bool = Field(..., description="Успешность операции")
    forecast: Optional[List[float]] = Field(None, description="Прогноз")
    metrics: Optional[Dict[str, float]] = Field(None, description="Метрики качества")
    error: Optional[str] = Field(None, description="Сообщение об ошибке")


class ModelInfo(BaseModel):
    """Информация о модели"""
    name: str = Field(..., description="Название модели")
    class_name: str = Field(..., description="Название класса")
    description: str = Field(..., description="Описание модели")


class ModelsListResponse(BaseModel):
    """Список доступных моделей"""
    models: List[ModelInfo] = Field(..., description="Список моделей")


class DataInfo(BaseModel):
    """Информация о данных"""
    loaded: bool = Field(..., description="Загружены ли данные")
    columns: Optional[List[str]] = Field(None, description="Столбцы данных")
    shape: Optional[tuple] = Field(None, description="Размерность данных")
    train_size: Optional[int] = Field(None, description="Размер обучающей выборки")
    val_size: Optional[int] = Field(None, description="Размер валидационной выборки")


class DataLoadResponse(BaseModel):
    """Ответ на загрузку данных"""
    success: bool = Field(..., description="Успешность операции")
    data_info: Optional[DataInfo] = Field(None, description="Информация о данных")
    error: Optional[str] = Field(None, description="Сообщение об ошибке")


class GridSearchRequest(BaseModel):
    """Запрос на перебор параметров"""
    models: List[ModelType] = Field(..., description="Список моделей для перебора")
    use_optimal_params: bool = Field(default=True, description="Использовать оптимальные параметры")


class GridSearchResult(BaseModel):
    """Результат перебора параметров"""
    model: str = Field(..., description="Название модели")
    block_size: int = Field(..., description="Размер контекста")
    n_embd: int = Field(..., description="Размерность эмбеддинга")
    n_layer: int = Field(..., description="Количество слоев")
    learning_rate: float = Field(..., description="Скорость обучения")
    dropout: float = Field(..., description="Вероятность дропаута")
    pred_steps: int = Field(..., description="Количество шагов для прогноза")
    batch_size: int = Field(..., description="Размер пакета")
    mse: float = Field(..., description="Среднеквадратичная ошибка")
    rmse: float = Field(..., description="Корень из среднеквадратичной ошибки")
    mape: float = Field(..., description="Средняя абсолютная процентная ошибка")


class GridSearchResponse(BaseModel):
    """Ответ на перебор параметров"""
    success: bool = Field(..., description="Успешность операции")
    results: Optional[List[GridSearchResult]] = Field(None, description="Результаты перебора")
    error: Optional[str] = Field(None, description="Сообщение об ошибке") 