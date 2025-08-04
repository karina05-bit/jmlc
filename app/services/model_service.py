import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
import os
from datetime import datetime
import math
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error

from ..models.neural_models import MODEL_REGISTRY


class ModelService:
    """Сервис для работы с нейронными моделями"""
    
    def __init__(self, device: str = 'cpu'):
        self.device = device
        self.models_dir = 'models'
        self.ensure_models_dir()
        
    def ensure_models_dir(self):
        """Создает директорию для моделей, если она не существует"""
        if not os.path.exists(self.models_dir):
            os.makedirs(self.models_dir)
    
    def create_model(self, model_name: str, model_params: Dict[str, Any]) -> nn.Module:
        """
        Создает модель по имени и параметрам
        
        Args:
            model_name: Название модели
            model_params: Параметры модели
            
        Returns:
            Созданная модель
        """
        if model_name not in MODEL_REGISTRY:
            raise ValueError(f"Неизвестная модель: {model_name}")
        
        model_class = MODEL_REGISTRY[model_name]
        
        # Извлекаем параметры
        n_embd = model_params.get('n_embd', 64)
        n_layer = model_params.get('n_layer', 4)
        dropout = model_params.get('dropout', 0.1)
        n_head = model_params.get('n_head', 4)
        block_size = model_params.get('block_size', 32)
        kernel_size = model_params.get('kernel_size', 3)
        
        # Создаем модель с соответствующими параметрами
        if model_name in ['SimpleTransformer', 'CNNTransformer', 'RNNTransformer', 
                         'LSTMTransformer', 'GRUTransformer', 'CNNRNNTransformer']:
            model = model_class(n_embd=n_embd, n_layer=n_layer, n_head=n_head, 
                              block_size=block_size, dropout=dropout, kernel_size=kernel_size)
        elif model_name in ['SimpleCNN', 'CNNRNN', 'CNNGRU', 'CNNLSTM', 
                           'CNNAttentionRNN', 'CNNAttentionLSTM', 'CNNAttentionGRU',
                           'RNNCNN', 'LSTMCNN', 'GRUCNN']:
            model = model_class(n_embd=n_embd, n_layer=n_layer, dropout=dropout, kernel_size=kernel_size)
        else:
            model = model_class(n_embd=n_embd, n_layer=n_layer, dropout=dropout)
        
        return model.to(self.device)
    
    def train_model(self, model: nn.Module, data_service, training_params: Dict[str, Any]) -> Dict[str, Any]:
        """
        Обучает модель
        
        Args:
            model: Модель для обучения
            data_service: Сервис данных
            training_params: Параметры обучения
            
        Returns:
            Результаты обучения
        """
        # Извлекаем параметры обучения
        max_iters = training_params.get('max_iters', 1000)
        eval_interval = training_params.get('eval_interval', 100)
        learning_rate = training_params.get('learning_rate', 0.001)
        block_size = training_params.get('block_size', 32)
        batch_size = training_params.get('batch_size', 64)
        
        # Оптимизатор
        optimizer = optim.AdamW(model.parameters(), lr=learning_rate)
        
        # История обучения
        train_losses = []
        val_losses = []
        
        # Обучение
        for iter in range(max_iters):
            # Получаем батч
            xb, yb = data_service.get_batch('train', block_size, batch_size, self.device)
            
            # Прямой проход
            preds, loss = model(xb, yb)
            
            # Обратное распространение
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Оценка
            if iter % eval_interval == 0 or iter == max_iters - 1:
                model.eval()
                with torch.no_grad():
                    train_loss = 0
                    val_loss = 0
                    
                    # Оценка на обучающей выборке
                    for _ in range(10):
                        xb_train, yb_train = data_service.get_batch('train', block_size, batch_size, self.device)
                        _, loss_train = model(xb_train, yb_train)
                        train_loss += loss_train.item()
                    
                    # Оценка на валидационной выборке
                    for _ in range(10):
                        xb_val, yb_val = data_service.get_batch('val', block_size, batch_size, self.device)
                        _, loss_val = model(xb_val, yb_val)
                        val_loss += loss_val.item()
                    
                    train_loss /= 10
                    val_loss /= 10
                    
                    train_losses.append(train_loss)
                    val_losses.append(val_loss)
                
                model.train()
        
        return {
            "train_losses": train_losses,
            "val_losses": val_losses,
            "final_train_loss": train_losses[-1] if train_losses else None,
            "final_val_loss": val_losses[-1] if val_losses else None
        }
    
    def predict_future(self, model: nn.Module, context: torch.Tensor, steps: int, block_size: int) -> np.ndarray:
        """
        Делает прогноз на будущие значения
        
        Args:
            model: Обученная модель
            context: Контекст для прогноза
            steps: Количество шагов для прогноза
            block_size: Размер контекста
            
        Returns:
            Прогноз
        """
        model.eval()
        with torch.no_grad():
            generated = context.clone().detach().to(self.device)
            
            for _ in range(steps):
                inp = generated[-block_size:].unsqueeze(0).unsqueeze(-1)
                pred, _ = model(inp)
                next_val = pred[0, -1, 0]
                generated = torch.cat([generated, next_val.unsqueeze(0)], dim=0)
            
            return generated.cpu().numpy()
    
    def evaluate_forecast(self, forecast: np.ndarray, val_data: torch.Tensor, 
                        data_service, block_size: int) -> Dict[str, float]:
        """
        Оценивает качество прогноза
        
        Args:
            forecast: Прогноз
            val_data: Валидационные данные
            data_service: Сервис данных
            block_size: Размер контекста
            
        Returns:
            Метрики качества
        """
        forecast_generated = forecast[block_size:]
        forecast_prices = data_service.inverse_transform(forecast_generated)
        
        true_vals = val_data[-len(forecast_generated):].cpu().numpy().reshape(-1, 1)
        
        if len(true_vals) < len(forecast_generated):
            forecast_prices = forecast_prices[:len(true_vals)]
        else:
            true_vals = true_vals[:len(forecast_generated)]
        
        true_vals_inv = data_service.inverse_transform(true_vals)
        
        mse = mean_squared_error(true_vals_inv, forecast_prices)
        rmse = math.sqrt(mse)
        mape = mean_absolute_percentage_error(true_vals_inv, forecast_prices) * 100
        
        return {
            "mse": mse,
            "rmse": rmse,
            "mape": mape,
            "forecast_prices": forecast_prices.tolist(),
            "true_prices": true_vals_inv.tolist()
        }
    
    def save_model(self, model: nn.Module, model_name: str) -> str:
        """
        Сохраняет модель
        
        Args:
            model: Модель для сохранения
            model_name: Название модели
            
        Returns:
            Путь к сохраненной модели
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f'{model_name}_{timestamp}.pth'
        filepath = os.path.join(self.models_dir, filename)
        
        torch.save(model.state_dict(), filepath)
        return filepath
    
    def load_model(self, model_name: str, model_params: Dict[str, Any], filepath: str) -> nn.Module:
        """
        Загружает модель
        
        Args:
            model_name: Название модели
            model_params: Параметры модели
            filepath: Путь к файлу модели
            
        Returns:
            Загруженная модель
        """
        model = self.create_model(model_name, model_params)
        model.load_state_dict(torch.load(filepath, map_location=self.device))
        return model
    
    def get_available_models(self) -> List[str]:
        """Возвращает список доступных моделей"""
        return list(MODEL_REGISTRY.keys())
    
    def get_model_info(self, model_name: str) -> Dict[str, Any]:
        """Возвращает информацию о модели"""
        if model_name not in MODEL_REGISTRY:
            return {"error": f"Модель {model_name} не найдена"}
        
        model_class = MODEL_REGISTRY[model_name]
        return {
            "name": model_name,
            "class": model_class.__name__,
            "docstring": model_class.__doc__ or "Нет описания"
        } 