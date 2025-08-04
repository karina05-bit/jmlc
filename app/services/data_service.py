import pandas as pd
import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler
from typing import Tuple, Optional, Dict, Any
import io


class DataService:
    """Сервис для работы с данными временных рядов"""
    
    def __init__(self):
        self.scaler = MinMaxScaler()
        self.original_data = None
        self.scaled_data = None
        self.train_data = None
        self.val_data = None
        
    def load_data(self, file_content: bytes, filename: str) -> Dict[str, Any]:
        """
        Загружает данные из файла
        
        Args:
            file_content: Содержимое файла в байтах
            filename: Имя файла
            
        Returns:
            Словарь с информацией о данных
        """
        try:
            # Определяем тип файла по расширению
            if filename.endswith('.csv'):
                # Читаем первые несколько строк для определения разделителя
                content_str = file_content.decode('utf-8')
                first_lines = content_str.split('\n')[:3]
                
                # Определяем разделитель по первой строке
                if first_lines and len(first_lines[0]) > 0:
                    first_line = first_lines[0]
                    if ';' in first_line:
                        separator = ';'
                    elif ',' in first_line:
                        separator = ','
                    elif '\t' in first_line:
                        separator = '\t'
                    else:
                        separator = ','  # По умолчанию
                else:
                    separator = ','
                
                # Читаем файл с определенным разделителем
                df = pd.read_csv(io.BytesIO(file_content), sep=separator)
            elif filename.endswith('.xlsx'):
                df = pd.read_excel(io.BytesIO(file_content))
            else:
                raise ValueError("Неподдерживаемый формат файла. Поддерживаются только CSV и Excel файлы.")
            
            # Проверяем, что данные не пустые
            if df.empty:
                raise ValueError("Файл не содержит данных")
            
            self.original_data = df
            
            return {
                "success": True,
                "columns": df.columns.tolist(),
                "shape": df.shape,
                "head": df.head().to_dict(),
                "dtypes": df.dtypes.to_dict()
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }
    
    def prepare_data(self, price_column: str, train_ratio: float = 0.9) -> Dict[str, Any]:
        """
        Подготавливает данные для обучения
        
        Args:
            price_column: Название столбца с ценой
            train_ratio: Доля данных для обучения
            
        Returns:
            Словарь с результатами подготовки
        """
        try:
            if self.original_data is None:
                raise ValueError("Данные не загружены")
            
            if price_column not in self.original_data.columns:
                raise ValueError(f"Столбец '{price_column}' не найден в данных")
            
            # Проверка на числовой формат
            prices = self.original_data[price_column].values
            
            # Попытка преобразовать строки с запятыми в числа
            if self.original_data[price_column].dtype == object:
                prices = np.array([float(str(x).replace(',', '.')) for x in prices])
            
            # Проверка на наличие NaN значений
            if np.isnan(prices).any():
                raise ValueError("Данные содержат NaN значения")
            
            # Нормализация данных
            prices_reshaped = prices.reshape(-1, 1)
            prices_scaled = self.scaler.fit_transform(prices_reshaped).flatten()
            
            # Преобразование в тензор
            self.scaled_data = torch.tensor(prices_scaled, dtype=torch.float32)
            
            # Разделение на обучающую и тестовую выборки
            n = int(train_ratio * len(self.scaled_data))
            self.train_data = self.scaled_data[:n]
            self.val_data = self.scaled_data[n:]
            
            return {
                "success": True,
                "train_size": len(self.train_data),
                "val_size": len(self.val_data),
                "original_prices": prices.tolist(),
                "scaled_prices": prices_scaled.tolist()
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }
    
    def get_batch(self, split: str, block_size: int, batch_size: int, device: str = 'cpu') -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Получает батч данных для обучения
        
        Args:
            split: 'train' или 'val'
            block_size: Размер контекста
            batch_size: Размер батча
            device: Устройство для тензоров
            
        Returns:
            Tuple с входными данными и целевыми значениями
        """
        data_split = self.train_data if split == 'train' else self.val_data
        
        if len(data_split) < block_size + 1:
            raise ValueError(f"Недостаточно данных для block_size={block_size}")
        
        ix = torch.randint(len(data_split) - block_size - 1, (batch_size,))
        x = torch.stack([data_split[i:i+block_size] for i in ix])
        y = torch.stack([data_split[i+1:i+block_size+1] for i in ix])
        
        return x.unsqueeze(-1).to(device), y.unsqueeze(-1).to(device)
    
    def get_original_prices(self) -> np.ndarray:
        """Возвращает исходные цены"""
        if self.original_data is None:
            raise ValueError("Данные не загружены")
        return self.scaled_data.cpu().numpy()
    
    def inverse_transform(self, scaled_data: np.ndarray) -> np.ndarray:
        """Обратное преобразование нормализованных данных"""
        return self.scaler.inverse_transform(scaled_data.reshape(-1, 1)).flatten()
    
    def get_data_info(self) -> Dict[str, Any]:
        """Возвращает информацию о данных"""
        if self.original_data is None:
            return {"loaded": False}
        
        return {
            "loaded": True,
            "original_shape": self.original_data.shape,
            "train_size": len(self.train_data) if self.train_data is not None else 0,
            "val_size": len(self.val_data) if self.val_data is not None else 0,
            "columns": self.original_data.columns.tolist()
        } 