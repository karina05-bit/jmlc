import torch
import torch.nn as nn
import torch.nn.functional as F
from abc import ABC, abstractmethod
from typing import Optional, Tuple


class BaseModel(nn.Module, ABC):
    """Базовый класс для всех моделей прогнозирования временных рядов"""
    
    def __init__(self, n_embd: int, n_layer: int, dropout: float = 0.1):
        super().__init__()
        self.n_embd = n_embd
        self.n_layer = n_layer
        self.dropout = dropout
        
    @abstractmethod
    def forward(self, x: torch.Tensor, targets: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Прямой проход модели
        
        Args:
            x: Входные данные [batch_size, seq_len, features]
            targets: Целевые значения [batch_size, seq_len, features]
            
        Returns:
            Tuple[predictions, loss]
        """
        pass
    
    def get_model_info(self) -> dict:
        """Возвращает информацию о модели"""
        return {
            "model_type": self.__class__.__name__,
            "n_embd": self.n_embd,
            "n_layer": self.n_layer,
            "dropout": self.dropout,
            "total_params": sum(p.numel() for p in self.parameters()),
            "trainable_params": sum(p.numel() for p in self.parameters() if p.requires_grad)
        } 