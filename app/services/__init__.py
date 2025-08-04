import torch
from .data_service import DataService
from .model_service import ModelService

# Глобальные экземпляры сервисов
data_service = DataService()
model_service = ModelService(device='cuda' if torch.cuda.is_available() else 'cpu') 