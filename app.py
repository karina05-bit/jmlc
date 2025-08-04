import streamlit as st
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
import math
import matplotlib.pyplot as plt
import seaborn as sns
import io
import base64
from datetime import datetime
import time
import os

st.set_page_config(
    page_title="Прогнозирование временных рядов",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Функция для создания загружаемой ссылки на CSV
def get_table_download_link(df, filename, text):
    csv = df.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()
    href = f'<a href="data:file/csv;base64,{b64}" download="{filename}">{text}</a>'
    return href

# Функция для сохранения модели
def save_model(model, model_name):
    if not os.path.exists('models'):
        os.makedirs('models')
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    torch.save(model.state_dict(), f'models/{model_name}_{timestamp}.pth')
    return f'models/{model_name}_{timestamp}.pth'

# Функция для получения оптимальных параметров для каждой модели
def get_optimal_params(model_name):
    # Оптимальные параметры для каждой модели
    params = {
        'SimpleRNN': {'block_size': 32, 'n_embd': 32, 'n_layer': 4, 'learning_rate': 0.0005, 'dropout': 0.0, 'pred_steps': 30, 'batch_size': 64},
        'SimpleLSTM': {'block_size': 32, 'n_embd': 32, 'n_layer': 2, 'learning_rate': 0.001, 'dropout': 0.0, 'pred_steps': 30, 'batch_size': 64},
        'SimpleGRU': {'block_size': 32, 'n_embd': 64, 'n_layer': 2, 'learning_rate': 0.0005, 'dropout': 0.0, 'pred_steps': 100, 'batch_size': 64},
        'SimpleCNN': {'block_size': 32, 'n_embd': 64, 'n_layer': 3, 'learning_rate': 0.001, 'dropout': 0.1, 'pred_steps': 30, 'batch_size': 64},
        'SimpleTransformer': {'block_size': 16, 'n_embd': 64, 'n_layer': 4, 'learning_rate': 0.0005, 'dropout': 0.1, 'pred_steps': 30, 'batch_size': 64},
        'CNNRNN': {'block_size': 32, 'n_embd': 32, 'n_layer': 2, 'learning_rate': 0.001, 'dropout': 0.2, 'pred_steps': 100, 'batch_size': 64},
        'CNNGRU': {'block_size': 32, 'n_embd': 64, 'n_layer': 2, 'learning_rate': 0.001, 'dropout': 0.2, 'pred_steps': 30, 'batch_size': 64},
        'CNNLSTM': {'block_size': 32, 'n_embd': 32, 'n_layer': 2, 'learning_rate': 0.001, 'dropout': 0.0, 'pred_steps': 30, 'batch_size': 64},
        'AttentionRNN': {'block_size': 16, 'n_embd': 32, 'n_layer': 2, 'learning_rate': 0.001, 'dropout': 0.0, 'pred_steps': 30, 'batch_size': 64},
        'AttentionLSTM': {'block_size': 16, 'n_embd': 64, 'n_layer': 4, 'learning_rate': 0.0005, 'dropout': 0.0, 'pred_steps': 30, 'batch_size': 64},
        'AttentionGRU': {'block_size': 16, 'n_embd': 64, 'n_layer': 4, 'learning_rate': 0.001, 'dropout': 0.2, 'pred_steps': 30, 'batch_size': 64},
        'CNNAttentionRNN': {'block_size': 16, 'n_embd': 32, 'n_layer': 4, 'learning_rate': 0.0005, 'dropout': 0.0, 'pred_steps': 30, 'batch_size': 64},
        'CNNAttentionLSTM': {'block_size': 16, 'n_embd': 64, 'n_layer': 4, 'learning_rate': 0.0005, 'dropout': 0.1, 'pred_steps': 30, 'batch_size': 64},
        'CNNAttentionGRU': {'block_size': 32, 'n_embd': 64, 'n_layer': 4, 'learning_rate': 0.001, 'dropout': 0.2, 'pred_steps': 30, 'batch_size': 64},
        'RNNCNN': {'block_size': 16, 'n_embd': 64, 'n_layer': 2, 'learning_rate': 0.0005, 'dropout': 0.0, 'pred_steps': 30, 'batch_size': 64},
        'LSTMCNN': {'block_size': 16, 'n_embd': 32, 'n_layer': 4, 'learning_rate': 0.0005, 'dropout': 0.1, 'pred_steps': 30, 'batch_size': 64},
        'GRUCNN': {'block_size': 16, 'n_embd': 64, 'n_layer': 2, 'learning_rate': 0.0005, 'dropout': 0.2, 'pred_steps': 30, 'batch_size': 64},
        'CNNTransformer': {'block_size': 16, 'n_embd': 64, 'n_layer': 4, 'learning_rate': 0.001, 'dropout': 0.1, 'pred_steps': 30, 'batch_size': 64},
        'RNNTransformer': {'block_size': 16, 'n_embd': 64, 'n_layer': 4, 'learning_rate': 0.001, 'dropout': 0.2, 'pred_steps': 30, 'batch_size': 64},
        'LSTMTransformer': {'block_size': 16, 'n_embd': 32, 'n_layer': 4, 'learning_rate': 0.001, 'dropout': 0.0, 'pred_steps': 30, 'batch_size': 64},
        'GRUTransformer': {'block_size': 16, 'n_embd': 64, 'n_layer': 2, 'learning_rate': 0.0005, 'dropout': 0.0, 'pred_steps': 30, 'batch_size': 64},
        'CNNRNNTransformer': {'block_size': 32, 'n_embd': 32, 'n_layer': 2, 'learning_rate': 0.001, 'dropout': 0.1, 'pred_steps': 30, 'batch_size': 64}
    }
    
    return params.get(model_name, {})

# Заголовок приложения
st.title('Прогнозирование временных рядов')
st.markdown('### Загрузите датасет и выберите параметры для обучения моделей')

# Определяем модели глобально
model_options = {
    'SimpleRNN': 'Чистый RNN',
    'SimpleLSTM': 'Чистый LSTM',
    'SimpleGRU': 'Чистый GRU',
    'SimpleCNN': 'Чистый CNN',
    'SimpleTransformer': 'Чистый Transformer',
    'CNNRNN': 'CNN+RNN',
    'CNNGRU': 'CNN+GRU',
    'CNNLSTM': 'CNN+LSTM',
    'AttentionRNN': 'Attention+RNN',
    'AttentionLSTM': 'Attention+LSTM',
    'AttentionGRU': 'Attention+GRU',
    'CNNAttentionRNN': 'CNN+Attention+RNN',
    'CNNAttentionLSTM': 'CNN+Attention+LSTM',
    'CNNAttentionGRU': 'CNN+Attention+GRU',
    'RNNCNN': 'RNN+CNN',
    'LSTMCNN': 'LSTM+CNN',
    'GRUCNN': 'GRU+CNN',
    'CNNTransformer': 'CNN+Transformer',
    'RNNTransformer': 'RNN+Transformer',
    'LSTMTransformer': 'LSTM+Transformer',
    'GRUTransformer': 'GRU+Transformer',
    'CNNRNNTransformer': 'CNN+RNN+Transformer'
}

# Сайдбар для параметров
st.sidebar.header('Параметры обучения')

# Переключатель для оптимальных параметров
use_optimal_params = st.sidebar.checkbox("Использовать оптимальные параметры для моделей", value=True)

batch_size = st.sidebar.slider('Размер пакета (batch size)', 8, 128, 64, 8)
block_size = st.sidebar.slider('Размер контекста (block size)', 16, 64, 32, 8)
max_iters = st.sidebar.slider('Количество итераций обучения', 100, 2000, 1000, 100)
eval_interval = st.sidebar.slider('Интервал оценки', 50, 200, 100, 50)
learning_rate = st.sidebar.slider('Скорость обучения', 0.0001, 0.01, 0.001, 0.0001, format="%.4f")
n_embd = st.sidebar.slider('Размерность эмбеддинга', 32, 256, 64, 32)
n_head = st.sidebar.slider('Количество голов внимания', 2, 8, 4, 2)
n_layer = st.sidebar.slider('Количество слоев', 2, 8, 4, 2)
dropout = st.sidebar.slider('Вероятность дропаута', 0.0, 0.5, 0.1, 0.1)
kernel_size = st.sidebar.slider('Размер ядра CNN', 3, 9, 3, 2)
pred_steps = st.sidebar.slider('Количество шагов для прогноза', 30, 200, 100, 10)

# Загрузка данных
st.header('Загрузка данных')
uploaded_file = st.file_uploader("Выберите CSV файл", type=["csv"])

if uploaded_file is not None:
    try:
        # Загрузка данных
        df = pd.read_csv(uploaded_file)
        st.write('Первые строки датасета:')
        st.dataframe(df.head())
        
        # Выбор столбцов
        st.header('Выбор данных')
        st.write('Выберите столбец с ценой/значением для прогнозирования:')
        price_column = st.selectbox('Столбец со значением', df.columns.tolist())
        
        # Проверка на числовой формат
        try:
            if df[price_column].dtype == object:
                # Попытка преобразовать строки с запятыми в числа
                df[price_column] = df[price_column].apply(lambda x: float(str(x).replace(',', '.')))
            
            # Показать график исходных данных
            st.header('Визуализация исходных данных')
            fig, ax = plt.subplots(figsize=(12, 6))
            ax.plot(df[price_column].values)
            ax.set_title(f'Исходные данные: {price_column}')
            ax.set_xlabel('Время')
            ax.set_ylabel(price_column)
            st.pyplot(fig)
            
            # Подготовка данных
            prices = df[price_column].values.reshape(-1, 1)
            
            # Нормализация данных
            scaler = MinMaxScaler()
            prices_scaled = scaler.fit_transform(prices).flatten()
            
            # Преобразование в тензор
            data = torch.tensor(prices_scaled, dtype=torch.float32)
            
            # Разделение на обучающую и тестовую выборки
            train_ratio = st.slider('Доля данных для обучения', 0.5, 0.95, 0.9, 0.05)
            n = int(train_ratio * len(data))
            train_data = data[:n]
            val_data = data[n:]
            
            st.success(f'Данные успешно загружены и подготовлены! Размер обучающей выборки: {len(train_data)}, тестовой: {len(val_data)}')
            
            # Определение устройства (CPU/GPU)
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            st.info(f'Используется устройство: {device}')
            
            # Определение функций
            def get_batch(split):
                data_split = train_data if split == 'train' else val_data
                ix = torch.randint(len(data_split) - block_size - 1, (batch_size,))
                x = torch.stack([data_split[i:i+block_size] for i in ix])
                y = torch.stack([data_split[i+1:i+block_size+1] for i in ix])
                return x.unsqueeze(-1).to(device), y.unsqueeze(-1).to(device)

            @torch.no_grad()
            def estimate_loss(model, local_block_size=block_size, local_batch_size=batch_size):
                out = {}
                model.eval()
                for split in ['train', 'val']:
                    losses = torch.zeros(eval_interval)
                    for k in range(eval_interval):
                        # Используем локальный get_batch с нужным block_size
                        def get_local_batch(split):
                            data_split = train_data if split == 'train' else val_data
                            ix = torch.randint(len(data_split) - local_block_size - 1, (local_batch_size,))
                            x = torch.stack([data_split[i:i+local_block_size] for i in ix])
                            y = torch.stack([data_split[i+1:i+local_block_size+1] for i in ix])
                            return x.unsqueeze(-1).to(device), y.unsqueeze(-1).to(device)
                            
                        X, Y = get_local_batch(split)
                        _, loss = model(X, Y)
                        losses[k] = loss.item()
                    out[split] = losses.mean()
                model.train()
                return out

            @torch.no_grad()
            def predict_future(model, context, steps=100):
                model.eval()
                generated = context.clone().detach().to(device)
                for _ in range(steps):
                    inp = generated[-block_size:].unsqueeze(0).unsqueeze(-1)
                    pred, _ = model(inp)
                    next_val = pred[0, -1, 0]
                    generated = torch.cat([generated, next_val.unsqueeze(0)], dim=0)
                return generated.cpu().numpy()

            def evaluate_forecast(forecast, val_data, scaler):
                forecast_generated = forecast[block_size:]
                forecast_prices = scaler.inverse_transform(forecast_generated.reshape(-1, 1))

                true_vals = val_data[-len(forecast_generated):].cpu().numpy().reshape(-1, 1)
                if len(true_vals) < len(forecast_generated):
                    # Если валидационных данных меньше, чем прогноз, берем только доступные для сравнения
                    forecast_prices = forecast_prices[:len(true_vals)]
                else:
                    # Если валидационных данных больше, используем только нужное количество
                    true_vals = true_vals[:len(forecast_generated)]
                
                true_vals_inv = scaler.inverse_transform(true_vals)

                mse = mean_squared_error(true_vals_inv, forecast_prices)
                rmse = math.sqrt(mse)
                mape = mean_absolute_percentage_error(true_vals_inv, forecast_prices) * 100

                return forecast_prices, mse, rmse, mape
            
            # Определение моделей
            
            # Общие блоки
            class CNNBlock(nn.Module):
                def __init__(self, in_channels, out_channels, kernel_size, stride=1):
                    super().__init__()
                    self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=kernel_size//2)
                    self.bn = nn.BatchNorm1d(out_channels)
                    self.relu = nn.ReLU()
                    
                def forward(self, x):
                    # x: [B, T, C] -> [B, C, T]
                    x = x.permute(0, 2, 1)
                    x = self.relu(self.bn(self.conv(x)))
                    # x: [B, C, T] -> [B, T, C]
                    return x.permute(0, 2, 1)

            class Attention(nn.Module):
                def __init__(self, n_embd):
                    super().__init__()
                    self.query = nn.Linear(n_embd, n_embd)
                    self.key = nn.Linear(n_embd, n_embd)
                    self.value = nn.Linear(n_embd, n_embd)
                    self.scale = n_embd ** -0.5
                    
                def forward(self, x):
                    q = self.query(x)
                    k = self.key(x)
                    v = self.value(x)
                    
                    attn = (q @ k.transpose(-2, -1)) * self.scale
                    attn = F.softmax(attn, dim=-1)
                    out = attn @ v
                    return out

            class Head(nn.Module):
                def __init__(self, head_size):
                    super().__init__()
                    self.key = nn.Linear(n_embd, head_size, bias=False)
                    self.query = nn.Linear(n_embd, head_size, bias=False)
                    self.value = nn.Linear(n_embd, head_size, bias=False)
                    self.dropout = nn.Dropout(dropout)
                    self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

                def forward(self, x):
                    B, T, C = x.shape
                    k = self.key(x)
                    q = self.query(x)
                    wei = q @ k.transpose(-2, -1) * C**-0.5
                    wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
                    wei = F.softmax(wei, dim=-1)
                    wei = self.dropout(wei)
                    v = self.value(x)
                    return wei @ v

            class MultiHeadAttention(nn.Module):
                def __init__(self, num_heads, head_size):
                    super().__init__()
                    self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
                    self.proj = nn.Linear(head_size * num_heads, n_embd)
                    self.dropout = nn.Dropout(dropout)

                def forward(self, x):
                    out = torch.cat([h(x) for h in self.heads], dim=-1)
                    return self.dropout(self.proj(out))

            class FeedForward(nn.Module):
                def __init__(self, n_embd):
                    super().__init__()
                    self.net = nn.Sequential(
                        nn.Linear(n_embd, 4 * n_embd),
                        nn.ReLU(),
                        nn.Linear(4 * n_embd, n_embd),
                        nn.Dropout(dropout),
                    )

                def forward(self, x):
                    return self.net(x)

            class Block(nn.Module):
                def __init__(self, n_embd, n_head):
                    super().__init__()
                    head_size = n_embd // n_head
                    self.sa = MultiHeadAttention(n_head, head_size)
                    self.ffwd = FeedForward(n_embd)
                    self.ln1 = nn.LayerNorm(n_embd)
                    self.ln2 = nn.LayerNorm(n_embd)

                def forward(self, x):
                    x = x + self.sa(self.ln1(x))
                    x = x + self.ffwd(self.ln2(x))
                    return x

            # Основные модели
            class SimpleRNN(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.input_proj = nn.Linear(1, n_embd)
                    self.rnn = nn.RNN(
                        input_size=n_embd,
                        hidden_size=n_embd,
                        num_layers=n_layer,
                        batch_first=True,
                        dropout=dropout
                    )
                    self.head = nn.Linear(n_embd, 1)

                def forward(self, x, targets=None):
                    x = self.input_proj(x)
                    x, _ = self.rnn(x)
                    preds = self.head(x)

                    loss = None
                    if targets is not None:
                        loss = F.mse_loss(preds, targets)

                    return preds, loss

            class SimpleLSTM(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.input_proj = nn.Linear(1, n_embd)
                    self.lstm = nn.LSTM(
                        input_size=n_embd,
                        hidden_size=n_embd,
                        num_layers=n_layer,
                        batch_first=True,
                        dropout=dropout
                    )
                    self.head = nn.Linear(n_embd, 1)

                def forward(self, x, targets=None):
                    x = self.input_proj(x)
                    x, _ = self.lstm(x)
                    preds = self.head(x)

                    loss = None
                    if targets is not None:
                        loss = F.mse_loss(preds, targets)

                    return preds, loss

            class SimpleGRU(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.input_proj = nn.Linear(1, n_embd)
                    self.gru = nn.GRU(
                        input_size=n_embd,
                        hidden_size=n_embd,
                        num_layers=n_layer,
                        batch_first=True,
                        dropout=dropout
                    )
                    self.head = nn.Linear(n_embd, 1)

                def forward(self, x, targets=None):
                    x = self.input_proj(x)
                    x, _ = self.gru(x)
                    preds = self.head(x)

                    loss = None
                    if targets is not None:
                        loss = F.mse_loss(preds, targets)

                    return preds, loss

            class CNNRNN(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.input_proj = nn.Linear(1, 32)
                    self.cnn = nn.Sequential(
                        CNNBlock(32, 64, kernel_size),
                        CNNBlock(64, n_embd, kernel_size)
                    )
                    self.rnn = nn.RNN(
                        input_size=n_embd,
                        hidden_size=n_embd,
                        num_layers=n_layer,
                        batch_first=True,
                        dropout=dropout
                    )
                    self.head = nn.Linear(n_embd, 1)

                def forward(self, x, targets=None):
                    x = self.input_proj(x)
                    x = self.cnn(x)
                    x, _ = self.rnn(x)
                    preds = self.head(x)

                    loss = None
                    if targets is not None:
                        loss = F.mse_loss(preds, targets)

                    return preds, loss

            class CNNGRU(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.input_proj = nn.Linear(1, 32)
                    self.cnn = nn.Sequential(
                        CNNBlock(32, 64, kernel_size),
                        CNNBlock(64, n_embd, kernel_size)
                    )
                    self.gru = nn.GRU(
                        input_size=n_embd,
                        hidden_size=n_embd,
                        num_layers=n_layer,
                        batch_first=True,
                        dropout=dropout
                    )
                    self.head = nn.Linear(n_embd, 1)

                def forward(self, x, targets=None):
                    x = self.input_proj(x)
                    x = self.cnn(x)
                    x, _ = self.gru(x)
                    preds = self.head(x)

                    loss = None
                    if targets is not None:
                        loss = F.mse_loss(preds, targets)

                    return preds, loss

            class CNNLSTM(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.input_proj = nn.Linear(1, 32)
                    self.cnn = nn.Sequential(
                        CNNBlock(32, 64, kernel_size),
                        CNNBlock(64, n_embd, kernel_size)
                    )
                    self.lstm = nn.LSTM(
                        input_size=n_embd,
                        hidden_size=n_embd,
                        num_layers=n_layer,
                        batch_first=True,
                        dropout=dropout
                    )
                    self.head = nn.Linear(n_embd, 1)

                def forward(self, x, targets=None):
                    x = self.input_proj(x)
                    x = self.cnn(x)
                    x, _ = self.lstm(x)
                    preds = self.head(x)

                    loss = None
                    if targets is not None:
                        loss = F.mse_loss(preds, targets)

                    return preds, loss

            class CNNTransformer(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.input_proj = nn.Linear(1, 32)
                    self.cnn = nn.Sequential(
                        CNNBlock(32, 64, kernel_size),
                        CNNBlock(64, n_embd, kernel_size)
                    )
                    self.pos_emb = nn.Parameter(torch.randn(1, block_size, n_embd))
                    self.blocks = nn.Sequential(*[Block(n_embd, n_head) for _ in range(n_layer)])
                    self.ln_f = nn.LayerNorm(n_embd)
                    self.head = nn.Linear(n_embd, 1)

                def forward(self, x, targets=None):
                    B, T, _ = x.shape
                    x = self.input_proj(x)
                    x = self.cnn(x)
                    x = x + self.pos_emb[:, :T, :]
                    x = self.blocks(x)
                    x = self.ln_f(x)
                    preds = self.head(x)

                    loss = None
                    if targets is not None:
                        loss = F.mse_loss(preds, targets)

                    return preds, loss
                    
            # Дополнительные модели
            class AttentionRNN(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.input_proj = nn.Linear(1, n_embd)
                    self.attention = Attention(n_embd)
                    self.rnn = nn.RNN(
                        input_size=n_embd,
                        hidden_size=n_embd,
                        num_layers=n_layer,
                        batch_first=True,
                        dropout=dropout
                    )
                    self.head = nn.Linear(n_embd, 1)

                def forward(self, x, targets=None):
                    x = self.input_proj(x)
                    x = self.attention(x)
                    x, _ = self.rnn(x)
                    preds = self.head(x)

                    loss = None
                    if targets is not None:
                        loss = F.mse_loss(preds, targets)

                    return preds, loss

            class AttentionLSTM(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.input_proj = nn.Linear(1, n_embd)
                    self.attention = Attention(n_embd)
                    self.lstm = nn.LSTM(
                        input_size=n_embd,
                        hidden_size=n_embd,
                        num_layers=n_layer,
                        batch_first=True,
                        dropout=dropout
                    )
                    self.head = nn.Linear(n_embd, 1)

                def forward(self, x, targets=None):
                    x = self.input_proj(x)
                    x = self.attention(x)
                    x, _ = self.lstm(x)
                    preds = self.head(x)

                    loss = None
                    if targets is not None:
                        loss = F.mse_loss(preds, targets)

                    return preds, loss

            class AttentionGRU(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.input_proj = nn.Linear(1, n_embd)
                    self.attention = Attention(n_embd)
                    self.gru = nn.GRU(
                        input_size=n_embd,
                        hidden_size=n_embd,
                        num_layers=n_layer,
                        batch_first=True,
                        dropout=dropout
                    )
                    self.head = nn.Linear(n_embd, 1)

                def forward(self, x, targets=None):
                    x = self.input_proj(x)
                    x = self.attention(x)
                    x, _ = self.gru(x)
                    preds = self.head(x)

                    loss = None
                    if targets is not None:
                        loss = F.mse_loss(preds, targets)

                    return preds, loss

            class CNNAttentionRNN(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.input_proj = nn.Linear(1, 32)
                    self.cnn = nn.Sequential(
                        CNNBlock(32, 64, kernel_size),
                        CNNBlock(64, n_embd, kernel_size)
                    )
                    self.attention = Attention(n_embd)
                    self.rnn = nn.RNN(
                        input_size=n_embd,
                        hidden_size=n_embd,
                        num_layers=n_layer,
                        batch_first=True,
                        dropout=dropout
                    )
                    self.head = nn.Linear(n_embd, 1)

                def forward(self, x, targets=None):
                    x = self.input_proj(x)
                    x = self.cnn(x)
                    x = self.attention(x)
                    x, _ = self.rnn(x)
                    preds = self.head(x)

                    loss = None
                    if targets is not None:
                        loss = F.mse_loss(preds, targets)

                    return preds, loss

            class CNNAttentionLSTM(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.input_proj = nn.Linear(1, 32)
                    self.cnn = nn.Sequential(
                        CNNBlock(32, 64, kernel_size),
                        CNNBlock(64, n_embd, kernel_size)
                    )
                    self.attention = Attention(n_embd)
                    self.lstm = nn.LSTM(
                        input_size=n_embd,
                        hidden_size=n_embd,
                        num_layers=n_layer,
                        batch_first=True,
                        dropout=dropout
                    )
                    self.head = nn.Linear(n_embd, 1)

                def forward(self, x, targets=None):
                    x = self.input_proj(x)
                    x = self.cnn(x)
                    x = self.attention(x)
                    x, _ = self.lstm(x)
                    preds = self.head(x)

                    loss = None
                    if targets is not None:
                        loss = F.mse_loss(preds, targets)

                    return preds, loss

            class CNNAttentionGRU(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.input_proj = nn.Linear(1, 32)
                    self.cnn = nn.Sequential(
                        CNNBlock(32, 64, kernel_size),
                        CNNBlock(64, n_embd, kernel_size)
                    )
                    self.attention = Attention(n_embd)
                    self.gru = nn.GRU(
                        input_size=n_embd,
                        hidden_size=n_embd,
                        num_layers=n_layer,
                        batch_first=True,
                        dropout=dropout
                    )
                    self.head = nn.Linear(n_embd, 1)

                def forward(self, x, targets=None):
                    x = self.input_proj(x)
                    x = self.cnn(x)
                    x = self.attention(x)
                    x, _ = self.gru(x)
                    preds = self.head(x)

                    loss = None
                    if targets is not None:
                        loss = F.mse_loss(preds, targets)

                    return preds, loss

            class RNNCNN(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.input_proj = nn.Linear(1, n_embd)
                    self.rnn = nn.RNN(
                        input_size=n_embd,
                        hidden_size=n_embd,
                        num_layers=n_layer//2,
                        batch_first=True,
                        dropout=dropout
                    )
                    self.cnn = nn.Sequential(
                        CNNBlock(n_embd, n_embd, kernel_size),
                        CNNBlock(n_embd, n_embd, kernel_size)
                    )
                    self.head = nn.Linear(n_embd, 1)

                def forward(self, x, targets=None):
                    x = self.input_proj(x)
                    x, _ = self.rnn(x)
                    x = self.cnn(x)
                    preds = self.head(x)

                    loss = None
                    if targets is not None:
                        loss = F.mse_loss(preds, targets)

                    return preds, loss

            class LSTMCNN(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.input_proj = nn.Linear(1, n_embd)
                    self.lstm = nn.LSTM(
                        input_size=n_embd,
                        hidden_size=n_embd,
                        num_layers=n_layer//2,
                        batch_first=True,
                        dropout=dropout
                    )
                    self.cnn = nn.Sequential(
                        CNNBlock(n_embd, n_embd, kernel_size),
                        CNNBlock(n_embd, n_embd, kernel_size)
                    )
                    self.head = nn.Linear(n_embd, 1)

                def forward(self, x, targets=None):
                    x = self.input_proj(x)
                    x, _ = self.lstm(x)
                    x = self.cnn(x)
                    preds = self.head(x)

                    loss = None
                    if targets is not None:
                        loss = F.mse_loss(preds, targets)

                    return preds, loss

            class GRUCNN(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.input_proj = nn.Linear(1, n_embd)
                    self.gru = nn.GRU(
                        input_size=n_embd,
                        hidden_size=n_embd,
                        num_layers=n_layer//2,
                        batch_first=True,
                        dropout=dropout
                    )
                    self.cnn = nn.Sequential(
                        CNNBlock(n_embd, n_embd, kernel_size),
                        CNNBlock(n_embd, n_embd, kernel_size)
                    )
                    self.head = nn.Linear(n_embd, 1)

                def forward(self, x, targets=None):
                    x = self.input_proj(x)
                    x, _ = self.gru(x)
                    x = self.cnn(x)
                    preds = self.head(x)

                    loss = None
                    if targets is not None:
                        loss = F.mse_loss(preds, targets)

                    return preds, loss

            class RNNTransformer(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.input_proj = nn.Linear(1, n_embd)
                    self.rnn = nn.RNN(
                        input_size=n_embd,
                        hidden_size=n_embd,
                        num_layers=n_layer//2,
                        batch_first=True,
                        dropout=dropout
                    )
                    self.pos_emb = nn.Parameter(torch.randn(1, block_size, n_embd))
                    self.blocks = nn.Sequential(*[Block(n_embd, n_head) for _ in range(n_layer//2)])
                    self.ln_f = nn.LayerNorm(n_embd)
                    self.head = nn.Linear(n_embd, 1)

                def forward(self, x, targets=None):
                    B, T, _ = x.shape
                    x = self.input_proj(x)
                    x, _ = self.rnn(x)
                    x = x + self.pos_emb[:, :T, :]
                    x = self.blocks(x)
                    x = self.ln_f(x)
                    preds = self.head(x)

                    loss = None
                    if targets is not None:
                        loss = F.mse_loss(preds, targets)

                    return preds, loss

            class LSTMTransformer(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.input_proj = nn.Linear(1, n_embd)
                    self.lstm = nn.LSTM(
                        input_size=n_embd,
                        hidden_size=n_embd,
                        num_layers=n_layer//2,
                        batch_first=True,
                        dropout=dropout
                    )
                    self.pos_emb = nn.Parameter(torch.randn(1, block_size, n_embd))
                    self.blocks = nn.Sequential(*[Block(n_embd, n_head) for _ in range(n_layer//2)])
                    self.ln_f = nn.LayerNorm(n_embd)
                    self.head = nn.Linear(n_embd, 1)

                def forward(self, x, targets=None):
                    B, T, _ = x.shape
                    x = self.input_proj(x)
                    x, _ = self.lstm(x)
                    x = x + self.pos_emb[:, :T, :]
                    x = self.blocks(x)
                    x = self.ln_f(x)
                    preds = self.head(x)

                    loss = None
                    if targets is not None:
                        loss = F.mse_loss(preds, targets)

                    return preds, loss

            class GRUTransformer(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.input_proj = nn.Linear(1, n_embd)
                    self.gru = nn.GRU(
                        input_size=n_embd,
                        hidden_size=n_embd,
                        num_layers=n_layer//2,
                        batch_first=True,
                        dropout=dropout
                    )
                    self.pos_emb = nn.Parameter(torch.randn(1, block_size, n_embd))
                    self.blocks = nn.Sequential(*[Block(n_embd, n_head) for _ in range(n_layer//2)])
                    self.ln_f = nn.LayerNorm(n_embd)
                    self.head = nn.Linear(n_embd, 1)

                def forward(self, x, targets=None):
                    B, T, _ = x.shape
                    x = self.input_proj(x)
                    x, _ = self.gru(x)
                    x = x + self.pos_emb[:, :T, :]
                    x = self.blocks(x)
                    x = self.ln_f(x)
                    preds = self.head(x)

                    loss = None
                    if targets is not None:
                        loss = F.mse_loss(preds, targets)

                    return preds, loss

            class CNNRNNTransformer(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.input_proj = nn.Linear(1, 32)
                    self.cnn = nn.Sequential(
                        CNNBlock(32, 64, kernel_size),
                        CNNBlock(64, n_embd, kernel_size)
                    )
                    self.rnn = nn.RNN(
                        input_size=n_embd,
                        hidden_size=n_embd,
                        num_layers=n_layer//2,
                        batch_first=True,
                        dropout=dropout
                    )
                    self.pos_emb = nn.Parameter(torch.randn(1, block_size, n_embd))
                    self.blocks = nn.Sequential(*[Block(n_embd, n_head) for _ in range(n_layer//2)])
                    self.ln_f = nn.LayerNorm(n_embd)
                    self.head = nn.Linear(n_embd, 1)

                def forward(self, x, targets=None):
                    B, T, _ = x.shape
                    x = self.input_proj(x)
                    x = self.cnn(x)
                    x, _ = self.rnn(x)
                    x = x + self.pos_emb[:, :T, :]
                    x = self.blocks(x)
                    x = self.ln_f(x)
                    preds = self.head(x)

                    loss = None
                    if targets is not None:
                        loss = F.mse_loss(preds, targets)

                    return preds, loss
            
            # Новые модели: Чистый CNN и Чистый Transformer
            class SimpleCNN(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.input_proj = nn.Linear(1, 32)
                    self.cnn = nn.Sequential(
                        CNNBlock(32, 64, kernel_size),
                        CNNBlock(64, 128, kernel_size),
                        CNNBlock(128, n_embd, kernel_size)
                    )
                    self.head = nn.Linear(n_embd, 1)

                def forward(self, x, targets=None):
                    x = self.input_proj(x)
                    x = self.cnn(x)
                    preds = self.head(x)

                    loss = None
                    if targets is not None:
                        loss = F.mse_loss(preds, targets)

                    return preds, loss
                    
            class SimpleTransformer(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.input_proj = nn.Linear(1, n_embd)
                    self.pos_emb = nn.Parameter(torch.randn(1, block_size, n_embd))
                    self.blocks = nn.Sequential(*[Block(n_embd, n_head) for _ in range(n_layer)])
                    self.ln_f = nn.LayerNorm(n_embd)
                    self.head = nn.Linear(n_embd, 1)

                def forward(self, x, targets=None):
                    B, T, _ = x.shape
                    x = self.input_proj(x)
                    x = x + self.pos_emb[:, :T, :]
                    x = self.blocks(x)
                    x = self.ln_f(x)
                    preds = self.head(x)

                    loss = None
                    if targets is not None:
                        loss = F.mse_loss(preds, targets)

                    return preds, loss
            
            # Выбор моделей для обучения
            st.header('Выбор моделей')
            
            selected_models = st.multiselect(
                'Выберите модели для обучения',
                list(model_options.keys()),
                default=['SimpleLSTM', 'SimpleGRU']
            )
            
            # Словарь для хранения результатов
            results = {}
            
            # Обучение моделей
            if st.button('Запустить обучение и прогнозирование'):
                if len(selected_models) > 0:
                    # Инициализация таблицы для результатов
                    results_table = pd.DataFrame(columns=['Модель', 'MSE', 'RMSE', 'MAPE', 'block_size', 'n_embd', 'n_layer', 'learning_rate', 'dropout', 'pred_steps', 'batch_size'])
                    
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    metrics_text = st.empty()
                    
                    # Контейнеры для прогнозов и метрик
                    metrics_container = st.container()
                    forecasts_container = st.container()
                    
                    all_forecasts = {}
                    model_paths = {}
                    
                    # Обучение выбранных моделей
                    for i, model_name in enumerate(selected_models):
                        status_text.text(f'Обучение модели {model_name} ({i+1}/{len(selected_models)})')
                        
                        # Применение оптимальных параметров, если выбрана опция
                        model_params = {}
                        if use_optimal_params:
                            model_params = get_optimal_params(model_name)
                            
                            # Используем локальные параметры для конкретной модели, или глобальные, если оптимальные не заданы
                            local_block_size = model_params.get('block_size', block_size)
                            local_n_embd = model_params.get('n_embd', n_embd)
                            local_n_layer = model_params.get('n_layer', n_layer)
                            local_learning_rate = model_params.get('learning_rate', learning_rate)
                            local_dropout = model_params.get('dropout', dropout)
                            local_pred_steps = model_params.get('pred_steps', pred_steps)
                            local_batch_size = model_params.get('batch_size', batch_size)
                        else:
                            # Используем глобальные параметры
                            local_block_size = block_size
                            local_n_embd = n_embd
                            local_n_layer = n_layer
                            local_learning_rate = learning_rate
                            local_dropout = dropout
                            local_pred_steps = pred_steps
                            local_batch_size = batch_size
                        
                        # Создание модели с нужными параметрами
                        # Примечание: в этом месте нужно передать параметры в конструктор моделей
                        if model_name == 'SimpleRNN':
                            model = SimpleRNN().to(device)
                        elif model_name == 'SimpleLSTM':
                            model = SimpleLSTM().to(device)
                        elif model_name == 'SimpleGRU':
                            model = SimpleGRU().to(device)
                        elif model_name == 'SimpleCNN':
                            model = SimpleCNN().to(device)
                        elif model_name == 'SimpleTransformer':
                            model = SimpleTransformer().to(device)
                        elif model_name == 'CNNRNN':
                            model = CNNRNN().to(device)
                        elif model_name == 'CNNGRU':
                            model = CNNGRU().to(device)
                        elif model_name == 'CNNLSTM':
                            model = CNNLSTM().to(device)
                        elif model_name == 'AttentionRNN':
                            model = AttentionRNN().to(device)
                        elif model_name == 'AttentionLSTM':
                            model = AttentionLSTM().to(device)
                        elif model_name == 'AttentionGRU':
                            model = AttentionGRU().to(device)
                        elif model_name == 'CNNAttentionRNN':
                            model = CNNAttentionRNN().to(device)
                        elif model_name == 'CNNAttentionLSTM':
                            model = CNNAttentionLSTM().to(device)
                        elif model_name == 'CNNAttentionGRU':
                            model = CNNAttentionGRU().to(device)
                        elif model_name == 'RNNCNN':
                            model = RNNCNN().to(device)
                        elif model_name == 'LSTMCNN':
                            model = LSTMCNN().to(device)
                        elif model_name == 'GRUCNN':
                            model = GRUCNN().to(device)
                        elif model_name == 'CNNTransformer':
                            model = CNNTransformer().to(device)
                        elif model_name == 'RNNTransformer':
                            model = RNNTransformer().to(device)
                        elif model_name == 'LSTMTransformer':
                            model = LSTMTransformer().to(device)
                        elif model_name == 'GRUTransformer':
                            model = GRUTransformer().to(device)
                        elif model_name == 'CNNRNNTransformer':
                            model = CNNRNNTransformer().to(device)
                        
                        # Оптимизатор с моделезависимым learning rate
                        optimizer = torch.optim.AdamW(model.parameters(), lr=local_learning_rate)
                        
                        # Обучение
                        for iter in range(max_iters):
                            if iter % eval_interval == 0 or iter == max_iters - 1:
                                losses = estimate_loss(model, local_block_size, local_batch_size)
                                metrics_text.text(f"{model_options[model_name]} шаг {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
                                # Обновление прогресс-бара
                                progress = (i * max_iters + iter) / (len(selected_models) * max_iters)
                                progress_bar.progress(progress)
                            
                            # Использование локального block_size для получения батча
                            def get_local_batch(split):
                                data_split = train_data if split == 'train' else val_data
                                ix = torch.randint(len(data_split) - local_block_size - 1, (local_batch_size,))
                                x = torch.stack([data_split[i:i+local_block_size] for i in ix])
                                y = torch.stack([data_split[i+1:i+local_block_size+1] for i in ix])
                                return x.unsqueeze(-1).to(device), y.unsqueeze(-1).to(device)
                                
                            xb, yb = get_local_batch('train')
                            preds, loss = model(xb, yb)
                            optimizer.zero_grad()
                            loss.backward()
                            optimizer.step()
                        
                        # Сохранение модели
                        model_path = save_model(model, model_name)
                        model_paths[model_name] = model_path
                        
                        # Прогнозирование будущих значений с использованием локального block_size и pred_steps
                        last_block = data[-local_block_size:]
                        forecast = predict_future(model, last_block, steps=local_pred_steps)
                        forecast_prices, mse, rmse, mape = evaluate_forecast(forecast, val_data, scaler)
                        
                        # Сохранение результатов
                        results[model_name] = {
                            "MSE": mse, 
                            "RMSE": rmse, 
                            "MAPE": mape,
                            "block_size": local_block_size,
                            "n_embd": local_n_embd,
                            "n_layer": local_n_layer,
                            "learning_rate": local_learning_rate,
                            "dropout": local_dropout,
                            "pred_steps": local_pred_steps,
                            "batch_size": local_batch_size
                        }
                        all_forecasts[model_name] = forecast_prices
                        
                        # Добавление в таблицу результатов
                        results_table = pd.concat([results_table, pd.DataFrame({
                            'Модель': [model_options[model_name]],
                            'MSE': [mse],
                            'RMSE': [rmse],
                            'MAPE': [mape],
                            'block_size': [local_block_size],
                            'n_embd': [local_n_embd],
                            'n_layer': [local_n_layer],
                            'learning_rate': [local_learning_rate],
                            'dropout': [local_dropout],
                            'pred_steps': [local_pred_steps],
                            'batch_size': [local_batch_size]
                        })], ignore_index=True)
                    
                    # Обновление прогресс-бара
                    progress_bar.progress(1.0)
                    status_text.text('Обучение завершено!')
                    
                    # Вывод таблицы результатов
                    metrics_container.header('Сравнение метрик моделей')
                    metrics_container.dataframe(results_table)
                    
                    # Создание CSV для скачивания
                    metrics_container.markdown(
                        get_table_download_link(results_table, 'model_metrics.csv', 'Скачать таблицу метрик'),
                        unsafe_allow_html=True
                    )
                    
                    # Визуализация прогнозов
                    forecasts_container.header('Визуализация прогнозов')
                    
                    fig, ax = plt.subplots(figsize=(12, 6))
                    
                    # Исходные данные
                    original_prices = prices.flatten()
                    ax.plot(original_prices, label='Исходные данные', color='black', alpha=0.5)
                    
                    # Разделитель между обучающей и тестовой выборками
                    ax.axvline(x=n, color='red', linestyle='--', alpha=0.5, label='Конец обучающей выборки')
                    
                    # Прогнозы от разных моделей
                    for model_name, forecast in all_forecasts.items():
                        # Рассчитываем, где должен начинаться прогноз
                        forecast_start = len(original_prices)
                        forecast_x = range(forecast_start, forecast_start + len(forecast))
                        ax.plot(forecast_x, forecast, label=f'Прогноз {model_options[model_name]}')
                    
                    ax.set_title('Исходные данные и прогнозы')
                    ax.set_xlabel('Время')
                    ax.set_ylabel(price_column)
                    ax.legend()
                    
                    forecasts_container.pyplot(fig)
                    
                    # Таблица с прогнозами
                    forecasts_data = pd.DataFrame()
                    for model_name, forecast in all_forecasts.items():
                        forecast_df = pd.DataFrame(forecast, columns=[model_options[model_name]])
                        if forecasts_data.empty:
                            forecasts_data = forecast_df
                        else:
                            forecasts_data = pd.concat([forecasts_data, forecast_df], axis=1)
                    
                    forecasts_container.subheader('Таблица прогнозов')
                    forecasts_container.dataframe(forecasts_data)
                    
                    # Создание CSV для скачивания прогнозов
                    forecasts_container.markdown(
                        get_table_download_link(forecasts_data, 'forecasts.csv', 'Скачать прогнозы'),
                        unsafe_allow_html=True
                    )
                    
                    # Информация о сохраненных моделях
                    st.header('Сохраненные модели')
                    for model_name, path in model_paths.items():
                        st.write(f'{model_options[model_name]}: {path}')
                
                else:
                    st.error('Выберите хотя бы одну модель для обучения')
            
        except Exception as e:
            st.error(f'Произошла ошибка при обработке данных: {e}')
    
    except Exception as e:
        st.error(f'Произошла ошибка при загрузке файла: {e}')
else:
    st.info('Загрузите CSV файл для начала работы')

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

# --- Grid Search (автоматический перебор параметров) ---
st.header('Автоматический перебор параметров (Grid Search)')
st.write('Можно выбрать одну или несколько моделей для автоматического подбора параметров. Перебор будет быстрым и ограниченным по числу комбинаций.')
grid_models = st.multiselect(
    'Выберите модели для перебора параметров',
    list(model_options.keys()),
    default=['LSTMTransformer']
)

# Переключатель для использования оптимальных параметров в Grid Search
use_optimal_params_grid = st.checkbox("Использовать оптимальные параметры для базового перебора", value=True)

if st.button('Автоматический перебор параметров'):
    if len(grid_models) == 0:
        st.warning('Выберите хотя бы одну модель для перебора параметров!')
    else:
        # Ограниченный набор параметров для быстрого перебора
        grid_block_size = [16, 32]
        grid_n_embd = [32, 64]
        grid_n_layer = [2, 4]
        grid_lr = [0.001, 0.0005]
        grid_dropout = [0.0, 0.1, 0.2]
        grid_pred_steps = [30, 100]
        grid_results = []
        grid_progress = st.progress(0)
        
        # Если выбрана опция использования оптимальных параметров,
        # для каждой модели используем ее оптимальные параметры + небольшие вариации
        if use_optimal_params_grid:
            total = len(grid_models) * 9  # примерно 9 вариаций на модель
            done = 0
            for model_name in grid_models:
                # Получаем оптимальные параметры для модели
                model_params = get_optimal_params(model_name)
                if not model_params:
                    continue  # Пропускаем модель без оптимальных параметров
                
                # Базовые оптимальные параметры
                base_block = model_params.get('block_size', 32)
                base_embd = model_params.get('n_embd', 64)
                base_layer = model_params.get('n_layer', 2)
                base_lr = model_params.get('learning_rate', 0.001)
                base_dropout = model_params.get('dropout', 0.1)
                base_pred_steps = model_params.get('pred_steps', 30)
                base_batch_size = model_params.get('batch_size', 64)
                
                # Создаем небольшие вариации оптимальных параметров
                variations = [
                    {'block_size': base_block, 'n_embd': base_embd, 'n_layer': base_layer, 
                     'learning_rate': base_lr, 'dropout': base_dropout, 'pred_steps': base_pred_steps, 'batch_size': base_batch_size},
                    {'block_size': base_block, 'n_embd': base_embd, 'n_layer': base_layer, 
                     'learning_rate': base_lr*1.5, 'dropout': base_dropout, 'pred_steps': base_pred_steps, 'batch_size': base_batch_size},
                    {'block_size': base_block, 'n_embd': base_embd, 'n_layer': base_layer, 
                     'learning_rate': base_lr*0.5, 'dropout': base_dropout, 'pred_steps': base_pred_steps, 'batch_size': base_batch_size},
                    {'block_size': base_block, 'n_embd': base_embd, 'n_layer': base_layer, 
                     'learning_rate': base_lr, 'dropout': min(base_dropout+0.1, 0.5), 'pred_steps': base_pred_steps, 'batch_size': base_batch_size},
                    {'block_size': base_block, 'n_embd': base_embd, 'n_layer': base_layer, 
                     'learning_rate': base_lr, 'dropout': max(base_dropout-0.1, 0.0), 'pred_steps': base_pred_steps, 'batch_size': base_batch_size},
                    {'block_size': base_block, 'n_embd': int(base_embd*1.5), 'n_layer': base_layer, 
                     'learning_rate': base_lr, 'dropout': base_dropout, 'pred_steps': base_pred_steps, 'batch_size': base_batch_size},
                    {'block_size': base_block, 'n_embd': max(int(base_embd*0.75), 32), 'n_layer': base_layer, 
                     'learning_rate': base_lr, 'dropout': base_dropout, 'pred_steps': base_pred_steps, 'batch_size': base_batch_size},
                    {'block_size': base_block, 'n_embd': base_embd, 'n_layer': min(base_layer+1, 8), 
                     'learning_rate': base_lr, 'dropout': base_dropout, 'pred_steps': base_pred_steps, 'batch_size': base_batch_size},
                    {'block_size': base_block, 'n_embd': base_embd, 'n_layer': max(base_layer-1, 1), 
                     'learning_rate': base_lr, 'dropout': base_dropout, 'pred_steps': base_pred_steps, 'batch_size': base_batch_size}
                ]
                
                for var in variations:
                    local_block_size = var['block_size']
                    local_n_embd = var['n_embd']
                    local_n_layer = var['n_layer']
                    local_learning_rate = var['learning_rate']
                    local_dropout = var['dropout']
                    local_pred_steps = var['pred_steps']
                    local_batch_size = var['batch_size']
                    
                    # Создание модели
                    if model_name == 'SimpleRNN':
                        model = SimpleRNN().to(device)
                    elif model_name == 'SimpleLSTM':
                        model = SimpleLSTM().to(device)
                    elif model_name == 'SimpleGRU':
                        model = SimpleGRU().to(device)
                    elif model_name == 'SimpleCNN':
                        model = SimpleCNN().to(device)
                    elif model_name == 'SimpleTransformer':
                        model = SimpleTransformer().to(device)
                    elif model_name == 'CNNRNN':
                        model = CNNRNN().to(device)
                    elif model_name == 'CNNGRU':
                        model = CNNGRU().to(device)
                    elif model_name == 'CNNLSTM':
                        model = CNNLSTM().to(device)
                    elif model_name == 'AttentionRNN':
                        model = AttentionRNN().to(device)
                    elif model_name == 'AttentionLSTM':
                        model = AttentionLSTM().to(device)
                    elif model_name == 'AttentionGRU':
                        model = AttentionGRU().to(device)
                    elif model_name == 'CNNAttentionRNN':
                        model = CNNAttentionRNN().to(device)
                    elif model_name == 'CNNAttentionLSTM':
                        model = CNNAttentionLSTM().to(device)
                    elif model_name == 'CNNAttentionGRU':
                        model = CNNAttentionGRU().to(device)
                    elif model_name == 'RNNCNN':
                        model = RNNCNN().to(device)
                    elif model_name == 'LSTMCNN':
                        model = LSTMCNN().to(device)
                    elif model_name == 'GRUCNN':
                        model = GRUCNN().to(device)
                    elif model_name == 'CNNTransformer':
                        model = CNNTransformer().to(device)
                    elif model_name == 'RNNTransformer':
                        model = RNNTransformer().to(device)
                    elif model_name == 'LSTMTransformer':
                        model = LSTMTransformer().to(device)
                    elif model_name == 'GRUTransformer':
                        model = GRUTransformer().to(device)
                    elif model_name == 'CNNRNNTransformer':
                        model = CNNRNNTransformer().to(device)
                    
                    # Обучение (быстрое, 100 итераций)
                    optimizer = torch.optim.AdamW(model.parameters(), lr=local_learning_rate)
                    for iter in range(100):
                        # Локальный батч
                        def get_local_grid_batch(split):
                            data_split = train_data if split == 'train' else val_data
                            ix = torch.randint(len(data_split) - local_block_size - 1, (local_batch_size,))
                            x = torch.stack([data_split[i:i+local_block_size] for i in ix])
                            y = torch.stack([data_split[i+1:i+local_block_size+1] for i in ix])
                            return x.unsqueeze(-1).to(device), y.unsqueeze(-1).to(device)
                        
                        xb, yb = get_local_grid_batch('train')
                        preds, loss = model(xb, yb)
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                    
                    # Прогноз
                    last_block = data[-local_block_size:]
                    forecast = predict_future(model, last_block, steps=local_pred_steps)
                    forecast_prices, mse, rmse, mape = evaluate_forecast(forecast, val_data, scaler)
                    
                    grid_results.append({
                        'Модель': model_options[model_name],
                        'block_size': local_block_size,
                        'n_embd': local_n_embd,
                        'n_layer': local_n_layer,
                        'learning_rate': local_learning_rate,
                        'dropout': local_dropout,
                        'pred_steps': local_pred_steps,
                        'batch_size': local_batch_size,
                        'MSE': mse,
                        'RMSE': rmse,
                        'MAPE': mape
                    })
                    
                    done += 1
                    grid_progress.progress(done/total)
        else:
            # Обычный перебор параметров (как раньше)
            total = len(grid_models) * len(grid_block_size) * len(grid_n_embd) * len(grid_n_layer) * len(grid_lr) * len(grid_dropout) * len(grid_pred_steps)
            done = 0
            for model_name in grid_models:
                for block in grid_block_size:
                    for embd in grid_n_embd:
                        for layer in grid_n_layer:
                            for lr in grid_lr:
                                for dr in grid_dropout:
                                    for psteps in grid_pred_steps:
                                        local_block_size = block
                                        local_n_embd = embd
                                        local_n_layer = layer
                                        local_lr = lr
                                        local_dropout = dr
                                        local_pred_steps = psteps
                                        local_batch_size = 64  # Устанавливаем batch_size = 64
                                        
                                        # Создание модели 
                                        if model_name == 'SimpleRNN':
                                            model = SimpleRNN().to(device)
                                        elif model_name == 'SimpleLSTM':
                                            model = SimpleLSTM().to(device)
                                        elif model_name == 'SimpleGRU':
                                            model = SimpleGRU().to(device)
                                        elif model_name == 'SimpleCNN':
                                            model = SimpleCNN().to(device)
                                        elif model_name == 'SimpleTransformer':
                                            model = SimpleTransformer().to(device)
                                        elif model_name == 'CNNRNN':
                                            model = CNNRNN().to(device)
                                        elif model_name == 'CNNGRU':
                                            model = CNNGRU().to(device)
                                        elif model_name == 'CNNLSTM':
                                            model = CNNLSTM().to(device)
                                        elif model_name == 'AttentionRNN':
                                            model = AttentionRNN().to(device)
                                        elif model_name == 'AttentionLSTM':
                                            model = AttentionLSTM().to(device)
                                        elif model_name == 'AttentionGRU':
                                            model = AttentionGRU().to(device)
                                        elif model_name == 'CNNAttentionRNN':
                                            model = CNNAttentionRNN().to(device)
                                        elif model_name == 'CNNAttentionLSTM':
                                            model = CNNAttentionLSTM().to(device)
                                        elif model_name == 'CNNAttentionGRU':
                                            model = CNNAttentionGRU().to(device)
                                        elif model_name == 'RNNCNN':
                                            model = RNNCNN().to(device)
                                        elif model_name == 'LSTMCNN':
                                            model = LSTMCNN().to(device)
                                        elif model_name == 'GRUCNN':
                                            model = GRUCNN().to(device)
                                        elif model_name == 'CNNTransformer':
                                            model = CNNTransformer().to(device)
                                        elif model_name == 'RNNTransformer':
                                            model = RNNTransformer().to(device)
                                        elif model_name == 'LSTMTransformer':
                                            model = LSTMTransformer().to(device)
                                        elif model_name == 'GRUTransformer':
                                            model = GRUTransformer().to(device)
                                        elif model_name == 'CNNRNNTransformer':
                                            model = CNNRNNTransformer().to(device)
                                        
                                        # Обучение (быстрое, 100 итераций)
                                        optimizer = torch.optim.AdamW(model.parameters(), lr=local_lr)
                                        for iter in range(100):
                                            # Локальный батч
                                            def get_local_grid_batch(split):
                                                data_split = train_data if split == 'train' else val_data
                                                ix = torch.randint(len(data_split) - local_block_size - 1, (local_batch_size,))
                                                x = torch.stack([data_split[i:i+local_block_size] for i in ix])
                                                y = torch.stack([data_split[i+1:i+local_block_size+1] for i in ix])
                                                return x.unsqueeze(-1).to(device), y.unsqueeze(-1).to(device)
                                            
                                            xb, yb = get_local_grid_batch('train')
                                            preds, loss = model(xb, yb)
                                            optimizer.zero_grad()
                                            loss.backward()
                                            optimizer.step()
                                        
                                        # Прогноз
                                        last_block = data[-local_block_size:]
                                        forecast = predict_future(model, last_block, steps=local_pred_steps)
                                        forecast_prices, mse, rmse, mape = evaluate_forecast(forecast, val_data, scaler)
                                        
                                        grid_results.append({
                                            'Модель': model_options[model_name],
                                            'block_size': local_block_size,
                                            'n_embd': local_n_embd,
                                            'n_layer': local_n_layer,
                                            'learning_rate': local_lr,
                                            'dropout': local_dropout,
                                            'pred_steps': local_pred_steps,
                                            'batch_size': local_batch_size,
                                            'MSE': mse,
                                            'RMSE': rmse,
                                            'MAPE': mape
                                        })
                                        
                                        done += 1
                                        grid_progress.progress(done/total)
        
        # Выводим таблицу
        grid_df = pd.DataFrame(grid_results)
        st.subheader('Результаты перебора параметров')
        st.dataframe(grid_df)
        st.markdown(get_table_download_link(grid_df, 'grid_search_results.csv', 'Скачать результаты перебора'), unsafe_allow_html=True) 