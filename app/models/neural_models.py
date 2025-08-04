import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
from .base_model import BaseModel
from .blocks import CNNBlock, Attention, Block


class SimpleRNN(BaseModel):
    """Простая рекуррентная нейронная сеть"""
    
    def __init__(self, n_embd: int, n_layer: int, dropout: float = 0.1):
        super().__init__(n_embd, n_layer, dropout)
        self.input_proj = nn.Linear(1, n_embd)
        self.rnn = nn.RNN(
            input_size=n_embd,
            hidden_size=n_embd,
            num_layers=n_layer,
            batch_first=True,
            dropout=dropout
        )
        self.head = nn.Linear(n_embd, 1)

    def forward(self, x: torch.Tensor, targets: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        x = self.input_proj(x)
        x, _ = self.rnn(x)
        preds = self.head(x)

        loss = None
        if targets is not None:
            loss = F.mse_loss(preds, targets)

        return preds, loss


class SimpleLSTM(BaseModel):
    """Простая LSTM сеть"""
    
    def __init__(self, n_embd: int, n_layer: int, dropout: float = 0.1):
        super().__init__(n_embd, n_layer, dropout)
        self.input_proj = nn.Linear(1, n_embd)
        self.lstm = nn.LSTM(
            input_size=n_embd,
            hidden_size=n_embd,
            num_layers=n_layer,
            batch_first=True,
            dropout=dropout
        )
        self.head = nn.Linear(n_embd, 1)

    def forward(self, x: torch.Tensor, targets: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        x = self.input_proj(x)
        x, _ = self.lstm(x)
        preds = self.head(x)

        loss = None
        if targets is not None:
            loss = F.mse_loss(preds, targets)

        return preds, loss


class SimpleGRU(BaseModel):
    """Простая GRU сеть"""
    
    def __init__(self, n_embd: int, n_layer: int, dropout: float = 0.1):
        super().__init__(n_embd, n_layer, dropout)
        self.input_proj = nn.Linear(1, n_embd)
        self.gru = nn.GRU(
            input_size=n_embd,
            hidden_size=n_embd,
            num_layers=n_layer,
            batch_first=True,
            dropout=dropout
        )
        self.head = nn.Linear(n_embd, 1)

    def forward(self, x: torch.Tensor, targets: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        x = self.input_proj(x)
        x, _ = self.gru(x)
        preds = self.head(x)

        loss = None
        if targets is not None:
            loss = F.mse_loss(preds, targets)

        return preds, loss


class SimpleCNN(BaseModel):
    """Простая CNN сеть"""
    
    def __init__(self, n_embd: int, n_layer: int, dropout: float = 0.1, kernel_size: int = 3):
        super().__init__(n_embd, n_layer, dropout)
        self.input_proj = nn.Linear(1, 32)
        self.cnn = nn.Sequential(
            CNNBlock(32, 64, kernel_size),
            CNNBlock(64, 128, kernel_size),
            CNNBlock(128, n_embd, kernel_size)
        )
        self.head = nn.Linear(n_embd, 1)

    def forward(self, x: torch.Tensor, targets: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        x = self.input_proj(x)
        x = self.cnn(x)
        preds = self.head(x)

        loss = None
        if targets is not None:
            loss = F.mse_loss(preds, targets)

        return preds, loss


class SimpleTransformer(BaseModel):
    """Простой Transformer"""
    
    def __init__(self, n_embd: int, n_layer: int, n_head: int, block_size: int, dropout: float = 0.1):
        super().__init__(n_embd, n_layer, dropout)
        self.input_proj = nn.Linear(1, n_embd)
        self.pos_emb = nn.Parameter(torch.randn(1, block_size, n_embd))
        self.blocks = nn.Sequential(*[Block(n_embd, n_head, block_size, dropout) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, 1)

    def forward(self, x: torch.Tensor, targets: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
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


class CNNRNN(BaseModel):
    """CNN + RNN"""
    
    def __init__(self, n_embd: int, n_layer: int, dropout: float = 0.1, kernel_size: int = 3):
        super().__init__(n_embd, n_layer, dropout)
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

    def forward(self, x: torch.Tensor, targets: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        x = self.input_proj(x)
        x = self.cnn(x)
        x, _ = self.rnn(x)
        preds = self.head(x)

        loss = None
        if targets is not None:
            loss = F.mse_loss(preds, targets)

        return preds, loss


class CNNGRU(BaseModel):
    """CNN + GRU"""
    
    def __init__(self, n_embd: int, n_layer: int, dropout: float = 0.1, kernel_size: int = 3):
        super().__init__(n_embd, n_layer, dropout)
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

    def forward(self, x: torch.Tensor, targets: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        x = self.input_proj(x)
        x = self.cnn(x)
        x, _ = self.gru(x)
        preds = self.head(x)

        loss = None
        if targets is not None:
            loss = F.mse_loss(preds, targets)

        return preds, loss


class CNNLSTM(BaseModel):
    """CNN + LSTM"""
    
    def __init__(self, n_embd: int, n_layer: int, dropout: float = 0.1, kernel_size: int = 3):
        super().__init__(n_embd, n_layer, dropout)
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

    def forward(self, x: torch.Tensor, targets: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        x = self.input_proj(x)
        x = self.cnn(x)
        x, _ = self.lstm(x)
        preds = self.head(x)

        loss = None
        if targets is not None:
            loss = F.mse_loss(preds, targets)

        return preds, loss


class AttentionRNN(BaseModel):
    """Attention + RNN"""
    
    def __init__(self, n_embd: int, n_layer: int, dropout: float = 0.1):
        super().__init__(n_embd, n_layer, dropout)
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

    def forward(self, x: torch.Tensor, targets: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        x = self.input_proj(x)
        x = self.attention(x)
        x, _ = self.rnn(x)
        preds = self.head(x)

        loss = None
        if targets is not None:
            loss = F.mse_loss(preds, targets)

        return preds, loss


class AttentionLSTM(BaseModel):
    """Attention + LSTM"""
    
    def __init__(self, n_embd: int, n_layer: int, dropout: float = 0.1):
        super().__init__(n_embd, n_layer, dropout)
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

    def forward(self, x: torch.Tensor, targets: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        x = self.input_proj(x)
        x = self.attention(x)
        x, _ = self.lstm(x)
        preds = self.head(x)

        loss = None
        if targets is not None:
            loss = F.mse_loss(preds, targets)

        return preds, loss


class AttentionGRU(BaseModel):
    """Attention + GRU"""
    
    def __init__(self, n_embd: int, n_layer: int, dropout: float = 0.1):
        super().__init__(n_embd, n_layer, dropout)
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

    def forward(self, x: torch.Tensor, targets: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        x = self.input_proj(x)
        x = self.attention(x)
        x, _ = self.gru(x)
        preds = self.head(x)

        loss = None
        if targets is not None:
            loss = F.mse_loss(preds, targets)

        return preds, loss


class CNNAttentionRNN(BaseModel):
    """CNN + Attention + RNN"""
    
    def __init__(self, n_embd: int, n_layer: int, dropout: float = 0.1, kernel_size: int = 3):
        super().__init__(n_embd, n_layer, dropout)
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

    def forward(self, x: torch.Tensor, targets: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        x = self.input_proj(x)
        x = self.cnn(x)
        x = self.attention(x)
        x, _ = self.rnn(x)
        preds = self.head(x)

        loss = None
        if targets is not None:
            loss = F.mse_loss(preds, targets)

        return preds, loss


class CNNAttentionLSTM(BaseModel):
    """CNN + Attention + LSTM"""
    
    def __init__(self, n_embd: int, n_layer: int, dropout: float = 0.1, kernel_size: int = 3):
        super().__init__(n_embd, n_layer, dropout)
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

    def forward(self, x: torch.Tensor, targets: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        x = self.input_proj(x)
        x = self.cnn(x)
        x = self.attention(x)
        x, _ = self.lstm(x)
        preds = self.head(x)

        loss = None
        if targets is not None:
            loss = F.mse_loss(preds, targets)

        return preds, loss


class CNNAttentionGRU(BaseModel):
    """CNN + Attention + GRU"""
    
    def __init__(self, n_embd: int, n_layer: int, dropout: float = 0.1, kernel_size: int = 3):
        super().__init__(n_embd, n_layer, dropout)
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

    def forward(self, x: torch.Tensor, targets: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        x = self.input_proj(x)
        x = self.cnn(x)
        x = self.attention(x)
        x, _ = self.gru(x)
        preds = self.head(x)

        loss = None
        if targets is not None:
            loss = F.mse_loss(preds, targets)

        return preds, loss


class RNNCNN(BaseModel):
    """RNN + CNN"""
    
    def __init__(self, n_embd: int, n_layer: int, dropout: float = 0.1, kernel_size: int = 3):
        super().__init__(n_embd, n_layer, dropout)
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

    def forward(self, x: torch.Tensor, targets: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        x = self.input_proj(x)
        x, _ = self.rnn(x)
        x = self.cnn(x)
        preds = self.head(x)

        loss = None
        if targets is not None:
            loss = F.mse_loss(preds, targets)

        return preds, loss


class LSTMCNN(BaseModel):
    """LSTM + CNN"""
    
    def __init__(self, n_embd: int, n_layer: int, dropout: float = 0.1, kernel_size: int = 3):
        super().__init__(n_embd, n_layer, dropout)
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

    def forward(self, x: torch.Tensor, targets: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        x = self.input_proj(x)
        x, _ = self.lstm(x)
        x = self.cnn(x)
        preds = self.head(x)

        loss = None
        if targets is not None:
            loss = F.mse_loss(preds, targets)

        return preds, loss


class GRUCNN(BaseModel):
    """GRU + CNN"""
    
    def __init__(self, n_embd: int, n_layer: int, dropout: float = 0.1, kernel_size: int = 3):
        super().__init__(n_embd, n_layer, dropout)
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

    def forward(self, x: torch.Tensor, targets: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        x = self.input_proj(x)
        x, _ = self.gru(x)
        x = self.cnn(x)
        preds = self.head(x)

        loss = None
        if targets is not None:
            loss = F.mse_loss(preds, targets)

        return preds, loss


class CNNTransformer(BaseModel):
    """CNN + Transformer"""
    
    def __init__(self, n_embd: int, n_layer: int, n_head: int, block_size: int, dropout: float = 0.1, kernel_size: int = 3):
        super().__init__(n_embd, n_layer, dropout)
        self.input_proj = nn.Linear(1, 32)
        self.cnn = nn.Sequential(
            CNNBlock(32, 64, kernel_size),
            CNNBlock(64, n_embd, kernel_size)
        )
        self.pos_emb = nn.Parameter(torch.randn(1, block_size, n_embd))
        self.blocks = nn.Sequential(*[Block(n_embd, n_head, block_size, dropout) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, 1)

    def forward(self, x: torch.Tensor, targets: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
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


class RNNTransformer(BaseModel):
    """RNN + Transformer"""
    
    def __init__(self, n_embd: int, n_layer: int, n_head: int, block_size: int, dropout: float = 0.1):
        super().__init__(n_embd, n_layer, dropout)
        self.input_proj = nn.Linear(1, n_embd)
        self.rnn = nn.RNN(
            input_size=n_embd,
            hidden_size=n_embd,
            num_layers=n_layer//2,
            batch_first=True,
            dropout=dropout
        )
        self.pos_emb = nn.Parameter(torch.randn(1, block_size, n_embd))
        self.blocks = nn.Sequential(*[Block(n_embd, n_head, block_size, dropout) for _ in range(n_layer//2)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, 1)

    def forward(self, x: torch.Tensor, targets: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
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


class LSTMTransformer(BaseModel):
    """LSTM + Transformer"""
    
    def __init__(self, n_embd: int, n_layer: int, n_head: int, block_size: int, dropout: float = 0.1):
        super().__init__(n_embd, n_layer, dropout)
        self.input_proj = nn.Linear(1, n_embd)
        self.lstm = nn.LSTM(
            input_size=n_embd,
            hidden_size=n_embd,
            num_layers=n_layer//2,
            batch_first=True,
            dropout=dropout
        )
        self.pos_emb = nn.Parameter(torch.randn(1, block_size, n_embd))
        self.blocks = nn.Sequential(*[Block(n_embd, n_head, block_size, dropout) for _ in range(n_layer//2)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, 1)

    def forward(self, x: torch.Tensor, targets: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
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


class GRUTransformer(BaseModel):
    """GRU + Transformer"""
    
    def __init__(self, n_embd: int, n_layer: int, n_head: int, block_size: int, dropout: float = 0.1):
        super().__init__(n_embd, n_layer, dropout)
        self.input_proj = nn.Linear(1, n_embd)
        self.gru = nn.GRU(
            input_size=n_embd,
            hidden_size=n_embd,
            num_layers=n_layer//2,
            batch_first=True,
            dropout=dropout
        )
        self.pos_emb = nn.Parameter(torch.randn(1, block_size, n_embd))
        self.blocks = nn.Sequential(*[Block(n_embd, n_head, block_size, dropout) for _ in range(n_layer//2)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, 1)

    def forward(self, x: torch.Tensor, targets: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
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


class CNNRNNTransformer(BaseModel):
    """CNN + RNN + Transformer"""
    
    def __init__(self, n_embd: int, n_layer: int, n_head: int, block_size: int, dropout: float = 0.1, kernel_size: int = 3):
        super().__init__(n_embd, n_layer, dropout)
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
        self.blocks = nn.Sequential(*[Block(n_embd, n_head, block_size, dropout) for _ in range(n_layer//2)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, 1)

    def forward(self, x: torch.Tensor, targets: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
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


# Словарь всех доступных моделей
MODEL_REGISTRY = {
    'SimpleRNN': SimpleRNN,
    'SimpleLSTM': SimpleLSTM,
    'SimpleGRU': SimpleGRU,
    'SimpleCNN': SimpleCNN,
    'SimpleTransformer': SimpleTransformer,
    'CNNRNN': CNNRNN,
    'CNNGRU': CNNGRU,
    'CNNLSTM': CNNLSTM,
    'AttentionRNN': AttentionRNN,
    'AttentionLSTM': AttentionLSTM,
    'AttentionGRU': AttentionGRU,
    'CNNAttentionRNN': CNNAttentionRNN,
    'CNNAttentionLSTM': CNNAttentionLSTM,
    'CNNAttentionGRU': CNNAttentionGRU,
    'RNNCNN': RNNCNN,
    'LSTMCNN': LSTMCNN,
    'GRUCNN': GRUCNN,
    'CNNTransformer': CNNTransformer,
    'RNNTransformer': RNNTransformer,
    'LSTMTransformer': LSTMTransformer,
    'GRUTransformer': GRUTransformer,
    'CNNRNNTransformer': CNNRNNTransformer
} 