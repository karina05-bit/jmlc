from typing import Dict, Any, Optional


def get_optimal_params(model_name: str) -> Optional[Dict[str, Any]]:
    """
    Возвращает оптимальные параметры для конкретной модели
    
    Args:
        model_name: Название модели
        
    Returns:
        Словарь с оптимальными параметрами или None, если параметры не найдены
    """
    # Оптимальные параметры для каждой модели
    params = {
        'SimpleRNN': {
            'block_size': 32, 
            'n_embd': 32, 
            'n_layer': 4, 
            'learning_rate': 0.0005, 
            'dropout': 0.0, 
            'pred_steps': 30, 
            'batch_size': 64
        },
        'SimpleLSTM': {
            'block_size': 32, 
            'n_embd': 32, 
            'n_layer': 2, 
            'learning_rate': 0.001, 
            'dropout': 0.0, 
            'pred_steps': 30, 
            'batch_size': 64
        },
        'SimpleGRU': {
            'block_size': 32, 
            'n_embd': 64, 
            'n_layer': 2, 
            'learning_rate': 0.0005, 
            'dropout': 0.0, 
            'pred_steps': 100, 
            'batch_size': 64
        },
        'SimpleCNN': {
            'block_size': 32, 
            'n_embd': 64, 
            'n_layer': 3, 
            'learning_rate': 0.001, 
            'dropout': 0.1, 
            'pred_steps': 30, 
            'batch_size': 64
        },
        'SimpleTransformer': {
            'block_size': 16, 
            'n_embd': 64, 
            'n_layer': 4, 
            'learning_rate': 0.0005, 
            'dropout': 0.1, 
            'pred_steps': 30, 
            'batch_size': 64
        },
        'CNNRNN': {
            'block_size': 32, 
            'n_embd': 32, 
            'n_layer': 2, 
            'learning_rate': 0.001, 
            'dropout': 0.2, 
            'pred_steps': 100, 
            'batch_size': 64
        },
        'CNNGRU': {
            'block_size': 32, 
            'n_embd': 64, 
            'n_layer': 2, 
            'learning_rate': 0.001, 
            'dropout': 0.2, 
            'pred_steps': 30, 
            'batch_size': 64
        },
        'CNNLSTM': {
            'block_size': 32, 
            'n_embd': 32, 
            'n_layer': 2, 
            'learning_rate': 0.001, 
            'dropout': 0.0, 
            'pred_steps': 30, 
            'batch_size': 64
        },
        'AttentionRNN': {
            'block_size': 16, 
            'n_embd': 32, 
            'n_layer': 2, 
            'learning_rate': 0.001, 
            'dropout': 0.0, 
            'pred_steps': 30, 
            'batch_size': 64
        },
        'AttentionLSTM': {
            'block_size': 16, 
            'n_embd': 64, 
            'n_layer': 4, 
            'learning_rate': 0.0005, 
            'dropout': 0.0, 
            'pred_steps': 30, 
            'batch_size': 64
        },
        'AttentionGRU': {
            'block_size': 16, 
            'n_embd': 64, 
            'n_layer': 4, 
            'learning_rate': 0.001, 
            'dropout': 0.2, 
            'pred_steps': 30, 
            'batch_size': 64
        },
        'CNNAttentionRNN': {
            'block_size': 16, 
            'n_embd': 32, 
            'n_layer': 4, 
            'learning_rate': 0.0005, 
            'dropout': 0.0, 
            'pred_steps': 30, 
            'batch_size': 64
        },
        'CNNAttentionLSTM': {
            'block_size': 16, 
            'n_embd': 64, 
            'n_layer': 4, 
            'learning_rate': 0.0005, 
            'dropout': 0.1, 
            'pred_steps': 30, 
            'batch_size': 64
        },
        'CNNAttentionGRU': {
            'block_size': 32, 
            'n_embd': 64, 
            'n_layer': 4, 
            'learning_rate': 0.001, 
            'dropout': 0.2, 
            'pred_steps': 30, 
            'batch_size': 64
        },
        'RNNCNN': {
            'block_size': 16, 
            'n_embd': 64, 
            'n_layer': 2, 
            'learning_rate': 0.0005, 
            'dropout': 0.0, 
            'pred_steps': 30, 
            'batch_size': 64
        },
        'LSTMCNN': {
            'block_size': 16, 
            'n_embd': 32, 
            'n_layer': 4, 
            'learning_rate': 0.0005, 
            'dropout': 0.1, 
            'pred_steps': 30, 
            'batch_size': 64
        },
        'GRUCNN': {
            'block_size': 16, 
            'n_embd': 64, 
            'n_layer': 2, 
            'learning_rate': 0.0005, 
            'dropout': 0.2, 
            'pred_steps': 30, 
            'batch_size': 64
        },
        'CNNTransformer': {
            'block_size': 16, 
            'n_embd': 64, 
            'n_layer': 4, 
            'learning_rate': 0.001, 
            'dropout': 0.1, 
            'pred_steps': 30, 
            'batch_size': 64
        },
        'RNNTransformer': {
            'block_size': 16, 
            'n_embd': 64, 
            'n_layer': 4, 
            'learning_rate': 0.001, 
            'dropout': 0.2, 
            'pred_steps': 30, 
            'batch_size': 64
        },
        'LSTMTransformer': {
            'block_size': 16, 
            'n_embd': 32, 
            'n_layer': 4, 
            'learning_rate': 0.001, 
            'dropout': 0.0, 
            'pred_steps': 30, 
            'batch_size': 64
        },
        'GRUTransformer': {
            'block_size': 16, 
            'n_embd': 64, 
            'n_layer': 2, 
            'learning_rate': 0.0005, 
            'dropout': 0.0, 
            'pred_steps': 30, 
            'batch_size': 64
        },
        'CNNRNNTransformer': {
            'block_size': 32, 
            'n_embd': 32, 
            'n_layer': 2, 
            'learning_rate': 0.001, 
            'dropout': 0.1, 
            'pred_steps': 30, 
            'batch_size': 64
        }
    }
    
    return params.get(model_name)


def get_model_display_names() -> Dict[str, str]:
    """
    Возвращает отображаемые названия моделей
    
    Returns:
        Словарь с отображаемыми названиями
    """
    return {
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