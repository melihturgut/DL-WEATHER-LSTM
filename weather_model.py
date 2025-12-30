import torch
import torch.nn as nn

class LSTMWeatherModel(nn.Module):
    def __init__(self, input_size=6, hidden_size=96, num_layers=2, dropout=0.2, horizon=7):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.fc = nn.Linear(hidden_size, horizon)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.fc(out)
        return out
