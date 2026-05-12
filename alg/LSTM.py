import torch
import torch.nn as nn
import torch.optim as optim

# 定义 LSTM 网络
class LSTM(nn.Module):
    def __init__(self, num_classes,input_channels,input_height):
        super(LSTM, self).__init__()
        self.lstm1 = nn.LSTM(input_size=input_channels, hidden_size=128, num_layers=1, batch_first=True)
        self.lstm2 = nn.LSTM(input_size=128, hidden_size=128, num_layers=1, batch_first=True)
        self.lstm3 = nn.LSTM(input_size=128, hidden_size=64, num_layers=1, batch_first=True)
        self.fc = nn.Linear(64, num_classes)  # 输出层

    def forward(self, x):
        # LSTM 层
        # print(x.shape)
        x=x.squeeze(1)
        x, _ = self.lstm1(x)
        x, _ = self.lstm2(x)
        lstm_out, _ = self.lstm3(x)
        # 取 LSTM 的最后一个输出
        out = lstm_out[:, -1, :]  # 只取最后一个时间步的输出
        out = self.fc(out)
        return out