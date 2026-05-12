from torchvision import models
import torch
import torch.nn as nn
import torch.nn.functional as F
class CNNLSTM(nn.Module):
    def __init__(self, num_classes,input_channels,input_height):
        super(CNNLSTM, self).__init__()
        # B,1,L,C
        self.conv1 = nn.Conv1d(in_channels=input_channels, out_channels=16, kernel_size=3, padding=1)# B 16
        self.conv2 = nn.Conv1d(in_channels=16, out_channels=32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool1d(kernel_size=4,stride=2)
        self.lstm1 = nn.LSTM(input_size=32, hidden_size=128, num_layers=1, batch_first=True)
        self.lstm2 = nn.LSTM(input_size=128, hidden_size=128, num_layers=1, batch_first=True)
        self.lstm3 = nn.LSTM(input_size=128, hidden_size=64, num_layers=1, batch_first=True)
        self.fc = nn.Linear(64, num_classes)
        self.bn = nn.BatchNorm1d(32)
        self.drop = nn.Dropout(0.5)

    def forward(self, x):
        x = x.permute(0,1,3,2).squeeze(1)
        x = self.conv1(x)
        x = self.pool(nn.functional.relu(x))
        x = nn.functional.relu(self.conv2(x))
        x = self.bn(x)
        x = self.pool(x)
        x = self.drop(x)
        x = x.permute(0, 2, 1)  # 改变维度以适应 LSTM 输入 (batch_size, seq_len, input_size)
        x,_ = self.lstm1(x)
        x, _ = self.lstm2(x)
        x, _ = self.lstm3(x)
        x = x[:, -1, :]  # 形状: (batch_size, 64)
        x = self.drop(x)
        out = self.fc(x)
        # out = nn.functional.softmax(out)
        return out


class resLSTM(nn.Module):
    def __init__(self, num_classes=2):
        super(resLSTM, self).__init__()
        self.resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.resnet.fc = nn.Sequential(nn.Linear(self.resnet.fc.in_features, 256))
        self.lstm = nn.LSTM(input_size=256, hidden_size=256, num_layers=2, bidirectional=True)
        self.fc1 = nn.Linear(512, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x_3d):
        out = None
        hidden = None
        print(x_3d.shape)
        with torch.no_grad():
            x = self.resnet(x_3d[:, :, :])
        out, hidden = self.lstm(x.unsqueeze(0), hidden)

        x = self.fc1(out[-1, :, :])
        x = F.relu(x)
        x = self.fc2(x)
        return x