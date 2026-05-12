import torch
import torch.nn as nn
import torch.nn.functional as F


# 定义 CNN 模型
class CNN2D(nn.Module):
    def __init__(self,input_channels=1, num_classes=18,input_height=200):
        super(CNN2D, self).__init__()#(batch,1,H,C)
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=(20, 3), stride=(1, 1), padding='same') #(batch,32,H,C)
        self.pool1 = nn.MaxPool2d(kernel_size=(10, 1), stride=(10, 1))#(batch,32,H/10,C)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=(3, 3), stride=(1, 1), padding='same')#(batch,64,H/10,C)
        self.pool2 = nn.MaxPool2d(kernel_size=(3, 2), stride=(3, 2))#(batch,64,H/30,C/2)
        self.conv3 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=(3, 3), stride=(1, 1), padding='same')#(batch,128,H/30,C/2)
        self.pool3 = nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2))#(batch,128,H/60,C/4)
        self.flatten = nn.Flatten()
        self.dropout1 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(128 * self.get_conv_output(input_height,input_channels), 128)  # 根据输入尺寸和池化操作计算特征数量
        self.dropout2 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, num_classes)

    def get_conv_output(self, L, C):
        return int(L/60)*int(C/4)
    
    def forward(self, x):
        x = self.pool1(F.relu(self.conv1(x)))
        x = self.pool2(F.relu(self.conv2(x)))
        x = self.pool3(F.relu(self.conv3(x)))
        x = self.flatten(x)
        x = self.dropout1(x)
        # 第一个全连接层
        x = F.relu(self.fc1(x))
        x = self.dropout2(x)
        # 第二个全连接层（输出层）
        x = self.fc2(x)
        return x

class CNN1D(nn.Module):
    def __init__(self, input_channels=8, num_classes=18,input_height=200):
        super(CNN1D, self).__init__()
        # B,1,H,C
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=(20, 1), stride=(1, 1), padding='same')# B,32,H,C
        self.pool1 = nn.MaxPool2d(kernel_size=(10, 1), stride=(10, 1))# B,32,H/10,C

        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=(6, 1), stride=(1, 1), padding='same')# B,64,H/10,C
        self.pool2 = nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1))# B,64,H/20,C

        self.conv3 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=(3, 1), stride=(1, 1), padding='same')# B,128,H/20,C
        self.pool3 = nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1))# B,128,H/40,C

        self.flatten = nn.Flatten()
        self.dropout1 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(128 * self.get_conv_output(input_height,input_channels), 128)  # 根据输入尺寸和池化操作计算特征数量
        self.dropout2 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, num_classes)
    def get_conv_output(self, L, C):
        return int(L/40)*int(C)
    def forward(self, x):
        x = self.pool1(F.relu(self.conv1(x)))
        # print(x.shape)
        x = self.pool2(F.relu(self.conv2(x)))
        # print(x.shape)
        x = self.pool3(F.relu(self.conv3(x)))
        # print(x.shape)
        x = self.flatten(x)
        # print(x.shape)
        x = self.dropout1(x)
        x = F.relu(self.fc1(x))
        x = self.dropout2(x)
        x = self.fc2(x)
        return x

class multiCNN(nn.Module):
    def __init__(self, num_classes,input_channels,input_height):
        super(multiCNN, self).__init__()
        # B,1,H,C
        self.conv_layer1 = nn.ModuleList()
        self.conv_layer2 = nn.ModuleList()
        self.conv_layer3 = nn.ModuleList()
        f1 = [20, 16, 12, 8]
        f2 = [3, 4, 5, 6]
        for i in range(4):
            conv_block = nn.Sequential(
                nn.Conv2d(in_channels=1, out_channels=32, kernel_size=(f1[i], 3), stride=(1, 1))
            )
            self.conv_layer1.append(conv_block)
            conv_block = nn.Sequential(
                nn.Conv2d(in_channels=32, out_channels=64, kernel_size=(f2[i], 1), stride=(1, 1))
            )
            self.conv_layer2.append(conv_block)
            conv_block = nn.Sequential(
                nn.MaxPool2d(kernel_size=(9 - 2 - i, 1)),
                nn.Flatten()
            )
            self.conv_layer3.append(conv_block)
        self.poll1 = nn.MaxPool2d(kernel_size=(20, 1))
        self.fc1 = nn.LazyLinear(128)
        self.fc2 = nn.Linear(128, num_classes)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        # print(x.shape)
        conv_outputs=[]
        for i in range(4):
            y = F.relu(self.conv_layer1[i](x))
            y = self.poll1(y)
            y = F.relu(self.conv_layer2[i](y))
            y = self.conv_layer3[i](y)
            conv_outputs.append(y)
        x = torch.cat(conv_outputs, dim=1)
        # print(x.shape)
        x = self.dropout(x)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x