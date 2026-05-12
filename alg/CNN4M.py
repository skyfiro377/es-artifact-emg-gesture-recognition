import torch
import torch.nn as nn
import torch.nn.functional as F

class CNN4M(nn.Module):
    def __init__(self, num_classes=13, input_height=1024, input_channels=4):
        super(CNN4M, self).__init__()
        
        # Temporal Branch (时间特征分支)
        self.temp_conv1 = nn.Sequential(
            nn.Conv2d(1, 4, kernel_size=(9, 1), padding=(4, 0)),  # C111
            nn.BatchNorm2d(4),
            nn.ReLU()
        )
        self.temp_conv2 = nn.Sequential(
            nn.Conv2d(1, 4, kernel_size=(17, 1), padding=(8, 0)),  # C112
            nn.BatchNorm2d(4),
            nn.ReLU()
        )
        self.temp_conv3 = nn.Sequential(
            nn.Conv2d(1, 4, kernel_size=(27, 1), padding=(13, 0)),  # C113
            nn.BatchNorm2d(4),
            nn.ReLU()
        )
        
        # Cross-channel Branch (跨通道分支)
        self.cc_conv1 = nn.Sequential(
            nn.Conv2d(1, 4, kernel_size=(9, 1), padding=(4, 0)),  # C211
            nn.BatchNorm2d(4),
            nn.ReLU()
        )
        self.cc_conv2 = nn.Sequential(
            nn.ZeroPad2d((0, 1, 4, 4)),  # 右侧填充1个像素保持宽度
            nn.Conv2d(1, 4, kernel_size=(9, 2), padding=0),  # C212
            nn.BatchNorm2d(4),
            nn.ReLU()
        )
        self.cc_conv3 = nn.Sequential(
            nn.Conv2d(1, 4, kernel_size=(9, 3), padding=(4, 1)),  # C213
            nn.BatchNorm2d(4),
            nn.ReLU()
        )
        
        # Intermediate Layers
        self.temp_path = nn.Sequential(
            nn.Conv2d(12, 24, kernel_size=(9, 1), padding=(4, 0)),  # C12
            nn.BatchNorm2d(24),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(4, 1), stride=(4, 1)),
            nn.Dropout(0.2),
            
            nn.Conv2d(24, 24, kernel_size=(9, 1), padding=(4, 0)),  # C13
            nn.BatchNorm2d(24),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(4, 1), stride=(4, 1)),
            nn.Dropout(0.2)
        )
        
        self.cc_path = nn.Sequential(
            nn.Conv2d(12, 24, kernel_size=(9, 3), padding=(4, 1)),  # C22
            nn.BatchNorm2d(24),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(4, 1), stride=(4, 1)),
            nn.Dropout(0.2),
            
            nn.Conv2d(24, 24, kernel_size=(9, 3), padding=(4, 1)),  # C23
            nn.BatchNorm2d(24),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(4, 1), stride=(4, 1)),
            nn.Dropout(0.2)
        )
        
        # Final Convolution
        self.final_conv = nn.Sequential(
            nn.Conv2d(48, 96, kernel_size=(5, 3), padding=(2, 1)),  # C4
            nn.BatchNorm2d(96),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(4, 1), stride=(4, 1)),
            nn.Dropout(0.2)
        )
        
        # 动态计算全连接层输入尺寸
        final_height = self._get_conv_output(input_height, input_channels)
        
        # Fully Connected Layers
        self.fc = nn.Sequential(
            nn.Linear(final_height * 96, 512),  # F1
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes)         # F2
        )
        
    def _get_conv_output(self, H, C):
        # 辅助函数计算卷积后的特征图尺寸
        dummy = torch.randn(1, 1, H, C)
        x = self._forward_features(dummy)
        # print(x.size(2) * x.size(3))
        return x.size(2) * x.size(3)  # 计算展平后的长度
        
    def _forward_features(self, x):
        # Temporal Branch
        t1 = self.temp_conv1(x)
        t2 = self.temp_conv2(x)
        t3 = self.temp_conv3(x)
        temp = torch.cat([t1, t2, t3], dim=1)
        temp = self.temp_path(temp)
        # Cross-channel Branch
        c1 = self.cc_conv1(x)
        c2 = self.cc_conv2(x)
        c3 = self.cc_conv3(x)
        cc = torch.cat([c1, c2, c3], dim=1)
        cc = self.cc_path(cc)
        # Feature Fusion
        fused = torch.cat([temp, cc], dim=1)
        out = self.final_conv(fused)
        return out
        
    def forward(self, x):
        # print(x.shape)
        x = self._forward_features(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x
class CNN4M1(nn.Module):
    def __init__(self, num_classes=13, input_height=1024, input_channels=4):
        super(CNN4M1, self).__init__()
        
        # Temporal Branch (时间特征分支)
        self.temp_conv1 = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=(9, 1), padding=(4, 0)),  # C111
            nn.BatchNorm2d(8),
            nn.ReLU()
        )
        self.temp_conv2 = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=(17, 1), padding=(8, 0)),  # C112
            nn.BatchNorm2d(8),
            nn.ReLU()
        )
        self.temp_conv3 = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=(27, 1), padding=(13, 0)),  # C113
            nn.BatchNorm2d(8),
            nn.ReLU()
        )
        
        # Cross-channel Branch (跨通道分支)
        self.cc_conv1 = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=(9, 1), padding=(4, 0)),  # C211
            nn.BatchNorm2d(8),
            nn.ReLU()
        )
        self.cc_conv2 = nn.Sequential(
            nn.ZeroPad2d((0, 1, 4, 4)),  # 右侧填充1个像素保持宽度
            nn.Conv2d(1, 8, kernel_size=(9, 2), padding=0),  # C212
            nn.BatchNorm2d(8),
            nn.ReLU()
        )
        self.cc_conv3 = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=(9, 3), padding=(4, 1)),  # C213
            nn.BatchNorm2d(8),
            nn.ReLU()
        )
        
        # Intermediate Layers
        self.temp_path = nn.Sequential(
            nn.Conv2d(24, 48, kernel_size=(9, 1), padding=(4, 0)),  # C12
            nn.BatchNorm2d(48),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(4, 1), stride=(4, 1)),
            nn.Dropout(0.2),
            
            nn.Conv2d(48, 48, kernel_size=(9, 1), padding=(4, 0)),  # C13
            nn.BatchNorm2d(48),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(4, 1), stride=(4, 1)),
            nn.Dropout(0.2)
        )
        
        self.cc_path = nn.Sequential(
            nn.Conv2d(24, 48, kernel_size=(9, 3), padding=(4, 1)),  # C22
            nn.BatchNorm2d(48),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(4, 1), stride=(4, 1)),
            nn.Dropout(0.2),
            
            nn.Conv2d(48, 48, kernel_size=(9, 3), padding=(4, 1)),  # C23
            nn.BatchNorm2d(48),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(4, 1), stride=(4, 1)),
            nn.Dropout(0.2)
        )
        
        # Final Convolution
        self.final_conv = nn.Sequential(
            nn.Conv2d(96, 192, kernel_size=(5, 3), padding=(2, 1)),  # C4
            nn.BatchNorm2d(192),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(4, 1), stride=(4, 1)),
            nn.Dropout(0.2)
        )
        
        # 动态计算全连接层输入尺寸
        final_height = self._get_conv_output(input_height, input_channels)
        
        # Fully Connected Layers
        self.fc = nn.Sequential(
            nn.Linear(final_height * 192, 512),  # F1
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes)         # F2
        )
        
    def _get_conv_output(self, H, C):
        # 辅助函数计算卷积后的特征图尺寸
        dummy = torch.randn(1, 1, H, C)
        x = self._forward_features(dummy)
        # print(x.size(2) * x.size(3))
        return x.size(2) * x.size(3)  # 计算展平后的长度
        
    def _forward_features(self, x):
        # Temporal Branch
        t1 = self.temp_conv1(x)
        t2 = self.temp_conv2(x)
        t3 = self.temp_conv3(x)
        temp = torch.cat([t1, t2, t3], dim=1)
        temp = self.temp_path(temp)
        # Cross-channel Branch
        c1 = self.cc_conv1(x)
        c2 = self.cc_conv2(x)
        c3 = self.cc_conv3(x)
        cc = torch.cat([c1, c2, c3], dim=1)
        cc = self.cc_path(cc)
        # Feature Fusion
        fused = torch.cat([temp, cc], dim=1)
        out = self.final_conv(fused)
        return out
        
    def forward(self, x):
        # print(x.shape)
        x = self._forward_features(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

class OptimizedCNN4M(nn.Module):
    def __init__(self, num_classes=13, input_height=1024, input_channels=4):
        super(OptimizedCNN4M, self).__init__()
        
        # 1. 使用更高效的初始分支结构
        self.temp_branch = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(1, 8, kernel_size=(k, 1), padding=(k//2, 0)),  # 增加初始通道数
                nn.BatchNorm2d(8),
                nn.ELU(),  # ELU激活函数有时在生物信号上表现更好
                nn.Dropout2d(0.1)  # 添加空间dropout
            ) for k in [9, 17, 27]
        ])
        
        # 2. 改进跨通道分支
        # 修正后的跨通道分支
        self.cc_branch = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(1, 8, kernel_size=(9, 1), padding=(4, 0)),  # C211 (1x1在通道维度)
                nn.BatchNorm2d(8),
                nn.ELU()
            ),
            nn.Sequential(
                nn.ZeroPad2d((0, 1, 4, 4)),  # 右侧填充1个像素
                nn.Conv2d(1, 8, kernel_size=(9, 2), padding=0),  # C212 (1x2)
                nn.BatchNorm2d(8),
                nn.ELU()
            ),
            nn.Sequential(
                nn.ZeroPad2d((1, 1, 4, 4)),  # 左右各填充1个像素
                nn.Conv2d(1, 8, kernel_size=(9, 3), padding=0),  # C213 (1x3)
                nn.BatchNorm2d(8),
                nn.ELU()
            )
        ])
        
        # 3. 添加残差连接
        self.temp_path = nn.Sequential(
            self._make_res_block(24, 24),  # 24 = 8*3 (三个分支各8通道)
            nn.MaxPool2d(kernel_size=(4, 1), stride=(4, 1)),
            
            self._make_res_block(24, 24),
            nn.MaxPool2d(kernel_size=(4, 1), stride=(4, 1)),
            nn.Dropout(0.3)
        )
        
        self.cc_path = nn.Sequential(
            self._make_res_block(24, 24, kernel_size=(9,3)),
            nn.MaxPool2d(kernel_size=(4, 1), stride=(4, 1)),
            
            self._make_res_block(24, 24, kernel_size=(9,3)),
            nn.MaxPool2d(kernel_size=(4, 1), stride=(4, 1)),
            nn.Dropout(0.3)
        )
        
        # 4. 添加注意力机制
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(48, 48//8, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(48//8, 48, kernel_size=1),
            nn.Sigmoid()
        )
        
        # 5. 改进最终卷积层
        self.final_conv = nn.Sequential(
            nn.Conv2d(48, 96, kernel_size=(5, 3), padding=(2, 1), groups=2),  # 分组卷积减少参数
            nn.BatchNorm2d(96),
            nn.SiLU(),  # Swish激活函数
            nn.MaxPool2d(kernel_size=(4, 1), stride=(4, 1)),
            nn.Dropout(0.4)
        )
        
        # 6. 改进全连接层
        final_height = self._get_conv_output(input_height, input_channels)
        
        self.fc = nn.Sequential(
            nn.Linear(final_height * 96, 512),
            nn.BatchNorm1d(512),
            nn.ELU(),
            nn.Dropout(0.5),
            
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ELU(),
            nn.Dropout(0.3),
            
            nn.Linear(256, num_classes)
        )
    
    def _make_res_block(self, in_c, out_c, kernel_size=(9,1)):
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=kernel_size, padding=(kernel_size[0]//2, kernel_size[1]//2)),
            nn.BatchNorm2d(out_c),
            nn.ELU(),
            
            nn.Conv2d(out_c, out_c, kernel_size=kernel_size, padding=(kernel_size[0]//2, kernel_size[1]//2)),
            nn.BatchNorm2d(out_c),
            nn.ELU(),
            
            nn.Conv2d(in_c, out_c, kernel_size=1) if in_c != out_c else nn.Identity(),
            nn.BatchNorm2d(out_c) if in_c != out_c else nn.Identity()
        )
    
    def _get_conv_output(self, H, C):
        dummy = torch.randn(1, 1, H, C)
        x = self._forward_features(dummy)
        return x.size(2) * x.size(3)
        
    def _forward_features(self, x):
        # Temporal Branch
        temp = torch.cat([branch(x) for branch in self.temp_branch], dim=1)
        temp = self.temp_path(temp)
        
        # Cross-channel Branch
        cc = torch.cat([branch(x) for branch in self.cc_branch], dim=1)
        cc = self.cc_path(cc)
        
        # Feature Fusion with Attention
        fused = torch.cat([temp, cc], dim=1)
        attention = self.channel_attention(fused)
        fused = fused * attention
        
        out = self.final_conv(fused)
        return out
        
    def forward(self, x):
        x = self._forward_features(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x
    
class OptimizedCNN4M1(nn.Module):
    def __init__(self, num_classes=13, input_height=1024, input_channels=4):
        super(OptimizedCNN4M1, self).__init__()
        
        # 1. 使用更高效的初始分支结构
        self.temp_branch = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(1, 8, kernel_size=(k, 1), padding=(k//2, 0)),  # 增加初始通道数
                nn.BatchNorm2d(8),
                nn.ReLU(),  # ELU激活函数有时在生物信号上表现更好
                nn.Dropout2d(0.1)  # 添加空间dropout
            ) for k in [9, 17, 27]
        ])
        
        # 2. 改进跨通道分支
        # 修正后的跨通道分支
        self.cc_branch = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(1, 8, kernel_size=(9, 1), padding=(4, 0)),  # C211 (1x1在通道维度)
                nn.BatchNorm2d(8),
                nn.ReLU()
            ),
            nn.Sequential(
                nn.ZeroPad2d((0, 1, 4, 4)),  # 右侧填充1个像素
                nn.Conv2d(1, 8, kernel_size=(9, 2), padding=0),  # C212 (1x2)
                nn.BatchNorm2d(8),
                nn.ReLU()
            ),
            nn.Sequential(
                nn.ZeroPad2d((1, 1, 4, 4)),  # 左右各填充1个像素
                nn.Conv2d(1, 8, kernel_size=(9, 3), padding=0),  # C213 (1x3)
                nn.BatchNorm2d(8),
                nn.ReLU()
            )
        ])
        
        # 3. 添加残差连接
        self.temp_path = nn.Sequential(
            self._make_res_block(24, 24),  # 24 = 8*3 (三个分支各8通道)
            nn.MaxPool2d(kernel_size=(4, 1), stride=(4, 1)),
            
            self._make_res_block(24, 24),
            nn.MaxPool2d(kernel_size=(4, 1), stride=(4, 1)),
            nn.Dropout(0.3)
        )
        
        self.cc_path = nn.Sequential(
            self._make_res_block(24, 24, kernel_size=(9,3)),
            nn.MaxPool2d(kernel_size=(4, 1), stride=(4, 1)),
            
            self._make_res_block(24, 24, kernel_size=(9,3)),
            nn.MaxPool2d(kernel_size=(4, 1), stride=(4, 1)),
            nn.Dropout(0.3)
        )
        
        # 4. 添加注意力机制
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(48, 48//8, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(48//8, 48, kernel_size=1),
            nn.Sigmoid()
        )
        
        # 5. 改进最终卷积层
        self.final_conv = nn.Sequential(
            nn.Conv2d(48, 96, kernel_size=(5, 3), padding=(2, 1), groups=2),  # 分组卷积减少参数
            nn.BatchNorm2d(96),
            nn.ReLU(),  # Swish激活函数
            nn.MaxPool2d(kernel_size=(4, 1), stride=(4, 1)),
            nn.Dropout(0.4)
        )
        
        # 6. 改进全连接层
        final_height = self._get_conv_output(input_height, input_channels)
        
        self.fc = nn.Sequential(
            nn.Linear(final_height * 96, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.5),
            
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            nn.Linear(256, num_classes)
        )
    
    def _make_res_block(self, in_c, out_c, kernel_size=(9,1)):
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=kernel_size, padding=(kernel_size[0]//2, kernel_size[1]//2)),
            nn.BatchNorm2d(out_c),
            nn.ReLU(),
            
            nn.Conv2d(out_c, out_c, kernel_size=kernel_size, padding=(kernel_size[0]//2, kernel_size[1]//2)),
            nn.BatchNorm2d(out_c),
            nn.ReLU(),
            
            nn.Conv2d(in_c, out_c, kernel_size=1) if in_c != out_c else nn.Identity(),
            nn.BatchNorm2d(out_c) if in_c != out_c else nn.Identity()
        )
    
    def _get_conv_output(self, H, C):
        dummy = torch.randn(1, 1, H, C)
        x = self._forward_features(dummy)
        return x.size(2) * x.size(3)
        
    def _forward_features(self, x):
        # Temporal Branch
        temp = torch.cat([branch(x) for branch in self.temp_branch], dim=1)
        temp = self.temp_path(temp)
        
        # Cross-channel Branch
        cc = torch.cat([branch(x) for branch in self.cc_branch], dim=1)
        cc = self.cc_path(cc)
        
        # Feature Fusion with Attention
        fused = torch.cat([temp, cc], dim=1)
        attention = self.channel_attention(fused)
        fused = fused * attention
        
        out = self.final_conv(fused)
        return out
        
    def forward(self, x):
        x = self._forward_features(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

class OptimizedCNN4M2(nn.Module):
    def __init__(self, num_classes=13, input_height=1024, input_channels=4):
        super(OptimizedCNN4M2, self).__init__()
        
        # 1. 使用更高效的初始分支结构
        self.temp_branch = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(1, 8, kernel_size=(k, 1), padding=(k//2, 0)),  # 增加初始通道数
                nn.BatchNorm2d(8),
                nn.ELU(),  # ELU激活函数有时在生物信号上表现更好
                # nn.Dropout2d(0.1)  # 添加空间dropout
            ) for k in [9, 17, 27]
        ])
        
        # 2. 改进跨通道分支
        # 修正后的跨通道分支
        self.cc_branch = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(1, 8, kernel_size=(9, 1), padding=(4, 0)),  # C211 (1x1在通道维度)
                nn.BatchNorm2d(8),
                nn.ELU()
            ),
            nn.Sequential(
                nn.ZeroPad2d((0, 1, 4, 4)),  # 右侧填充1个像素
                nn.Conv2d(1, 8, kernel_size=(9, 2), padding=0),  # C212 (1x2)
                nn.BatchNorm2d(8),
                nn.ELU()
            ),
            nn.Sequential(
                nn.ZeroPad2d((1, 1, 4, 4)),  # 左右各填充1个像素
                nn.Conv2d(1, 8, kernel_size=(9, 3), padding=0),  # C213 (1x3)
                nn.BatchNorm2d(8),
                nn.ELU()
            )
        ])
        
        # 3. 添加残差连接
        self.temp_path = nn.Sequential(
            self._make_res_block(24, 24),  # 24 = 8*3 (三个分支各8通道)
            nn.MaxPool2d(kernel_size=(4, 1), stride=(4, 1)),
            
            self._make_res_block(24, 24),
            nn.MaxPool2d(kernel_size=(4, 1), stride=(4, 1)),
            nn.Dropout(0.2)
        )
        
        self.cc_path = nn.Sequential(
            self._make_res_block(24, 24, kernel_size=(9,3)),
            nn.MaxPool2d(kernel_size=(4, 1), stride=(4, 1)),
            
            self._make_res_block(24, 24, kernel_size=(9,3)),
            nn.MaxPool2d(kernel_size=(4, 1), stride=(4, 1)),
            nn.Dropout(0.2)
        )
        
        # 4. 添加注意力机制
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(48, 48//8, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(48//8, 48, kernel_size=1),
            nn.Sigmoid()
        )
        
        # 5. 改进最终卷积层
        self.final_conv = nn.Sequential(
            nn.Conv2d(48, 96, kernel_size=(5, 3), padding=(2, 1), groups=2),  # 分组卷积减少参数
            nn.BatchNorm2d(96),
            nn.SiLU(),  # Swish激活函数
            nn.MaxPool2d(kernel_size=(4, 1), stride=(4, 1)),
            nn.Dropout(0.2)
        )
        
        # 6. 改进全连接层
        final_height = self._get_conv_output(input_height, input_channels)
        
        self.fc = nn.Sequential(
            nn.Linear(final_height * 96, 512),
            nn.BatchNorm1d(512),
            nn.ELU(),
            nn.Dropout(0.2),
            
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ELU(),
            nn.Dropout(0.2),
            
            nn.Linear(256, num_classes)
        )
    
    def _make_res_block(self, in_c, out_c, kernel_size=(9,1)):
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=kernel_size, padding=(kernel_size[0]//2, kernel_size[1]//2)),
            nn.BatchNorm2d(out_c),
            nn.ELU(),
            
            nn.Conv2d(out_c, out_c, kernel_size=kernel_size, padding=(kernel_size[0]//2, kernel_size[1]//2)),
            nn.BatchNorm2d(out_c),
            nn.ELU(),
            
            nn.Conv2d(in_c, out_c, kernel_size=1) if in_c != out_c else nn.Identity(),
            nn.BatchNorm2d(out_c) if in_c != out_c else nn.Identity()
        )
    
    def _get_conv_output(self, H, C):
        dummy = torch.randn(1, 1, H, C)
        x = self._forward_features(dummy)
        return x.size(2) * x.size(3)
        
    def _forward_features(self, x):
        # Temporal Branch
        temp = torch.cat([branch(x) for branch in self.temp_branch], dim=1)
        temp = self.temp_path(temp)
        
        # Cross-channel Branch
        cc = torch.cat([branch(x) for branch in self.cc_branch], dim=1)
        cc = self.cc_path(cc)
        
        # Feature Fusion with Attention
        fused = torch.cat([temp, cc], dim=1)
        attention = self.channel_attention(fused)
        fused = fused * attention
        
        out = self.final_conv(fused)
        return out
        
    def forward(self, x):
        x = self._forward_features(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x
    

# # 使用示例（SR数据集配置）
# model = CNN4M(num_classes=13, input_height=64, input_channels=64)
# print(model)

# # 验证输入输出尺寸
# dummy_input = torch.randn(64, 1, 64, 64)  # (batch, channel, H, W)
# output = model(dummy_input)
# print("Output shape:", output.shape)  # 应得到 [64, 13]
