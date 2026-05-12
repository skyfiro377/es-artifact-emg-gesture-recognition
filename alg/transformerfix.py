import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
class TransformerModelfix(nn.Module):
    def __init__(self, input_height, input_channels=8, num_classes=17, 
                 num_heads=8, num_layers=4, hidden_dim=256, dropout=0.1):
        super(TransformerModelfix, self).__init__()
        
        # 1. 输入嵌入层 + 位置编码
        self.embedding = nn.Linear(input_channels, hidden_dim)
        self.pos_encoder = PositionalEncoding(hidden_dim, dropout)
        
        # 2. Transformer Encoder (支持batch_first)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, 
            nhead=num_heads, 
            dropout=dropout,
            batch_first=True  # 关键修改：支持batch_first
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # 3. 分类层（使用全局平均池化代替最后时间步）
        self.pool = nn.AdaptiveAvgPool1d(1)  # 序列维度池化
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        # 输入形状: [batch_size, seq_len, input_channels]
        if x.dim() == 4:  # 处理可能的额外维度
            x = x.squeeze(1)  # 仅当第1维为1时才安全
            
        # 嵌入层 + 位置编码
        x = self.embedding(x)  # [batch_size, seq_len, hidden_dim]
        x = self.pos_encoder(x)
        
        # Transformer处理
        x = self.transformer_encoder(x)  # [batch_size, seq_len, hidden_dim]
        
        # 全局平均池化（保留所有序列信息）
        x = x.permute(0, 2, 1)  # [batch_size, hidden_dim, seq_len]
        x = self.pool(x)        # [batch_size, hidden_dim, 1]
        x = x.squeeze(-1)       # [batch_size, hidden_dim]
        
        # 分类输出
        return self.fc(x)

# 关键组件：位置编码
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-np.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:x.size(1), :]  # 添加位置编码
        return self.dropout(x)
